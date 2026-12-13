import { DeltaMergeError, fail } from './errors.js';
import { ByteDecoder, SseFrameReader } from './decode.js';
import { JsonObjectScanner, beginsNewValue, isAllWhitespace } from './scan.js';

export type Dialect = 'openai' | 'anthropic' | 'gemini' | 'openai-responses';

export interface AssembledToolCall {
  /** The provider call id, or null when the dialect never sends one. */
  readonly id: string | null;
  readonly name: string;
  /** Canonical argument source. Object argument dialects are serialised here. */
  readonly arguments: string;
  readonly parsedArguments: Record<string, unknown>;
  readonly dialect: Dialect;
  /** The provider index this call arrived on, or null for indexless dialects. */
  readonly slot: number | null;
}

export interface AssembledMessage {
  readonly role: 'assistant';
  readonly text: string;
  readonly toolCalls: readonly AssembledToolCall[];
  readonly finishReason: string | null;
  readonly dialects: readonly Dialect[];
}

export interface AssembleOptions {
  /** Pin the stream to one dialect and reject chunks that do not match it. */
  readonly dialect?: Dialect;
  /** Guard against an unterminated argument string filling memory. */
  readonly maxArgumentChars?: number;
}

type Event =
  | { kind: 'text'; text: string }
  | { kind: 'open'; slot: number; id: string | null; name: string | null; isTool: boolean }
  | { kind: 'args'; slot: number; id: string | null; name: string | null; fragment: string }
  | { kind: 'close'; slot: number }
  | { kind: 'whole'; name: string; args: Record<string, unknown> }
  | { kind: 'finish'; reason: string | null };

interface Call {
  dialect: Dialect;
  slot: number | null;
  id: string | null;
  name: string | null;
  text: string;
  scanner: JsonObjectScanner;
  closed: boolean;
  /** Set for dialects that deliver arguments as a structured object. */
  parsed: Record<string, unknown> | null;
}

const ANTHROPIC_TYPES = new Set([
  'message_start',
  'message_delta',
  'message_stop',
  'content_block_start',
  'content_block_delta',
  'content_block_stop',
  'ping',
  'error',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function nonEmptyString(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

/**
 * Identifies the dialect of one chunk, and refuses when the answer is not
 * unique. Guessing between two shapes is the wrong tradeoff here: the index
 * field means something different in each dialect, so a misidentified chunk
 * merges its fragments into the wrong tool call rather than failing loudly.
 */
export function detectDialect(chunk: unknown): Dialect {
  if (!isRecord(chunk)) {
    return fail('malformed_chunk', `A stream chunk was ${chunk === null ? 'null' : typeof chunk} rather than an object. Every dialect this module reads sends JSON objects, so a non object chunk means the frame was parsed from the wrong part of the body. Check that the server sent event payloads are being split on blank lines and not on every newline.`);
  }
  const matches: Dialect[] = [];
  if (Array.isArray(chunk['choices'])) matches.push('openai');
  if (Array.isArray(chunk['candidates'])) matches.push('gemini');
  const type = chunk['type'];
  if (typeof type === 'string' && ANTHROPIC_TYPES.has(type)) matches.push('anthropic');
  if (typeof type === 'string' && type.startsWith('response.')) matches.push('openai-responses');

  const first = matches[0];
  if (matches.length === 1 && first !== undefined) return first;
  if (matches.length === 0) {
    return fail('unknown_dialect', `A stream chunk matched no known dialect. Its top level keys were [${Object.keys(chunk).join(', ')}], and this module recognises an openai chunk by "choices", a gemini chunk by "candidates", and an anthropic event by a "type" of ${[...ANTHROPIC_TYPES].join(', ')}. Pass the chunk through your own adapter first, or drop it before merging if it is a proprietary keepalive.`);
  }
  return fail('ambiguous_dialect', `A stream chunk matched more than one dialect (${matches.join(' and ')}). The index field carries different meaning in each dialect, so merging under the wrong one would append fragments to the wrong tool call. Strip the fields belonging to the dialect you are not using, or pin the stream with the dialect option.`);
}

function normalizeOpenAI(chunk: Record<string, unknown>): Event[] {
  const events: Event[] = [];
  const choices = chunk['choices'] as unknown[];
  if (choices.length > 1) {
    fail('multiple_candidates', `An openai chunk carried ${choices.length} choices. This module assembles exactly one assistant message, and interleaving several candidates into it would produce text and tool calls that no single completion ever contained. Split the stream by choice index before merging, or request n=1.`);
  }
  const choice = choices[0];
  if (choice === undefined) return events;
  if (!isRecord(choice)) {
    fail('malformed_chunk', 'An openai chunk contained a choice that was not an object. The chunk cannot be interpreted, and merging around it would drop content without saying so. Log the raw frame and treat the response as failed.');
  }

  const delta = choice['delta'];
  if (isRecord(delta)) {
    const content = delta['content'];
    if (typeof content === 'string' && content.length > 0) {
      events.push({ kind: 'text', text: content });
    }
    const toolCalls = delta['tool_calls'];
    if (Array.isArray(toolCalls)) {
      for (const raw of toolCalls) {
        if (!isRecord(raw)) {
          fail('malformed_chunk', 'An openai tool_calls entry was not an object. Without its index and function fields there is no way to know which call the fragment belongs to. Log the raw frame and treat the response as failed.');
        }
        const index = raw['index'];
        if (typeof index !== 'number' || !Number.isInteger(index)) {
          fail('malformed_chunk', `An openai tool_calls entry had no integer index (received ${JSON.stringify(index)}). The index is the only thing tying a fragment to a call in this dialect, and appending an unindexed fragment to whichever call happened to be open would corrupt that call's arguments. Log the raw frame and treat the response as failed.`);
        }
        const fn = raw['function'];
        const fnRecord = isRecord(fn) ? fn : null;
        const args = fnRecord ? fnRecord['arguments'] : undefined;
        events.push({
          kind: 'args',
          slot: index,
          id: nonEmptyString(raw['id']),
          name: fnRecord ? nonEmptyString(fnRecord['name']) : null,
          fragment: typeof args === 'string' ? args : '',
        });
      }
    }
  }

  const finishReason = choice['finish_reason'];
  if (typeof finishReason === 'string') events.push({ kind: 'finish', reason: finishReason });
  return events;
}

function normalizeAnthropic(chunk: Record<string, unknown>): Event[] {
  const events: Event[] = [];
  const type = chunk['type'] as string;

  if (type === 'content_block_start') {
    const index = chunk['index'];
    if (typeof index !== 'number') {
      fail('malformed_chunk', 'An anthropic content_block_start arrived without a numeric index. The index is what later content_block_delta events refer to, so accepting the block would leave its fragments with nowhere to go. Log the raw frame and treat the response as failed.');
    }
    const block = chunk['content_block'];
    const blockRecord = isRecord(block) ? block : null;
    const blockType = blockRecord ? blockRecord['type'] : undefined;
    events.push({
      kind: 'open',
      slot: index,
      id: blockRecord ? nonEmptyString(blockRecord['id']) : null,
      name: blockRecord ? nonEmptyString(blockRecord['name']) : null,
      isTool: blockType === 'tool_use',
    });
    return events;
  }

  if (type === 'content_block_delta') {
    const index = chunk['index'];
    if (typeof index !== 'number') {
      fail('malformed_chunk', 'An anthropic content_block_delta arrived without a numeric index. There is no way to know which content block the fragment extends, and attaching it to the most recent block would silently move text or arguments between blocks. Log the raw frame and treat the response as failed.');
    }
    const delta = chunk['delta'];
    if (!isRecord(delta)) return events;
    const deltaType = delta['type'];
    if (deltaType === 'text_delta') {
      const text = delta['text'];
      if (typeof text === 'string' && text.length > 0) events.push({ kind: 'text', text });
      return events;
    }
    if (deltaType === 'input_json_delta') {
      const partial = delta['partial_json'];
      events.push({
        kind: 'args',
        slot: index,
        id: null,
        name: null,
        fragment: typeof partial === 'string' ? partial : '',
      });
    }
    // thinking_delta and signature_delta belong to reasoning blocks and are not
    // part of the assembled message.
    return events;
  }

  if (type === 'content_block_stop') {
    const index = chunk['index'];
    if (typeof index === 'number') events.push({ kind: 'close', slot: index });
    return events;
  }

  if (type === 'message_delta') {
    const delta = chunk['delta'];
    if (isRecord(delta)) {
      const stopReason = delta['stop_reason'];
      if (typeof stopReason === 'string') events.push({ kind: 'finish', reason: stopReason });
    }
    return events;
  }

  return events;
}

/**
 * OpenAI Responses stream events. The slot is output_index, which numbers
 * output items (messages, reasoning, function calls), so like the anthropic
 * dialect an item opened as something other than a function call is remembered
 * as a non tool slot. The call id comes from output_item.added; the argument
 * deltas carry only item_id, which is a different identifier, so it is not
 * used as the call id.
 */
function normalizeResponses(chunk: Record<string, unknown>): Event[] {
  const events: Event[] = [];
  const type = chunk['type'] as string;

  if (type === 'response.output_text.delta') {
    const text = chunk['delta'];
    if (typeof text === 'string' && text.length > 0) events.push({ kind: 'text', text });
    return events;
  }

  if (type === 'response.output_item.added' || type === 'response.function_call_arguments.delta') {
    const index = chunk['output_index'];
    if (typeof index !== 'number') {
      fail('malformed_chunk', `An openai-responses ${type} event arrived without a numeric output_index. The output_index is what ties argument fragments to their function call item, and attaching the fragment to the most recent item would move arguments between calls. Log the raw frame and treat the response as failed.`);
    }
    if (type === 'response.output_item.added') {
      const item = chunk['item'];
      const itemRecord = isRecord(item) ? item : null;
      events.push({
        kind: 'open',
        slot: index,
        id: itemRecord ? nonEmptyString(itemRecord['call_id']) : null,
        name: itemRecord ? nonEmptyString(itemRecord['name']) : null,
        isTool: itemRecord !== null && itemRecord['type'] === 'function_call',
      });
      return events;
    }
    const fragment = chunk['delta'];
    events.push({
      kind: 'args',
      slot: index,
      id: null,
      name: null,
      fragment: typeof fragment === 'string' ? fragment : '',
    });
    return events;
  }

  if (type === 'response.output_item.done') {
    const index = chunk['output_index'];
    if (typeof index === 'number') events.push({ kind: 'close', slot: index });
    return events;
  }

  if (type === 'response.completed' || type === 'response.incomplete' || type === 'response.failed') {
    const response = chunk['response'];
    if (isRecord(response)) {
      const details = response['incomplete_details'];
      const reason = isRecord(details) ? nonEmptyString(details['reason']) : null;
      const status = nonEmptyString(response['status']);
      events.push({ kind: 'finish', reason: reason ?? status });
    }
    return events;
  }

  // function_call_arguments.done and output_text.done repeat content already
  // delivered as deltas. Reasoning, refusal and lifecycle events are not part
  // of the assembled message.
  return events;
}

function normalizeGemini(chunk: Record<string, unknown>): Event[] {
  const events: Event[] = [];
  const candidates = chunk['candidates'] as unknown[];
  if (candidates.length > 1) {
    fail('multiple_candidates', `A gemini chunk carried ${candidates.length} candidates. This module assembles exactly one assistant message, and merging several candidates would produce a message that no single candidate contained. Select a candidate index before merging, or request a single candidate.`);
  }
  const candidate = candidates[0];
  if (candidate === undefined) return events;
  if (!isRecord(candidate)) {
    fail('malformed_chunk', 'A gemini chunk contained a candidate that was not an object. The chunk cannot be interpreted, and skipping it would drop content without saying so. Log the raw frame and treat the response as failed.');
  }

  const content = candidate['content'];
  if (isRecord(content)) {
    const parts = content['parts'];
    if (Array.isArray(parts)) {
      for (const part of parts) {
        if (!isRecord(part)) continue;
        const text = part['text'];
        if (typeof text === 'string' && text.length > 0) events.push({ kind: 'text', text });
        const call = part['functionCall'];
        if (isRecord(call)) {
          const name = nonEmptyString(call['name']);
          if (name === null) {
            fail('malformed_chunk', 'A gemini functionCall part carried no name. A tool call without a name cannot be routed to a tool, and there is no index or id in this dialect to recover it from a later chunk. Log the raw frame and treat the response as failed.');
          }
          const args = call['args'];
          events.push({ kind: 'whole', name, args: isRecord(args) ? args : {} });
        }
      }
    }
  }

  const finishReason = candidate['finishReason'];
  if (typeof finishReason === 'string') events.push({ kind: 'finish', reason: finishReason });
  return events;
}

/**
 * Accumulates one assistant message out of streamed deltas.
 *
 * The central decision is that the provider's index field is a *slot*, not an
 * identity. A slot says where a fragment goes in the current wire frame; it
 * does not say which tool call it belongs to. Providers reuse slot 0 for a
 * second call inside the same message, and providers renumber slots across
 * chunks, so the merger tracks call identity separately and only falls back to
 * the slot when identity is unavailable.
 */
export class MessageAssembler {
  private readonly calls: Call[] = [];
  private readonly bySlot = new Map<string, Call>();
  private readonly byId = new Map<string, Call>();
  private readonly nonToolSlots = new Set<string>();
  private readonly dialectsSeen = new Set<Dialect>();
  private readonly pinned: Dialect | undefined;
  private readonly maxArgumentChars: number;
  private byteDecoder: ByteDecoder | null = null;
  private sseReader: SseFrameReader | null = null;
  private text = '';
  private finishReason: string | null = null;
  private finished = false;

  constructor(options: AssembleOptions = {}) {
    this.pinned = options.dialect;
    this.maxArgumentChars = options.maxArgumentChars ?? 1_000_000;
  }

  /** Feed raw response bytes. Framing is server sent events. */
  pushBytes(bytes: Uint8Array): void {
    this.assertOpen();
    this.byteDecoder ??= new ByteDecoder();
    this.sseReader ??= new SseFrameReader();
    for (const frame of this.sseReader.push(this.byteDecoder.push(bytes))) {
      this.pushFrame(frame);
    }
  }

  /** Feed already decoded server sent event text. */
  pushText(text: string): void {
    this.assertOpen();
    this.sseReader ??= new SseFrameReader();
    for (const frame of this.sseReader.push(text)) this.pushFrame(frame);
  }

  /** Feed one already parsed provider chunk. */
  pushChunk(chunk: unknown): void {
    this.assertOpen();
    const dialect = detectDialect(chunk);
    if (this.pinned !== undefined && dialect !== this.pinned) {
      fail('dialect_mismatch', `A chunk in the ${dialect} dialect arrived on a stream pinned to ${this.pinned}. The pin exists so a proxy that switches shapes mid response is caught rather than merged, because the index field means something different in each dialect. Remove the dialect option if mixing is intended.`);
    }
    this.dialectsSeen.add(dialect);
    const record = chunk as Record<string, unknown>;
    const events =
      dialect === 'openai'
        ? normalizeOpenAI(record)
        : dialect === 'anthropic'
          ? normalizeAnthropic(record)
          : dialect === 'openai-responses'
            ? normalizeResponses(record)
            : normalizeGemini(record);
    for (const event of events) this.apply(dialect, event);
  }

  end(): AssembledMessage {
    this.assertOpen();
    if (this.sseReader) {
      const tail = this.byteDecoder ? this.byteDecoder.end() : '';
      const frames = tail.length > 0 ? this.sseReader.push(tail) : [];
      for (const frame of frames) this.pushFrame(frame);
      for (const frame of this.sseReader.end()) this.pushFrame(frame);
    } else if (this.byteDecoder) {
      this.byteDecoder.end();
    }
    this.finished = true;

    const toolCalls: AssembledToolCall[] = [];
    for (let i = 0; i < this.calls.length; i++) {
      const call = this.calls[i];
      if (call === undefined) continue;
      toolCalls.push(this.finalize(call, i));
    }
    return {
      role: 'assistant',
      text: this.text,
      toolCalls,
      finishReason: this.finishReason,
      dialects: [...this.dialectsSeen],
    };
  }

  private assertOpen(): void {
    if (this.finished) {
      fail(
        'assembler_finished',
        'This MessageAssembler has already produced a message. Continuing to feed it would append fragments to tool calls that were already reported as complete, so their arguments would no longer match what was returned. Create a new MessageAssembler for the next response.',
      );
    }
  }

  private pushFrame(frame: string): void {
    const payload = frame.trim();
    if (payload.length === 0 || payload === '[DONE]') return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(payload);
    } catch {
      fail('malformed_chunk', `A server sent event payload was not valid JSON: ${JSON.stringify(payload.slice(0, 120))}. A truncated payload here usually means the body was cut off or the frames were split on single newlines instead of blank lines. Verify the framing and retry the request.`);
    }
    this.pushChunk(parsed);
  }

  private apply(dialect: Dialect, event: Event): void {
    switch (event.kind) {
      case 'text':
        this.text += event.text;
        return;
      case 'finish':
        if (event.reason !== null) this.finishReason = event.reason;
        return;
      case 'whole': {
        // Dialects that deliver a complete argument object per part never
        // continue a previous call, so these are never entered into the slot
        // table. A merger that keyed them by their position in the parts array
        // would fuse two calls that both arrived as parts[0] in different
        // chunks, and object merging makes that fusion silent.
        this.calls.push({
          dialect,
          slot: null,
          id: null,
          name: event.name,
          text: JSON.stringify(event.args),
          scanner: new JsonObjectScanner(),
          closed: true,
          parsed: event.args,
        });
        return;
      }
      case 'open':
        this.handleOpen(dialect, event);
        return;
      case 'close': {
        const key = slotKey(dialect, event.slot);
        this.nonToolSlots.delete(key);
        const call = this.bySlot.get(key);
        if (call) call.closed = true;
        return;
      }
      case 'args':
        this.handleArgs(dialect, event);
        return;
    }
  }

  private handleOpen(dialect: Dialect, event: Extract<Event, { kind: 'open' }>): void {
    const key = slotKey(dialect, event.slot);
    if (!event.isTool) {
      // A text block occupies the same index space as tool blocks in this
      // dialect. Remembering that lets a stray argument fragment for the index
      // be reported instead of silently starting a nameless tool call.
      this.nonToolSlots.add(key);
      this.bySlot.delete(key);
      return;
    }
    this.nonToolSlots.delete(key);
    const existing = this.bySlot.get(key);
    if (existing && !existing.closed && !existing.scanner.isComplete && existing.scanner.length > 0) {
      fail('slot_identity_conflict', `A new tool block opened at ${describeSlot(dialect, event.slot)} while the previous block there was still receiving arguments (${existing.scanner.length} characters at brace depth ${existing.scanner.openDepth}). The earlier call can no longer be completed and this module will not emit it with truncated arguments, because missing fields read as fields the model chose to omit. Retry the request and check the stream for a missing content_block_stop.`);
    }
    this.open(dialect, event.slot, event.id, event.name);
  }

  private handleArgs(dialect: Dialect, event: Extract<Event, { kind: 'args' }>): void {
    const key = slotKey(dialect, event.slot);
    if (this.nonToolSlots.has(key)) {
      fail('malformed_chunk', `An argument fragment arrived for ${describeSlot(dialect, event.slot)}, which was opened as a text block rather than a tool block. Treating it as tool arguments would invent a tool call that the model never made. Log the raw stream and treat the response as failed.`);
    }
    const call = this.resolve(dialect, event);
    if (event.name !== null && call.name === null) call.name = event.name;
    if (event.id !== null && call.id === null) {
      call.id = event.id;
      this.byId.set(event.id, call);
    }
    if (event.fragment.length === 0) return;
    if (call.text.length + event.fragment.length > this.maxArgumentChars) {
      fail('argument_limit_exceeded', `The arguments for ${describeCall(call)} grew past the ${this.maxArgumentChars} character limit. An argument string that never closes is usually a stream that lost its terminating fragment, and buffering it without bound turns that into memory exhaustion. Raise maxArgumentChars if the tool genuinely takes payloads this large.`);
    }
    call.text += event.fragment;
    call.scanner.push(event.fragment, describeCall(call));
  }

  /**
   * Decides which call a fragment extends.
   *
   * The ordering here is the whole point of the module. Identity beats slot,
   * an explicit name beats an assumption of continuation, and where neither is
   * present the structure of the accumulated JSON decides: a balanced object
   * cannot grow, so a fragment that opens a new object after one is balanced is
   * a second call rather than more of the first.
   */
  private resolve(dialect: Dialect, event: Extract<Event, { kind: 'args' }>): Call {
    const key = slotKey(dialect, event.slot);
    const existing = this.bySlot.get(key);

    if (event.id !== null) {
      const known = this.byId.get(event.id);
      if (known) {
        if (known.closed) {
          fail('reopened_closed_call', `Call id ${JSON.stringify(event.id)} arrived again after that call was closed. Appending to a closed call would change arguments that were already structurally complete, and the resulting call would carry a mix of two fragments. Check the stream for a repeated id, and treat the response as failed if the repeat is genuine.`);
        }
        if (existing && existing !== known) {
          fail('slot_identity_conflict', `Call id ${JSON.stringify(event.id)} arrived at ${describeSlot(dialect, event.slot)}, which is currently held by a different call (${describeCall(existing)}). The index and the id disagree about which call this fragment extends, and following either one would append the fragment to a call it may not belong to. Capture the raw stream and treat the response as failed.`);
        }
        // Providers do renumber indexes mid call. The id has already settled
        // which call this is, so the slot table follows the id rather than the
        // other way around, and later fragments that carry only the new index
        // land on the same call.
        this.bySlot.set(key, known);
        return known;
      }
      // A new id at a slot that already holds an anonymous call is the one
      // genuinely ambiguous shape, because providers do send the id only on the
      // first fragment. It is a late id for that call only while the call could
      // still be receiving one: once its arguments are balanced, or once a
      // conflicting name is present, the id belongs to a second call.
      if (
        existing &&
        !existing.closed &&
        existing.id === null &&
        !existing.scanner.isComplete &&
        !(event.name !== null && existing.name !== null && event.name !== existing.name)
      ) {
        return existing;
      }
      return this.open(dialect, event.slot, event.id, event.name);
    }

    if (!existing || existing.closed) return this.open(dialect, event.slot, null, event.name);

    if (event.name !== null) {
      // A function name after the arguments are balanced can only introduce a
      // new call: names do not arrive for a call whose arguments are finished.
      if (existing.scanner.isComplete) return this.open(dialect, event.slot, null, event.name);
      if (existing.name !== null && existing.name !== event.name) {
        fail('slot_identity_conflict', `${describeSlot(dialect, event.slot)} holds a call to ${JSON.stringify(existing.name)} whose arguments are still an unclosed JSON object, and the next fragment names ${JSON.stringify(event.name)} instead. Either the first call was abandoned without closing or two calls are sharing one index, and separating them would mean inventing the missing half of one call's arguments. Capture the raw stream and treat the response as failed.`);
      }
      // Some proxies repeat the name on every fragment of the same call. With
      // an unbalanced object in progress, continuation is the only reading that
      // does not leave the first call permanently unfinished.
      return existing;
    }

    if (existing.scanner.isComplete) {
      if (beginsNewValue(event.fragment)) return this.open(dialect, event.slot, null, null);
      if (!isAllWhitespace(event.fragment)) {
        fail('trailing_argument_text', `A fragment arrived for ${describeCall(existing)} after its arguments were already a balanced JSON object, and it does not begin a new object: ${JSON.stringify(event.fragment.slice(0, 60))}. Concatenating it would produce one call whose arguments mix two fragments, which still parses and is still wrong. Capture the raw stream and treat the response as failed.`);
      }
      return existing;
    }

    return existing;
  }

  private open(dialect: Dialect, slot: number, id: string | null, name: string | null): Call {
    const call: Call = {
      dialect,
      slot,
      id,
      name,
      text: '',
      scanner: new JsonObjectScanner(),
      closed: false,
      parsed: null,
    };
    this.calls.push(call);
    this.bySlot.set(slotKey(dialect, slot), call);
    if (id !== null) this.byId.set(id, call);
    return call;
  }

  private finalize(call: Call, ordinal: number): AssembledToolCall {
    if (call.name === null) {
      fail('missing_tool_name', `Tool call ${ordinal + 1} arrived at ${describeSlot(call.dialect, call.slot)} with ${call.scanner.length} characters of arguments but never with a function name. The stream reused that index for a second call without sending an id or a name on the first fragment, so the arguments are known but the tool they belong to is not, and picking the previous call's name would run the wrong tool with confident looking input. Ask the provider to send a call id on the first fragment of every tool call, or use a dialect with explicit block boundaries.`);
    }

    if (call.parsed !== null) {
      return {
        id: call.id,
        name: call.name,
        arguments: call.text,
        parsedArguments: call.parsed,
        dialect: call.dialect,
        slot: call.slot,
      };
    }

    // A tool with no parameters is streamed as an empty argument string by
    // every dialect here, and an empty object is the faithful reading of it.
    if (call.scanner.isEmpty) {
      return {
        id: call.id,
        name: call.name,
        arguments: '{}',
        parsedArguments: {},
        dialect: call.dialect,
        slot: call.slot,
      };
    }

    if (!call.scanner.isComplete) {
      fail('incomplete_arguments', `The stream ended while the arguments for ${describeCall(call)} were still an unclosed JSON object: ${call.scanner.length} characters at brace depth ${call.scanner.openDepth}. Completing it by guessing the closing braces would hand the tool a subset of the arguments, and the missing fields are indistinguishable from fields the model chose to omit. Treat this as a truncated response and retry.`);
    }

    if (call.scanner.duplicateKeys.length > 0) {
      const keys = call.scanner.duplicateKeys.map((k) => JSON.stringify(k)).join(', ');
      fail('duplicate_argument_key', `The arguments assembled for ${describeCall(call)} repeat the key ${keys} inside a single object. JSON.parse keeps only the last occurrence, so this would have produced one confident, well formed call carrying the later value, which is the exact signature of two tool calls whose argument text was concatenated at a shared index. Capture the raw stream and check for a second call at the same index before retrying.`);
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(call.text);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      return fail('invalid_argument_json', `The arguments assembled for ${describeCall(call)} are not valid JSON (${detail}). The fragments were balanced but their contents do not parse, which points at a corrupted transport rather than at index reuse. Capture the raw stream and retry the request.`);
    }

    if (!isRecord(parsed)) {
      fail('non_object_arguments', `The arguments assembled for ${describeCall(call)} parsed to ${Array.isArray(parsed) ? 'an array' : typeof parsed} rather than an object. Tool arguments are named parameters in every dialect this module reads, and passing a non object through would fail at the tool boundary with far less context than this. Check the tool definition against what the model produced.`);
    }

    return {
      id: call.id,
      name: call.name,
      arguments: call.text,
      parsedArguments: parsed,
      dialect: call.dialect,
      slot: call.slot,
    };
  }
}

function slotKey(dialect: Dialect, slot: number): string {
  // Slots are namespaced per dialect because index 1 in an anthropic stream is
  // a content block (text blocks included) while index 1 in an openai stream is
  // the second tool call. Sharing one table across dialects would append an
  // anthropic fragment to an openai call.
  return `${dialect}#${slot}`;
}

function describeSlot(dialect: Dialect, slot: number | null): string {
  return slot === null ? `the ${dialect} stream` : `index ${slot} of the ${dialect} stream`;
}

function describeCall(call: Call): string {
  const name = call.name === null ? 'an unnamed tool call' : `tool call ${JSON.stringify(call.name)}`;
  const id = call.id === null ? '' : ` with id ${JSON.stringify(call.id)}`;
  return `${name}${id} at ${describeSlot(call.dialect, call.slot)}`;
}

export { DeltaMergeError };
