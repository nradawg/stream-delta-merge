# stream-delta-merge

Turn a stream of provider deltas into one assistant message, without fusing two tool calls that happened to share an index.

```ts
import { assembleByteStream } from 'stream-delta-merge';

const message = assembleByteStream(responseBodyChunks);

message.text;         // "Booking both. "
message.toolCalls;    // [{ id, name, arguments, parsedArguments, dialect, slot }, ...]
message.finishReason; // "tool_calls"
```

Already have parsed chunks, or a stream that mixes shapes because it passes through a gateway?

```ts
import { assembleDeltas, MessageAssembler } from 'stream-delta-merge';

const message = assembleDeltas(chunks);            // openai chat, openai responses, anthropic, gemini shapes
const pinned = assembleDeltas(chunks, { dialect: 'openai' });  // reject anything else

const assembler = new MessageAssembler();
assembler.pushBytes(bytes);   // raw body, server sent event framing
assembler.pushChunk(parsed);  // already parsed provider chunk
const result = assembler.end();
```

Zero runtime dependencies. Node builtins only.

## The index is not an identity

The accumulator everyone writes first is about ten lines. Key partial tool calls by the `index` on the delta, concatenate the `arguments` fragments in arrival order, done:

```ts
const entry = calls.get(delta.index) ?? { name: '', args: '' };
if (delta.function.name) entry.name = delta.function.name;
entry.args += delta.function.arguments ?? '';
calls.set(delta.index, entry);
```

It works until a provider emits two tool calls inside one assistant message and restarts `index` at 0 for the second one, sending the call id only on that call's first fragment. Now two distinct calls land in one entry, and the entry looks fine.

What happens next depends on how the arguments are read back, and all three outcomes are bad:

**The fused string does not parse.** `{"city":"Paris","nights":2}{"city":"Tokyo","nights":9}` throws in `JSON.parse`, and the error says the model emitted invalid JSON. The model did not. The merge did. Retrying re-runs a request that was already correct.

**A tolerant reader takes the first balanced object.** Every partial JSON reader in this space does exactly that, because you need one to render arguments while they stream. It returns `{"city":"Paris","nights":2}`, which is valid, confident, and missing the Tokyo booking entirely. Nothing errors anywhere.

**A merger that assigns parsed objects loses the earlier values.** For dialects that deliver arguments as structured objects rather than string fragments, merging by index means `Object.assign`, and the later keys overwrite the earlier ones. Two calls become one well formed call carrying only the second call's arguments. The kitchen never gets heated, no error is raised, and the trace shows a single confident call that the model never made.

The same thing happens for a completely separate reason with object argument dialects that have no index at all: a merger that substitutes the position in the `parts` array fuses two calls that both arrived as `parts[0]` in different chunks.

## What this module does instead

The provider index is treated as a **slot**: a statement about where a fragment sits in the current wire frame, not about which call it belongs to. Identity is tracked separately, and the slot is only consulted when identity is unavailable.

Resolution runs in this order, and each step is a fact rather than a heuristic:

1. **A known call id wins.** Fragments carrying an id already seen go to that call, even if the index changed. Providers do renumber indexes mid call, and the slot table follows the id rather than the other way around.
2. **A new id at an occupied slot is a new call**, unless the call sitting there is still anonymous and its arguments are not yet balanced. That exception exists because providers legitimately send the id only on the first fragment, and it closes the moment the call could no longer be receiving one.
3. **A function name arriving after the arguments balance is a new call.** Names do not show up for a call whose arguments are finished. A name that conflicts with the in progress call's name while its object is still open is refused instead, because separating those two would mean inventing the missing half of one call's arguments.
4. **Structure decides the rest.** A balanced top level object cannot grow. A fragment that opens a fresh `{` after one is balanced is a second call, and a fragment that is neither whitespace nor a new object is refused as trailing text rather than concatenated.

A `JsonObjectScanner` runs over each call's argument text as it arrives and answers what `JSON.parse` cannot answer about a prefix: is the object balanced right now, where did it end, and does a key repeat. Braces and quotes inside string values do not move the depth, and escapes are tracked, so `{"a":"}{"}` is one unfinished object rather than two finished ones.

Requiring the top level value to be an object is what makes completeness decidable. A bare number could not be declared finished, because `12` may still be growing into `123`, and every dialect here sends objects anyway.

### The case where structure cannot help

A proxy that drops the closing brace of the first call and starts the second one leaves nothing to split on. The buffer is unbalanced, so continuation is the only reading available at merge time, and the fragments concatenate into this:

```
{"city":"Paris","nights":2,"city":"Tokyo","nights":9}
```

That is valid JSON. `JSON.parse` keeps the last occurrence of each key and returns `{ city: "Tokyo", nights: 9 }`: one confident, well formed call with the wrong arguments and no error anywhere.

So the scanner records duplicate keys per object frame while it runs, and assembly refuses rather than parsing. A repeated key inside a single object is nearly always the fingerprint of two concatenated calls, and last write wins is exactly the behaviour that makes it invisible. Sibling objects inside an array each get their own frame, so `[{"city":"Paris"},{"city":"Tokyo"}]` is not a duplicate. Keys are compared after unescaping, so `"city"` and `"city"` collide the way they will once `JSON.parse` runs.

### Slots are namespaced per dialect

Index 1 in a block based stream is the second **content block**, which may well be text. Index 1 in an OpenAI shaped stream is the second **tool call**. One shared table across a mixed stream appends fragments from one provider to a call from another, so slot keys carry the dialect. Blocks opened as text are remembered as text, and an argument fragment aimed at one is refused instead of quietly starting a nameless tool call.

Dialect detection refuses ambiguity for the same reason. A chunk that matches two shapes, or none, is an error with the top level keys named, because a misidentified chunk merges into the wrong call rather than failing.

## Decoding each chunk independently corrupts strings

A chunk boundary is a byte boundary. It has no relationship to character boundaries, so a three byte CJK character or a four byte emoji inside a tool argument gets split across two network chunks routinely.

```ts
new TextDecoder().decode(head) + new TextDecoder().decode(tail)
```

That produces U+FFFD replacement characters where the character was, and nothing downstream errors, because a string full of replacement characters is still a valid JSON string value. The corruption arrives at the tool looking exactly like text the model wrote.

`ByteDecoder` keeps one decoder for the whole body and passes `{ stream: true }`, which holds the incomplete sequence until its remaining bytes arrive. It also runs with `fatal: true`: under streaming decode that does not reject incomplete tails, only genuinely invalid bytes, so a corrupted body becomes an error here rather than replacement characters in tool arguments. A partial sequence still pending when the body ends is reported as a truncated response instead of being flushed as U+FFFD.

Event frames get the same treatment. A single server sent event is often split across several network chunks, so frames are buffered and dispatched on the blank line that terminates them, never per chunk.

### OpenAI Responses stream events

Events whose `type` starts with `response.` are read as the `openai-responses` dialect. The slot is `output_index`, the call id is the `call_id` on `response.output_item.added`, arguments come from `response.function_call_arguments.delta`, and the `.done` events are ignored because they repeat what the deltas already delivered. `finishReason` is the response `status`, or `incomplete_details.reason` when the response is incomplete.

## Known limitations

**Nothing here validates arguments against a tool schema.** Assembly guarantees the argument text is one complete JSON object from one call. Whether the object has the right fields is a separate concern.

**A duplicate key that the model genuinely intended is refused.** Models do occasionally emit a repeated key, and this module cannot tell that apart from two fused calls, so it fails rather than picking one. Deduplicate before merging if your tools produce them.

**Text is concatenated in arrival order, not by block index.** For block based streams that interleave several text blocks out of order, the assembled text follows the wire, not the block numbering.

**Server sent event parsing does not treat a bare carriage return as a line terminator.** The specification allows it; no provider uses it. Lines end at `\n` or `\r\n`.

**Reasoning and citation blocks are dropped.** Only text and tool calls reach the assembled message.

**Streams carrying more than one choice or candidate are refused, not split.** This module assembles exactly one assistant message, and interleaving candidates would produce a message that no single completion contained. Split by candidate first.

## Test

```bash
npm install
npm test   # 96 tests: index reuse, identity resolution, split characters, frame boundaries
```

The naive accumulators are implemented in the test file alongside the real one, so the tests assert what each of them gets wrong on the same input.

## License

MIT
