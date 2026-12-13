import { describe, expect, it } from 'vitest';
import { assembleDeltas, assembleEventText, detectDialect, DeltaMergeError } from '../src/index.js';

const call = (index: number, callId: string, name: string, fragments: string[]) => [
  { type: 'response.output_item.added', output_index: index, item: { type: 'function_call', id: `fc_${index}`, call_id: callId, name, arguments: '' } },
  ...fragments.map((delta) => ({ type: 'response.function_call_arguments.delta', item_id: `fc_${index}`, output_index: index, delta })),
  { type: 'response.function_call_arguments.done', item_id: `fc_${index}`, output_index: index, arguments: fragments.join('') },
  { type: 'response.output_item.done', output_index: index, item: { type: 'function_call', id: `fc_${index}`, call_id: callId, name, arguments: fragments.join('') } },
];

const stream = [
  { type: 'response.created', response: { id: 'resp_1', status: 'in_progress' } },
  { type: 'response.output_item.added', output_index: 0, item: { type: 'message', id: 'msg_1', role: 'assistant', content: [] } },
  { type: 'response.content_part.added', item_id: 'msg_1', output_index: 0, content_index: 0, part: { type: 'output_text', text: '' } },
  { type: 'response.output_text.delta', item_id: 'msg_1', output_index: 0, content_index: 0, delta: 'Booking ' },
  { type: 'response.output_text.delta', item_id: 'msg_1', output_index: 0, content_index: 0, delta: 'both. ' },
  { type: 'response.output_text.done', item_id: 'msg_1', output_index: 0, content_index: 0, text: 'Booking both. ' },
  { type: 'response.output_item.done', output_index: 0, item: { type: 'message', id: 'msg_1' } },
  ...call(1, 'call_a', 'book_hotel', ['{"city":"Pa', 'ris","nights":2}']),
  ...call(2, 'call_b', 'book_hotel', ['{"city":"Tokyo",', '"nights":9}']),
  { type: 'response.completed', response: { id: 'resp_1', status: 'completed' } },
];

describe('openai responses stream events', () => {
  it('detects the dialect from the event type', () => {
    expect(detectDialect({ type: 'response.output_text.delta', delta: 'x' })).toBe('openai-responses');
  });

  it('assembles text and two function calls from parsed events', () => {
    const message = assembleDeltas(stream);
    expect(message.text).toBe('Booking both. ');
    expect(message.dialects).toEqual(['openai-responses']);
    expect(message.finishReason).toBe('completed');
    expect(message.toolCalls.map((c) => [c.id, c.name, c.parsedArguments, c.slot])).toEqual([
      ['call_a', 'book_hotel', { city: 'Paris', nights: 2 }, 1],
      ['call_b', 'book_hotel', { city: 'Tokyo', nights: 9 }, 2],
    ]);
  });

  it('does not double the arguments from the .done event', () => {
    const message = assembleDeltas(call(0, 'call_a', 'f', ['{"a":', '1}']));
    expect(message.toolCalls[0]?.arguments).toBe('{"a":1}');
  });

  it('assembles from server sent event text with event lines', () => {
    const body = stream.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
    const cut = Math.floor(body.length / 2);
    const message = assembleEventText([body.slice(0, cut), body.slice(cut)]);
    expect(message.toolCalls).toHaveLength(2);
    expect(message.text).toBe('Booking both. ');
  });

  it('reports the incomplete reason as the finish reason', () => {
    const message = assembleDeltas([
      { type: 'response.output_text.delta', output_index: 0, delta: 'hi' },
      { type: 'response.incomplete', response: { status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' } } },
    ]);
    expect(message.finishReason).toBe('max_output_tokens');
  });

  it('refuses an argument delta aimed at a message item', () => {
    expect(() =>
      assembleDeltas([
        { type: 'response.output_item.added', output_index: 0, item: { type: 'message', id: 'msg_1' } },
        { type: 'response.function_call_arguments.delta', output_index: 0, delta: '{"a":1}' },
      ]),
    ).toThrow(DeltaMergeError);
  });

  it('refuses an argument delta without output_index', () => {
    expect(() => assembleDeltas([{ type: 'response.function_call_arguments.delta', delta: '{}' }])).toThrow(/output_index/);
  });

  it('honours a dialect pin', () => {
    expect(assembleDeltas(stream, { dialect: 'openai-responses' }).toolCalls).toHaveLength(2);
    expect(() => assembleDeltas(stream, { dialect: 'openai' })).toThrow(/pinned to openai/);
  });
});
