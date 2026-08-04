import { describe, it, expect } from 'vitest';
import {
  assembleDeltas,
  detectDialect,
  MessageAssembler,
  DeltaMergeError,
  type MergeErrorCode,
} from '../src/index.js';

// ---------------------------------------------------------------- builders

interface ToolPart {
  index: number;
  id?: string;
  name?: string;
  args?: string;
}

function oa(parts: ToolPart[]): unknown {
  return {
    object: 'chat.completion.chunk',
    choices: [
      {
        index: 0,
        delta: {
          tool_calls: parts.map((p) => ({
            index: p.index,
            ...(p.id === undefined ? {} : { id: p.id }),
            type: 'function',
            function: {
              ...(p.name === undefined ? {} : { name: p.name }),
              arguments: p.args ?? '',
            },
          })),
        },
        finish_reason: null,
      },
    ],
  };
}

function oaText(text: string): unknown {
  return { choices: [{ index: 0, delta: { content: text }, finish_reason: null }] };
}

function oaFinish(reason: string): unknown {
  return { choices: [{ index: 0, delta: {}, finish_reason: reason }] };
}

function gem(parts: unknown[], finishReason?: string): unknown {
  return {
    candidates: [
      {
        content: { role: 'model', parts },
        ...(finishReason === undefined ? {} : { finishReason }),
      },
    ],
  };
}

function anthStart(index: number, block: unknown): unknown {
  return { type: 'content_block_start', index, content_block: block };
}

function anthArgs(index: number, partial: string): unknown {
  return {
    type: 'content_block_delta',
    index,
    delta: { type: 'input_json_delta', partial_json: partial },
  };
}

function anthText(index: number, text: string): unknown {
  return { type: 'content_block_delta', index, delta: { type: 'text_delta', text } };
}

function anthStop(index: number): unknown {
  return { type: 'content_block_stop', index };
}

function codeOf(fn: () => unknown): MergeErrorCode | 'no-throw' {
  try {
    fn();
  } catch (error) {
    if (error instanceof DeltaMergeError) return error.code;
    throw error;
  }
  return 'no-throw';
}

// The three accumulators this module exists to replace. Each keys tool call
// fragments by the provider index and merges in arrival order.

function naiveConcatByIndex(chunks: unknown[]): Map<number, { name: string; args: string }> {
  const acc = new Map<number, { name: string; args: string }>();
  for (const chunk of chunks as any[]) {
    for (const tc of chunk.choices?.[0]?.delta?.tool_calls ?? []) {
      const entry = acc.get(tc.index) ?? { name: '', args: '' };
      if (tc.function?.name) entry.name = tc.function.name;
      entry.args += tc.function?.arguments ?? '';
      acc.set(tc.index, entry);
    }
  }
  return acc;
}

/** What a tolerant partial JSON reader does: take the first balanced object. */
function firstBalancedObject(text: string): unknown {
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charAt(i);
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === '{') depth += 1;
    else if (ch === '}') {
      depth -= 1;
      if (depth === 0) return JSON.parse(text.slice(0, i + 1));
    }
  }
  return undefined;
}

function naiveObjectMergeByPartIndex(chunks: unknown[]): Map<number, { name: string; args: Record<string, unknown> }> {
  const acc = new Map<number, { name: string; args: Record<string, unknown> }>();
  for (const chunk of chunks as any[]) {
    const parts = chunk.candidates?.[0]?.content?.parts ?? [];
    for (let i = 0; i < parts.length; i++) {
      const call = parts[i]?.functionCall;
      if (!call) continue;
      const entry = acc.get(i) ?? { name: '', args: {} };
      entry.name = call.name ?? entry.name;
      Object.assign(entry.args, call.args ?? {});
      acc.set(i, entry);
    }
  }
  return acc;
}

// ------------------------------------------------ two calls, one index

describe('two tool calls sharing one index', () => {
  const restartedIndex = [
    oa([{ index: 0, id: 'call_a', name: 'book_hotel', args: '{"city":"' }]),
    oa([{ index: 0, args: 'Paris","nights":2}' }]),
    oa([{ index: 0, id: 'call_b', name: 'book_hotel', args: '{"city":"' }]),
    oa([{ index: 0, args: 'Tokyo","nights":9}' }]),
    oaFinish('tool_calls'),
  ];

  it('keeps them separate when the id changes at the same index', () => {
    const message = assembleDeltas(restartedIndex);
    expect(message.toolCalls).toHaveLength(2);
    expect(message.toolCalls[0]?.id).toBe('call_a');
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ city: 'Paris', nights: 2 });
    expect(message.toolCalls[1]?.id).toBe('call_b');
    expect(message.toolCalls[1]?.parsedArguments).toEqual({ city: 'Tokyo', nights: 9 });
  });

  it('the index keyed accumulator fuses them into one entry', () => {
    const naive = naiveConcatByIndex(restartedIndex);
    expect(naive.size).toBe(1);
    expect(naive.get(0)?.args).toBe('{"city":"Paris","nights":2}{"city":"Tokyo","nights":9}');
  });

  it('the fused argument string is not valid JSON, so the failure is blamed on the model', () => {
    const naive = naiveConcatByIndex(restartedIndex);
    expect(() => JSON.parse(naive.get(0)!.args)).toThrow();
  });

  it('a tolerant partial JSON reader keeps the first call and drops the second silently', () => {
    const naive = naiveConcatByIndex(restartedIndex);
    expect(firstBalancedObject(naive.get(0)!.args)).toEqual({ city: 'Paris', nights: 2 });
  });

  it('separates calls that carry a name but no id at a reused index', () => {
    const message = assembleDeltas([
      oa([{ index: 0, name: 'search', args: '{"q":"boots"}' }]),
      oa([{ index: 0, name: 'search', args: '{"q":"laces"}' }]),
    ]);
    expect(message.toolCalls).toHaveLength(2);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ q: 'boots' });
    expect(message.toolCalls[1]?.parsedArguments).toEqual({ q: 'laces' });
  });

  it('separates three calls that all arrive at index 0', () => {
    const message = assembleDeltas([
      oa([{ index: 0, id: 'c1', name: 'ping', args: '{"n":1}' }]),
      oa([{ index: 0, id: 'c2', name: 'ping', args: '{"n":2}' }]),
      oa([{ index: 0, id: 'c3', name: 'ping', args: '{"n":3}' }]),
    ]);
    expect(message.toolCalls.map((c) => c.parsedArguments)).toEqual([{ n: 1 }, { n: 2 }, { n: 3 }]);
  });

  it('refuses when a reused index carries neither id nor name', () => {
    const chunks = [
      oa([{ index: 0, id: 'call_a', name: 'search', args: '{"q":"boots"}' }]),
      oa([{ index: 0, args: '{"q":"laces"}' }]),
    ];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('missing_tool_name');
    expect(() => assembleDeltas(chunks)).toThrow(/never with a function name/);
  });

  it('refuses trailing text that does not begin a new object', () => {
    const chunks = [
      oa([{ index: 0, id: 'call_a', name: 'search', args: '{"q":"boots"}' }]),
      oa([{ index: 0, args: ',"q":"laces"' }]),
    ];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('trailing_argument_text');
  });

  it('detects fusion by duplicate key when the first call never closed', () => {
    // A proxy that drops the closing brace of the first call and starts the
    // second one leaves nothing structural to split on: the buffer is still
    // unbalanced, so continuation is the only reading available at merge time.
    const chunks = [
      oa([{ index: 0, id: 'call_a', name: 'book_hotel', args: '{"city":"Paris"' }]),
      oa([{ index: 0, args: ',"nights":2' }]),
      oa([{ index: 0, args: ',"city":"Tokyo"' }]),
      oa([{ index: 0, args: ',"nights":9}' }]),
    ];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('duplicate_argument_key');
    expect(() => assembleDeltas(chunks)).toThrow(/repeat the key/);
  });

  it('the same stream parses cleanly and wrongly without the duplicate key guard', () => {
    const fused = '{"city":"Paris","nights":2,"city":"Tokyo","nights":9}';
    expect(JSON.parse(fused)).toEqual({ city: 'Tokyo', nights: 9 });
  });
});

// ------------------------------------------------ identity handling

describe('call identity', () => {
  it('follows an id that appears only on the first fragment', () => {
    const message = assembleDeltas([
      oa([{ index: 0, id: 'call_a', name: 'sum', args: '{"a":' }]),
      oa([{ index: 0, args: '1,' }]),
      oa([{ index: 0, args: '"b":2}' }]),
    ]);
    expect(message.toolCalls).toHaveLength(1);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ a: 1, b: 2 });
  });

  it('adopts an id that arrives after the first argument fragment', () => {
    const message = assembleDeltas([
      oa([{ index: 0, name: 'sum', args: '{"a":' }]),
      oa([{ index: 0, id: 'call_late', args: '1}' }]),
    ]);
    expect(message.toolCalls).toHaveLength(1);
    expect(message.toolCalls[0]?.id).toBe('call_late');
  });

  it('does not adopt a new id once the arguments are balanced', () => {
    const message = assembleDeltas([
      oa([{ index: 0, name: 'sum', args: '{"a":1}' }]),
      oa([{ index: 0, id: 'call_b', name: 'sum', args: '{"a":2}' }]),
    ]);
    expect(message.toolCalls).toHaveLength(2);
    expect(message.toolCalls[0]?.id).toBeNull();
    expect(message.toolCalls[1]?.id).toBe('call_b');
  });

  it('follows the id when the provider renumbers the index mid call', () => {
    const message = assembleDeltas([
      oa([{ index: 0, id: 'call_a', name: 'sum', args: '{"a":' }]),
      oa([{ index: 1, id: 'call_a', args: '7' }]),
      oa([{ index: 1, args: '}' }]),
    ]);
    expect(message.toolCalls).toHaveLength(1);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ a: 7 });
  });

  it('refuses a conflicting function name inside an unfinished call', () => {
    const chunks = [
      oa([{ index: 0, name: 'search', args: '{"q":"boo' }]),
      oa([{ index: 0, name: 'book_hotel', args: 'ts"}' }]),
    ];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('slot_identity_conflict');
    expect(() => assembleDeltas(chunks)).toThrow(/names "book_hotel" instead/);
  });

  it('tolerates a proxy that repeats the name on every fragment', () => {
    const message = assembleDeltas([
      oa([{ index: 0, id: 'c1', name: 'search', args: '{"q":"bo' }]),
      oa([{ index: 0, name: 'search', args: 'ots"}' }]),
    ]);
    expect(message.toolCalls).toHaveLength(1);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ q: 'boots' });
  });

  it('refuses an id that lands on an index held by a different call', () => {
    const chunks = [
      oa([{ index: 0, id: 'call_a', name: 'x', args: '{"a":1}' }]),
      oa([{ index: 1, id: 'call_b', name: 'y', args: '{"b":2}' }]),
      oa([{ index: 1, id: 'call_a', args: '{"c":3}' }]),
    ];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('slot_identity_conflict');
  });

  it('keeps distinct indexes distinct in the ordinary case', () => {
    const message = assembleDeltas([
      oa([
        { index: 0, id: 'c0', name: 'alpha', args: '{"v":' },
        { index: 1, id: 'c1', name: 'beta', args: '{"v":' },
      ]),
      oa([
        { index: 0, args: '1}' },
        { index: 1, args: '2}' },
      ]),
    ]);
    expect(message.toolCalls.map((c) => c.name)).toEqual(['alpha', 'beta']);
    expect(message.toolCalls.map((c) => c.parsedArguments)).toEqual([{ v: 1 }, { v: 2 }]);
  });
});

// ------------------------------------------------ object argument dialect

describe('object argument dialect', () => {
  const twoParts = [
    gem([{ functionCall: { name: 'set_temperature', args: { room: 'kitchen', celsius: 19 } } }]),
    gem([{ functionCall: { name: 'set_temperature', args: { room: 'bedroom', celsius: 23 } } }], 'STOP'),
  ];

  it('treats every functionCall part as its own call', () => {
    const message = assembleDeltas(twoParts);
    expect(message.toolCalls).toHaveLength(2);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ room: 'kitchen', celsius: 19 });
    expect(message.toolCalls[1]?.parsedArguments).toEqual({ room: 'bedroom', celsius: 23 });
    expect(message.finishReason).toBe('STOP');
  });

  it('the part index keyed accumulator produces one confident wrong call', () => {
    const naive = naiveObjectMergeByPartIndex(twoParts);
    expect(naive.size).toBe(1);
    // Well formed, no error anywhere, and the kitchen is never heated.
    expect(naive.get(0)?.args).toEqual({ room: 'bedroom', celsius: 23 });
  });

  it('serialises object arguments into the canonical argument text', () => {
    const message = assembleDeltas([gem([{ functionCall: { name: 'noop', args: {} } }])]);
    expect(message.toolCalls[0]?.arguments).toBe('{}');
    expect(message.toolCalls[0]?.slot).toBeNull();
  });

  it('carries text parts alongside function calls', () => {
    const message = assembleDeltas([
      gem([{ text: 'Turning it up. ' }, { functionCall: { name: 'set_temperature', args: { celsius: 21 } } }]),
    ]);
    expect(message.text).toBe('Turning it up. ');
    expect(message.toolCalls).toHaveLength(1);
  });

  it('refuses a functionCall with no name', () => {
    expect(codeOf(() => assembleDeltas([gem([{ functionCall: { args: { a: 1 } } }])]))).toBe('malformed_chunk');
  });

  it('refuses a chunk carrying several candidates', () => {
    const chunk = { candidates: [{ content: { parts: [] } }, { content: { parts: [] } }] };
    expect(codeOf(() => assembleDeltas([chunk]))).toBe('multiple_candidates');
  });
});

// ------------------------------------------------ block boundary dialect

describe('block boundary dialect', () => {
  it('assembles a tool_use block from input_json_delta fragments', () => {
    const message = assembleDeltas([
      anthStart(0, { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: {} }),
      anthArgs(0, '{"loca'),
      anthArgs(0, 'tion":"Provo"}'),
      anthStop(0),
      { type: 'message_delta', delta: { stop_reason: 'tool_use' } },
    ]);
    expect(message.toolCalls).toHaveLength(1);
    expect(message.toolCalls[0]?.id).toBe('toolu_1');
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ location: 'Provo' });
    expect(message.finishReason).toBe('tool_use');
  });

  it('treats an index reused after content_block_stop as a new call', () => {
    const message = assembleDeltas([
      anthStart(0, { type: 'tool_use', id: 'toolu_1', name: 'get_weather' }),
      anthArgs(0, '{"location":"Provo"}'),
      anthStop(0),
      anthStart(0, { type: 'tool_use', id: 'toolu_2', name: 'get_weather' }),
      anthArgs(0, '{"location":"Orem"}'),
      anthStop(0),
    ]);
    expect(message.toolCalls.map((c) => c.parsedArguments)).toEqual([
      { location: 'Provo' },
      { location: 'Orem' },
    ]);
  });

  it('keeps text blocks and tool blocks in separate roles at different indexes', () => {
    const message = assembleDeltas([
      anthStart(0, { type: 'text', text: '' }),
      anthText(0, 'Let me check. '),
      anthStop(0),
      anthStart(1, { type: 'tool_use', id: 'toolu_1', name: 'get_weather' }),
      anthArgs(1, '{"location":"Provo"}'),
      anthStop(1),
    ]);
    expect(message.text).toBe('Let me check. ');
    expect(message.toolCalls).toHaveLength(1);
  });

  it('refuses argument fragments aimed at a text block index', () => {
    const chunks = [anthStart(0, { type: 'text', text: '' }), anthArgs(0, '{"a":1}')];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('malformed_chunk');
    expect(() => assembleDeltas(chunks)).toThrow(/opened as a text block/);
  });

  it('refuses a new tool block opened over an unfinished one', () => {
    const chunks = [
      anthStart(0, { type: 'tool_use', id: 'toolu_1', name: 'get_weather' }),
      anthArgs(0, '{"location":"Pro'),
      anthStart(0, { type: 'tool_use', id: 'toolu_2', name: 'get_weather' }),
    ];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('slot_identity_conflict');
  });

  it('ignores ping and message_start events', () => {
    const message = assembleDeltas([
      { type: 'message_start', message: { id: 'msg_1', role: 'assistant' } },
      { type: 'ping' },
      anthStart(0, { type: 'text', text: '' }),
      anthText(0, 'hi'),
      { type: 'message_stop' },
    ]);
    expect(message.text).toBe('hi');
    expect(message.toolCalls).toHaveLength(0);
  });

  it('ignores thinking deltas', () => {
    const message = assembleDeltas([
      anthStart(0, { type: 'thinking', thinking: '' }),
      { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'hmm' } },
      anthStop(0),
    ]);
    expect(message.text).toBe('');
  });
});

// ------------------------------------------------ mixed dialects

describe('mixed dialects', () => {
  it('namespaces indexes so a shared index does not collide across dialects', () => {
    const message = assembleDeltas([
      oa([{ index: 0, id: 'call_a', name: 'alpha', args: '{"v":1}' }]),
      anthStart(0, { type: 'tool_use', id: 'toolu_1', name: 'beta' }),
      anthArgs(0, '{"v":2}'),
      anthStop(0),
    ]);
    expect(message.toolCalls).toHaveLength(2);
    expect(message.toolCalls[0]?.dialect).toBe('openai');
    expect(message.toolCalls[1]?.dialect).toBe('anthropic');
    expect(message.dialects).toEqual(['openai', 'anthropic']);
  });

  it('concatenates text across dialects in arrival order', () => {
    const message = assembleDeltas([oaText('one '), gem([{ text: 'two ' }]), anthText(0, 'three')]);
    expect(message.text).toBe('one two three');
  });

  it('refuses a foreign dialect when the stream is pinned', () => {
    const chunks = [oaText('hi'), gem([{ text: 'there' }])];
    expect(codeOf(() => assembleDeltas(chunks, { dialect: 'openai' }))).toBe('dialect_mismatch');
  });

  it('accepts matching chunks when the stream is pinned', () => {
    const message = assembleDeltas([oaText('hi')], { dialect: 'openai' });
    expect(message.text).toBe('hi');
  });
});

// ------------------------------------------------ dialect detection

describe('detectDialect', () => {
  it('identifies openai chunks', () => {
    expect(detectDialect({ choices: [] })).toBe('openai');
  });

  it('identifies gemini chunks', () => {
    expect(detectDialect({ candidates: [] })).toBe('gemini');
  });

  it('identifies anthropic events', () => {
    expect(detectDialect({ type: 'content_block_stop', index: 0 })).toBe('anthropic');
  });

  it('refuses a chunk that matches two dialects', () => {
    expect(codeOf(() => detectDialect({ choices: [], candidates: [] }))).toBe('ambiguous_dialect');
  });

  it('refuses a chunk that matches none', () => {
    expect(codeOf(() => detectDialect({ output: 'text' }))).toBe('unknown_dialect');
    expect(() => detectDialect({ output: 'text' })).toThrow(/top level keys were \[output\]/);
  });

  it('refuses a non object chunk', () => {
    expect(codeOf(() => detectDialect('hello'))).toBe('malformed_chunk');
    expect(codeOf(() => detectDialect(null))).toBe('malformed_chunk');
  });
});

// ------------------------------------------------ finalisation

describe('finalisation', () => {
  it('reads an empty argument string as an empty object', () => {
    const message = assembleDeltas([oa([{ index: 0, id: 'c1', name: 'now', args: '' }]), oaFinish('tool_calls')]);
    expect(message.toolCalls[0]?.arguments).toBe('{}');
    expect(message.toolCalls[0]?.parsedArguments).toEqual({});
  });

  it('refuses arguments that never closed', () => {
    const chunks = [oa([{ index: 0, id: 'c1', name: 'search', args: '{"q":"boo' }])];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('incomplete_arguments');
    expect(() => assembleDeltas(chunks)).toThrow(/brace depth 1/);
  });

  it('refuses balanced arguments that do not parse', () => {
    const chunks = [oa([{ index: 0, id: 'c1', name: 'search', args: '{"q":,}' }])];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('invalid_argument_json');
  });

  it('refuses a non object argument value', () => {
    const chunks = [oa([{ index: 0, id: 'c1', name: 'search', args: '[1,2]' }])];
    expect(codeOf(() => assembleDeltas(chunks))).toBe('non_object_arguments');
  });

  it('refuses arguments past the configured limit', () => {
    const chunks = [oa([{ index: 0, id: 'c1', name: 'search', args: '{"q":"' + 'x'.repeat(200) }])];
    expect(codeOf(() => assembleDeltas(chunks, { maxArgumentChars: 64 }))).toBe('argument_limit_exceeded');
  });

  it('refuses further chunks after the message is produced', () => {
    const assembler = new MessageAssembler();
    assembler.pushChunk(oaText('hi'));
    assembler.end();
    expect(codeOf(() => assembler.pushChunk(oaText(' there')))).toBe('assembler_finished');
  });

  it('refuses a chunk with more than one choice', () => {
    const chunk = {
      choices: [
        { index: 0, delta: { content: 'a' } },
        { index: 1, delta: { content: 'b' } },
      ],
    };
    expect(codeOf(() => assembleDeltas([chunk]))).toBe('multiple_candidates');
  });

  it('refuses a tool_calls entry with no index', () => {
    const chunk = {
      choices: [{ index: 0, delta: { tool_calls: [{ id: 'c1', function: { name: 'x', arguments: '{}' } }] } }],
    };
    expect(codeOf(() => assembleDeltas([chunk]))).toBe('malformed_chunk');
  });

  it('accumulates text and the last finish reason', () => {
    const message = assembleDeltas([oaText('Hello, '), oaText('world.'), oaFinish('stop')]);
    expect(message).toMatchObject({ role: 'assistant', text: 'Hello, world.', finishReason: 'stop' });
    expect(message.toolCalls).toEqual([]);
  });

  it('tolerates an empty choices array', () => {
    const message = assembleDeltas([{ choices: [] }, oaText('x')]);
    expect(message.text).toBe('x');
  });

  it('exposes the error code on the thrown DeltaMergeError', () => {
    try {
      assembleDeltas([oa([{ index: 0, id: 'c1', name: 'search', args: '{"q":' }])]);
      throw new Error('should have refused');
    } catch (error) {
      expect(error).toBeInstanceOf(DeltaMergeError);
      expect((error as DeltaMergeError).code).toBe('incomplete_arguments');
      expect((error as DeltaMergeError).name).toBe('DeltaMergeError');
    }
  });
});
