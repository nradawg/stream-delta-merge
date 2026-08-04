import { describe, it, expect } from 'vitest';
import {
  assembleByteStream,
  assembleEventText,
  ByteDecoder,
  SseFrameReader,
  JsonObjectScanner,
  beginsNewValue,
  isAllWhitespace,
  MessageAssembler,
  DeltaMergeError,
  type MergeErrorCode,
} from '../src/index.js';

function codeOf(fn: () => unknown): MergeErrorCode | 'no-throw' {
  try {
    fn();
  } catch (error) {
    if (error instanceof DeltaMergeError) return error.code;
    throw error;
  }
  return 'no-throw';
}

function sse(chunks: unknown[]): string {
  return chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n';
}

function bytesOf(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function splitAt(bytes: Uint8Array, at: number): [Uint8Array, Uint8Array] {
  return [bytes.slice(0, at), bytes.slice(at)];
}

function toolChunk(args: string, opts: { id?: string; name?: string } = {}): unknown {
  return {
    choices: [
      {
        index: 0,
        delta: {
          tool_calls: [
            {
              index: 0,
              ...(opts.id === undefined ? {} : { id: opts.id }),
              function: { ...(opts.name === undefined ? {} : { name: opts.name }), arguments: args },
            },
          ],
        },
        finish_reason: null,
      },
    ],
  };
}

// ------------------------------------------------ utf-8 across chunks

describe('multi byte characters across chunk boundaries', () => {
  it('reassembles a three byte character split down the middle', () => {
    const bytes = bytesOf('日本語');
    const [head, tail] = splitAt(bytes, 4);
    const decoder = new ByteDecoder();
    const text = decoder.push(head) + decoder.push(tail) + decoder.end();
    expect(text).toBe('日本語');
    expect(text).not.toContain('�');
  });

  it('decoding each chunk independently writes replacement characters instead', () => {
    const bytes = bytesOf('日本語');
    const [head, tail] = splitAt(bytes, 4);
    const naive = new TextDecoder().decode(head) + new TextDecoder().decode(tail);
    expect(naive).toContain('�');
    expect(naive).not.toBe('日本語');
  });

  it('survives a split at every byte offset of a four byte emoji', () => {
    const source = 'a🎧b';
    const bytes = bytesOf(source);
    for (let at = 0; at <= bytes.length; at++) {
      const [head, tail] = splitAt(bytes, at);
      const decoder = new ByteDecoder();
      expect(decoder.push(head) + decoder.push(tail) + decoder.end()).toBe(source);
    }
  });

  it('survives the body arriving one byte at a time', () => {
    const source = 'café 日本語 🎧 naïve';
    const bytes = bytesOf(source);
    const decoder = new ByteDecoder();
    let out = '';
    for (const byte of bytes) out += decoder.push(Uint8Array.of(byte));
    out += decoder.end();
    expect(out).toBe(source);
  });

  it('keeps tool arguments clean when a character splits inside a JSON string', () => {
    const body = sse([toolChunk('{"city":"東京","note":"🎧"}', { id: 'call_a', name: 'book_hotel' })]);
    const bytes = bytesOf(body);
    const index = body.indexOf('東');
    const prefixBytes = bytesOf(body.slice(0, index));
    const [head, tail] = splitAt(bytes, prefixBytes.length + 1);
    const message = assembleByteStream([head, tail]);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ city: '東京', note: '🎧' });
    expect(message.toolCalls[0]?.arguments).not.toContain('�');
  });

  it('refuses a body cut off inside a multi byte character', () => {
    const bytes = bytesOf('日本語');
    const decoder = new ByteDecoder();
    decoder.push(bytes.slice(0, 4));
    expect(codeOf(() => decoder.end())).toBe('truncated_utf8');
  });

  it('refuses bytes that are not valid UTF-8 at all', () => {
    const decoder = new ByteDecoder();
    expect(codeOf(() => decoder.push(Uint8Array.of(0xc3, 0x28)))).toBe('invalid_utf8');
  });

  it('refuses more bytes after the decoder is finished', () => {
    const decoder = new ByteDecoder();
    decoder.end();
    expect(codeOf(() => decoder.push(bytesOf('x')))).toBe('decoder_finished');
  });

  it('returns an empty string when end is called twice', () => {
    const decoder = new ByteDecoder();
    decoder.push(bytesOf('ok'));
    expect(decoder.end()).toBe('');
    expect(decoder.end()).toBe('');
  });
});

// ------------------------------------------------ sse framing

describe('server sent event framing', () => {
  it('reassembles a frame split across byte chunks', () => {
    const body = sse([toolChunk('{"q":"boots"}', { id: 'call_a', name: 'search' })]);
    const bytes = bytesOf(body);
    const message = assembleByteStream([bytes.slice(0, 20), bytes.slice(20, 41), bytes.slice(41)]);
    expect(message.toolCalls[0]?.parsedArguments).toEqual({ q: 'boots' });
  });

  it('joins multi line data payloads with newlines', () => {
    const reader = new SseFrameReader();
    const frames = reader.push('data: {"a":\ndata: 1}\n\n');
    expect(frames).toEqual(['{"a":\n1}']);
  });

  it('ignores comment keepalive lines', () => {
    const reader = new SseFrameReader();
    expect(reader.push(': keepalive\n\n')).toEqual([]);
  });

  it('handles CRLF line endings', () => {
    const reader = new SseFrameReader();
    expect(reader.push('data: {"a":1}\r\n\r\n')).toEqual(['{"a":1}']);
  });

  it('holds a lone trailing carriage return until the newline arrives', () => {
    const reader = new SseFrameReader();
    expect(reader.push('data: {"a":1}\r')).toEqual([]);
    expect(reader.push('\n\r\n')).toEqual(['{"a":1}']);
  });

  it('dispatches a final frame that has no terminating blank line', () => {
    const reader = new SseFrameReader();
    expect(reader.push('data: {"a":1}\n')).toEqual([]);
    expect(reader.end()).toEqual(['{"a":1}']);
  });

  it('drops the [DONE] sentinel', () => {
    const message = assembleEventText([sse([{ choices: [{ index: 0, delta: { content: 'hi' } }] }])]);
    expect(message.text).toBe('hi');
  });

  it('strips exactly one leading space after the field colon', () => {
    const reader = new SseFrameReader();
    expect(reader.push('data:  {"a":1}\n\n')).toEqual([' {"a":1}']);
  });

  it('ignores fields other than data', () => {
    const reader = new SseFrameReader();
    expect(reader.push('event: message\nid: 7\ndata: {"a":1}\n\n')).toEqual(['{"a":1}']);
  });

  it('refuses a payload that is not valid JSON', () => {
    expect(codeOf(() => assembleEventText(['data: {"a":\n\n']))).toBe('malformed_chunk');
  });

  it('assembles a full two call stream from bytes', () => {
    const body = sse([
      { choices: [{ index: 0, delta: { content: 'Booking both. ' }, finish_reason: null }] },
      toolChunk('{"city":"', { id: 'call_a', name: 'book_hotel' }),
      toolChunk('Paris"}'),
      toolChunk('{"city":"', { id: 'call_b', name: 'book_hotel' }),
      toolChunk('Tokyo"}'),
      { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
    ]);
    const bytes = bytesOf(body);
    const chunks: Uint8Array[] = [];
    for (let i = 0; i < bytes.length; i += 13) chunks.push(bytes.slice(i, i + 13));
    const message = assembleByteStream(chunks);
    expect(message.text).toBe('Booking both. ');
    expect(message.finishReason).toBe('tool_calls');
    expect(message.toolCalls.map((c) => c.parsedArguments)).toEqual([{ city: 'Paris' }, { city: 'Tokyo' }]);
  });

  it('accepts bytes and parsed chunks on the same assembler', () => {
    const assembler = new MessageAssembler();
    assembler.pushBytes(bytesOf('data: {"choices":[{"index":0,"delta":{"content":"one "}}]}\n\n'));
    assembler.pushChunk({ choices: [{ index: 0, delta: { content: 'two' } }] });
    expect(assembler.end().text).toBe('one two');
  });
});

// ------------------------------------------------ structural scanner

describe('JsonObjectScanner', () => {
  it('reports completeness only when the top level object balances', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"a":{"b":', 'test');
    expect(scanner.isComplete).toBe(false);
    expect(scanner.openDepth).toBe(2);
    scanner.push('1}}', 'test');
    expect(scanner.isComplete).toBe(true);
  });

  it('ignores braces inside string values', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"a":"}{"', 'test');
    expect(scanner.isComplete).toBe(false);
    scanner.push('}', 'test');
    expect(scanner.isComplete).toBe(true);
  });

  it('ignores escaped quotes inside string values', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"a":"say \\"hi\\" }"}', 'test');
    expect(scanner.isComplete).toBe(true);
    expect(scanner.duplicateKeys).toEqual([]);
  });

  it('detects a duplicate key at the top level', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"city":"Paris","city":"Tokyo"}', 'test');
    expect(scanner.duplicateKeys).toEqual(['city']);
  });

  it('detects a duplicate key inside a nested object', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"where":{"city":"Paris","city":"Tokyo"}}', 'test');
    expect(scanner.duplicateKeys).toEqual(['city']);
  });

  it('does not treat the same key in sibling array elements as a duplicate', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"stops":[{"city":"Paris"},{"city":"Tokyo"}]}', 'test');
    expect(scanner.duplicateKeys).toEqual([]);
  });

  it('compares decoded keys, so an escaped key collides with its plain form', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"city":"Paris","\\u0063ity":"Tokyo"}', 'test');
    expect(scanner.duplicateKeys).toEqual(['city']);
  });

  it('does not confuse a value string with a key', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"a":"b","b":"a"}', 'test');
    expect(scanner.duplicateKeys).toEqual([]);
  });

  it('refuses a top level value that is not an object', () => {
    const scanner = new JsonObjectScanner();
    expect(codeOf(() => scanner.push('[1,2]', 'test'))).toBe('non_object_arguments');
  });

  it('refuses content that arrives after the object closes', () => {
    const scanner = new JsonObjectScanner();
    expect(codeOf(() => scanner.push('{"a":1}}', 'test'))).toBe('trailing_argument_text');
  });

  it('refuses a second object concatenated onto the first inside one fragment', () => {
    const scanner = new JsonObjectScanner();
    expect(codeOf(() => scanner.push('{"city":"Paris"}{"city":"Tokyo"}', 'test'))).toBe(
      'trailing_argument_text',
    );
  });

  it('reports an empty scanner before any fragment arrives', () => {
    const scanner = new JsonObjectScanner();
    expect(scanner.isEmpty).toBe(true);
    scanner.push('   ', 'test');
    expect(scanner.isEmpty).toBe(true);
    scanner.push('{}', 'test');
    expect(scanner.isEmpty).toBe(false);
    expect(scanner.isComplete).toBe(true);
  });

  it('tolerates whitespace after a complete object', () => {
    const scanner = new JsonObjectScanner();
    scanner.push('{"a":1}', 'test');
    scanner.push('  \n', 'test');
    expect(scanner.isComplete).toBe(true);
  });
});

describe('fragment predicates', () => {
  it('recognises a fragment that opens a new object', () => {
    expect(beginsNewValue('  {"a":1}')).toBe(true);
    expect(beginsNewValue(',"a":1')).toBe(false);
    expect(beginsNewValue('')).toBe(false);
  });

  it('recognises whitespace only fragments', () => {
    expect(isAllWhitespace(' \n\t\r')).toBe(true);
    expect(isAllWhitespace(' x ')).toBe(false);
    expect(isAllWhitespace('')).toBe(true);
  });
});
