export { DeltaMergeError } from './errors.js';
export type { MergeErrorCode } from './errors.js';
export { ByteDecoder, SseFrameReader } from './decode.js';
export { JsonObjectScanner, beginsNewValue, isAllWhitespace } from './scan.js';
export { MessageAssembler, detectDialect } from './merge.js';
export type {
  Dialect,
  AssembleOptions,
  AssembledMessage,
  AssembledToolCall,
} from './merge.js';

import { MessageAssembler } from './merge.js';
import type { AssembleOptions, AssembledMessage } from './merge.js';

/** Assemble one assistant message from already parsed provider chunks. */
export function assembleDeltas(
  chunks: Iterable<unknown>,
  options?: AssembleOptions,
): AssembledMessage {
  const assembler = new MessageAssembler(options);
  for (const chunk of chunks) assembler.pushChunk(chunk);
  return assembler.end();
}

/**
 * Assemble one assistant message from raw response bytes framed as server sent
 * events. Chunk boundaries may fall anywhere, including inside a multi byte
 * character or inside an event frame.
 */
export function assembleByteStream(
  chunks: Iterable<Uint8Array>,
  options?: AssembleOptions,
): AssembledMessage {
  const assembler = new MessageAssembler(options);
  for (const chunk of chunks) assembler.pushBytes(chunk);
  return assembler.end();
}

/** Assemble one assistant message from decoded server sent event text. */
export function assembleEventText(
  chunks: Iterable<string>,
  options?: AssembleOptions,
): AssembledMessage {
  const assembler = new MessageAssembler(options);
  for (const chunk of chunks) assembler.pushText(chunk);
  return assembler.end();
}
