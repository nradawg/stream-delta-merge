import { fail } from './errors.js';

/**
 * A single stateful UTF-8 decoder for the whole response body.
 *
 * The reason this class exists at all: a chunk boundary is a byte boundary, not
 * a character boundary. A four byte emoji or a three byte CJK character in a
 * tool argument will routinely be split across two network chunks, and
 * `new TextDecoder().decode(chunk)` per chunk turns the halves into U+FFFD
 * replacement characters. Nothing downstream errors, because a string with
 * replacement characters is still a valid JSON string value: the corrupted
 * text simply arrives at the tool as if the model had written it.
 *
 * Keeping one decoder and passing `{ stream: true }` holds the incomplete
 * sequence until its remaining bytes arrive.
 *
 * `fatal: true` is deliberate too. With streaming decode it does not reject
 * incomplete tails, only genuinely invalid ones, so it converts a corrupted
 * body into an error here rather than into replacement characters that survive
 * into tool arguments.
 */
export class ByteDecoder {
  private readonly decoder = new TextDecoder('utf-8', { fatal: true });
  private finished = false;

  push(bytes: Uint8Array): string {
    if (this.finished) {
      fail(
        'decoder_finished',
        'More bytes arrived after this ByteDecoder was finished. A finished decoder has already reported whether the stream ended on a character boundary, so appending to it would produce text whose correctness has not been checked. Create a new ByteDecoder for the new stream.',
      );
    }
    try {
      return this.decoder.decode(bytes, { stream: true });
    } catch {
      return fail(
        'invalid_utf8',
        `The response body contains a byte sequence that is not valid UTF-8 (${bytes.length} bytes in this chunk). ` +
          `Decoding it leniently would substitute replacement characters into strings that later become tool arguments, where they are indistinguishable from text the model wrote. ` +
          `Check that the transport is not re-encoding the body, and retry the request.`,
      );
    }
  }

  /**
   * Flushes the decoder. A partial multi byte sequence left over here means the
   * body was cut mid character, which is a truncated response rather than
   * content, so it is reported instead of being rendered as U+FFFD.
   */
  end(): string {
    if (this.finished) return '';
    this.finished = true;
    try {
      return this.decoder.decode();
    } catch {
      return fail(
        'truncated_utf8',
        'The response body ended in the middle of a multi byte UTF-8 character. The stream was cut short by the transport, and the trailing character cannot be recovered from the bytes received. Retry the request rather than accepting the partial text.',
      );
    }
  }
}

/**
 * Reassembles server sent event frames from arbitrarily chopped text.
 *
 * Frames are separated by a blank line, and a single frame is often split
 * across several network chunks, so the reader buffers until it sees a complete
 * line and dispatches only on the blank line that terminates an event. A reader
 * that assumed one chunk contained one frame would parse half a JSON payload.
 */
export class SseFrameReader {
  private buffer = '';
  private dataLines: string[] = [];

  push(text: string): string[] {
    this.buffer += text;
    const frames: string[] = [];
    for (;;) {
      const newline = this.buffer.indexOf('\n');
      if (newline < 0) break;
      let line = this.buffer.slice(0, newline);
      this.buffer = this.buffer.slice(newline + 1);
      if (line.endsWith('\r')) line = line.slice(0, -1);
      const frame = this.consumeLine(line);
      if (frame !== null) frames.push(frame);
    }
    return frames;
  }

  /**
   * Flushes whatever is buffered. The event stream specification says an event
   * not terminated by a blank line is discarded, but real providers routinely
   * end the body immediately after the last payload. Dropping it here would
   * silently lose the final tool call fragment, so the trailing data is
   * dispatched and any truncation surfaces as a JSON parse failure that names
   * the frame.
   */
  end(): string[] {
    const frames: string[] = [];
    const rest = this.buffer;
    this.buffer = '';
    if (rest.length > 0) {
      const line = rest.endsWith('\r') ? rest.slice(0, -1) : rest;
      const frame = this.consumeLine(line);
      if (frame !== null) frames.push(frame);
    }
    if (this.dataLines.length > 0) {
      frames.push(this.dataLines.join('\n'));
      this.dataLines = [];
    }
    return frames;
  }

  private consumeLine(line: string): string | null {
    if (line === '') {
      if (this.dataLines.length === 0) return null;
      const payload = this.dataLines.join('\n');
      this.dataLines = [];
      return payload;
    }
    // A line beginning with a colon is a comment. Providers send these as
    // keepalives, and treating one as a field would inject an empty payload.
    if (line.startsWith(':')) return null;
    const colon = line.indexOf(':');
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'data') this.dataLines.push(value);
    return null;
  }
}
