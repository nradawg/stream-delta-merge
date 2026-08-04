import { fail } from './errors.js';

function isWhitespace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r';
}

/**
 * True when the next thing this text contributes is the start of a fresh JSON
 * object. Used to tell "the provider reused an index for a second tool call"
 * from "the provider is still sending the first call", which is a structural
 * question rather than a guess: nothing can follow a balanced top level object
 * except another value.
 */
export function beginsNewValue(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const ch = text.charAt(i);
    if (!isWhitespace(ch)) return ch === '{';
  }
  return false;
}

export function isAllWhitespace(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    if (!isWhitespace(text.charAt(i))) return false;
  }
  return true;
}

/**
 * An incremental structural scanner over the argument text of one tool call.
 *
 * It deliberately does not validate JSON: `JSON.parse` does that once, at the
 * end, on the complete text. What it does is answer three questions that
 * `JSON.parse` cannot answer about a prefix, and that the merger needs on every
 * fragment:
 *
 *   1. Is the value balanced right now (so a following fragment cannot belong
 *      to it)?
 *   2. Does a key repeat inside one object? `JSON.parse` silently keeps the
 *      last occurrence, and a repeated key is the fingerprint of two tool calls
 *      whose argument text was concatenated.
 *   3. Where did the top level value end, so trailing content can be reported
 *      instead of swallowed?
 *
 * Tool arguments are always a JSON object in every dialect this module reads,
 * and requiring that makes completeness decidable. A bare number at the top
 * level would not be: `12` may still be growing into `123`, so a scanner that
 * accepted scalars could never say "this value is finished" without a
 * delimiter that streamed arguments do not have.
 */
export class JsonObjectScanner {
  private depth = 0;
  private inString = false;
  private escaped = false;
  private expectKey = false;
  private capturingKey = false;
  private keySource = '';
  private started = false;
  private finished = false;
  private consumed = 0;
  /** Object frames, innermost last. `null` marks an array, which has no keys. */
  private readonly frames: Array<Set<string> | null> = [];
  private readonly duplicates: string[] = [];

  get isComplete(): boolean {
    return this.finished;
  }

  get isEmpty(): boolean {
    return !this.started;
  }

  get openDepth(): number {
    return this.depth;
  }

  get length(): number {
    return this.consumed;
  }

  get duplicateKeys(): readonly string[] {
    return this.duplicates;
  }

  /**
   * `label` is woven into failures so the message can name the tool call the
   * text belongs to instead of reporting a character offset in isolation.
   */
  push(text: string, label: string): void {
    for (let i = 0; i < text.length; i++) {
      const ch = text.charAt(i);
      this.consumed += 1;

      if (this.inString) {
        if (this.escaped) {
          this.escaped = false;
          if (this.capturingKey) this.keySource += ch;
          continue;
        }
        if (ch === '\\') {
          this.escaped = true;
          if (this.capturingKey) this.keySource += ch;
          continue;
        }
        if (ch === '"') {
          this.inString = false;
          if (this.capturingKey) {
            this.capturingKey = false;
            this.recordKey();
          }
          continue;
        }
        if (this.capturingKey) this.keySource += ch;
        continue;
      }

      if (this.finished) {
        if (isWhitespace(ch)) continue;
        fail('trailing_argument_text', `The arguments for ${label} were already a balanced JSON object when the character ${JSON.stringify(ch)} arrived at offset ${this.consumed - 1}. Content after a closed object almost always means two tool calls were concatenated into one argument string, and appending it would produce a single call carrying a mix of both calls' values. Inspect the raw stream for a second tool call reusing the same index, and split the two calls before merging them.`);
      }

      if (!this.started) {
        if (isWhitespace(ch)) continue;
        if (ch !== '{') {
          fail('non_object_arguments', `The arguments for ${label} start with ${JSON.stringify(ch)} rather than an opening brace. This module treats tool arguments as a JSON object because that is what every dialect it reads produces, and because a top level scalar can never be declared finished while more fragments may still arrive. If the provider really sends a non object argument value, wrap it in an object before merging.`);
        }
        this.started = true;
      }

      switch (ch) {
        case '"':
          this.inString = true;
          if (this.expectKey) {
            this.capturingKey = true;
            this.keySource = '';
            this.expectKey = false;
          }
          break;
        case '{':
          this.depth += 1;
          this.frames.push(new Set<string>());
          this.expectKey = true;
          break;
        case '[':
          this.depth += 1;
          this.frames.push(null);
          this.expectKey = false;
          break;
        case '}':
        case ']': {
          // Depth cannot be zero here. The first non whitespace character is
          // required to be an opening brace, and the moment depth returns to
          // zero the value is finished, so any later character is handled by
          // the trailing check above rather than by this branch.
          this.depth -= 1;
          this.frames.pop();
          this.expectKey = false;
          if (this.depth === 0) this.finished = true;
          break;
        }
        case ',': {
          const frame = this.frames[this.frames.length - 1];
          this.expectKey = frame instanceof Set;
          break;
        }
        default:
          break;
      }
    }
  }

  private recordKey(): void {
    const frame = this.frames[this.frames.length - 1];
    if (!(frame instanceof Set)) return;
    // Compare decoded keys, so "city" and "city" collide the way they will
    // once JSON.parse runs and one silently replaces the other.
    let key: string;
    try {
      key = JSON.parse(`"${this.keySource}"`) as string;
    } catch {
      key = this.keySource;
    }
    if (frame.has(key)) {
      if (!this.duplicates.includes(key)) this.duplicates.push(key);
      return;
    }
    frame.add(key);
  }
}
