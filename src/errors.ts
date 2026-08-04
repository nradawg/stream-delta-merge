/**
 * Every refusal in this module carries a machine readable code alongside the
 * sentence explaining it. Callers routing a failed stream (retry, surface to a
 * user, page an operator) need to branch on the reason, and branching on
 * message text breaks the first time a message is reworded.
 */
export type MergeErrorCode =
  | 'unknown_dialect'
  | 'ambiguous_dialect'
  | 'dialect_mismatch'
  | 'malformed_chunk'
  | 'multiple_candidates'
  | 'slot_identity_conflict'
  | 'reopened_closed_call'
  | 'trailing_argument_text'
  | 'incomplete_arguments'
  | 'duplicate_argument_key'
  | 'invalid_argument_json'
  | 'non_object_arguments'
  | 'missing_tool_name'
  | 'argument_limit_exceeded'
  | 'invalid_utf8'
  | 'truncated_utf8'
  | 'decoder_finished'
  | 'assembler_finished';

export class DeltaMergeError extends Error {
  readonly code: MergeErrorCode;

  constructor(code: MergeErrorCode, message: string) {
    super(message);
    this.name = 'DeltaMergeError';
    this.code = code;
    // Extending a builtin under downlevel targets loses the prototype link, and
    // `instanceof DeltaMergeError` is the check every caller will reach for.
    Object.setPrototypeOf(this, DeltaMergeError.prototype);
  }
}

export function fail(code: MergeErrorCode, message: string): never {
  throw new DeltaMergeError(code, message);
}
