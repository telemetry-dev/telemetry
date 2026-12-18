import type { ModelUsage } from "@anthropic-ai/claude-agent-sdk";
import type { TokenUsage } from "@telemetry-dev/sdk";

/** Tokens in Anthropic's terms: `input` leaves out cache reads and cache writes. */
export interface Tokens {
  input: number;
  output: number;
  cacheRead: number;
  cacheCreation: number;
}

const FIELDS = ["input", "output", "cacheRead", "cacheCreation"] as const;

export const NO_TOKENS: Tokens = { input: 0, output: 0, cacheRead: 0, cacheCreation: 0 };

const count = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;

/**
 * Tokens of a Messages API `usage`, as in `message_start` and `message_delta` events, over
 * `current`: a field the usage leaves out keeps its value, as `message_delta` repeats only some.
 */
export function messageTokens(usage: unknown, current: Tokens = NO_TOKENS): Tokens {
  const record = (typeof usage === "object" && usage !== null ? usage : {}) as Record<
    string,
    unknown
  >;

  return {
    input: count(record.input_tokens) ?? current.input,
    output: count(record.output_tokens) ?? current.output,
    cacheRead: count(record.cache_read_input_tokens) ?? current.cacheRead,
    cacheCreation: count(record.cache_creation_input_tokens) ?? current.cacheCreation,
  };
}

function modelTokens(usage: ModelUsage | undefined): Tokens {
  return {
    input: count(usage?.inputTokens) ?? 0,
    output: count(usage?.outputTokens) ?? 0,
    cacheRead: count(usage?.cacheReadInputTokens) ?? 0,
    cacheCreation: count(usage?.cacheCreationInputTokens) ?? 0,
  };
}

export function addTokens(a: Tokens, b: Tokens): Tokens {
  return {
    input: a.input + b.input,
    output: a.output + b.output,
    cacheRead: a.cacheRead + b.cacheRead,
    cacheCreation: a.cacheCreation + b.cacheCreation,
  };
}

/** A model name without a context tag such as `[1m]`, which some `modelUsage` keys carry. */
export const modelKey = (model: string): string => model.replace(/\[[^\]]*\]$/, "");

const isEmpty = (tokens: Tokens) => FIELDS.every((field) => tokens[field] === 0);

/**
 * The totals of `modelUsage` by model name without its context tag: a query can report one model
 * under both `name` and `name[1m]`, and the `chat` spans record either under `name`.
 */
function byModel(modelUsage: Record<string, ModelUsage> | undefined): Map<string, Tokens> {
  const out = new Map<string, Tokens>();

  for (const [model, usage] of Object.entries(modelUsage ?? {})) {
    const key = modelKey(model);
    out.set(key, addTokens(out.get(key) ?? NO_TOKENS, modelTokens(usage)));
  }

  return out;
}

/** Span usage: input tokens include cache reads and writes, as on the other Anthropic spans. */
export function spanUsage(tokens: Tokens): TokenUsage {
  return {
    inputTokens: tokens.input + tokens.cacheRead + tokens.cacheCreation,
    outputTokens: tokens.output,
    cacheReadInputTokens: tokens.cacheRead,
    cacheCreationInputTokens: tokens.cacheCreation,
  };
}

/**
 * `modelUsage` of each result is a running total of the query: it grows from one result to the
 * next, and the first result of a resumed session also holds the spend of the earlier session.
 * The tracer keeps the last total, and makes one usage span per model from the growth that no
 * `chat` span recorded, such as the tokens of subagents.
 */
export class UsageLedger {
  private last: Map<string, Tokens> | undefined;

  constructor(
    /** The query resumes or continues a session, so its first total holds earlier spend. */
    private readonly resumed: boolean,
  ) {}

  /**
   * The tokens of each model since the previous result that `recorded` does not hold. A result
   * with zero usage, such as a crash before the first model call, changes nothing.
   */
  unrecorded(
    modelUsage: Record<string, ModelUsage> | undefined,
    recorded: ReadonlyMap<string, Tokens>,
  ): Map<string, Tokens> {
    const out = new Map<string, Tokens>();
    const totals = byModel(modelUsage);

    if ([...totals.values()].every(isEmpty)) return out;
    const previous = this.last;
    this.last = totals;

    if (previous === undefined && this.resumed) return out;

    for (const [model, now] of totals) {
      const before = previous?.get(model) ?? NO_TOKENS;
      const seen = recorded.get(model) ?? NO_TOKENS;
      const rest = { ...NO_TOKENS };

      for (const field of FIELDS) {
        rest[field] = Math.max(0, now[field] - before[field] - seen[field]);
      }

      if (!isEmpty(rest)) out.set(model, rest);
    }

    return out;
  }
}
