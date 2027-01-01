import type { Attributes } from "@opentelemetry/api";
import type { TokenUsage } from "@tanstack/ai";

// These adapters report promptTokens without cache reads and writes; span input tokens include them.
const cacheExclusiveProviders = new Set(["anthropic", "bedrock-converse"]);

export function inputTokens(
  provider: string | undefined,
  usage: TokenUsage | null | undefined,
): number | undefined {
  const promptTokens = usage?.promptTokens;

  if (promptTokens === undefined || provider === undefined) return promptTokens;

  if (!cacheExclusiveProviders.has(provider)) return promptTokens;
  const details = usage?.promptTokensDetails;

  return promptTokens + (details?.cachedTokens ?? 0) + (details?.cacheWriteTokens ?? 0);
}

export function usageAttributes(
  provider: string | undefined,
  usage: TokenUsage | null | undefined,
): Attributes {
  return {
    "gen_ai.usage.input_tokens": inputTokens(provider, usage),
    "gen_ai.usage.output_tokens": usage?.completionTokens,
    "gen_ai.usage.cache_read.input_tokens": usage?.promptTokensDetails?.cachedTokens,
    "gen_ai.usage.cache_creation.input_tokens": usage?.promptTokensDetails?.cacheWriteTokens,
    "gen_ai.usage.reasoning.output_tokens": usage?.completionTokensDetails?.reasoningTokens,
    "gen_ai.usage.text.input_tokens": usage?.promptTokensDetails?.textTokens,
    "gen_ai.usage.text.output_tokens": usage?.completionTokensDetails?.textTokens,
    "gen_ai.usage.image.input_tokens": usage?.promptTokensDetails?.imageTokens,
    "gen_ai.usage.image.output_tokens": usage?.completionTokensDetails?.imageTokens,
    "gen_ai.usage.audio.input_tokens": usage?.promptTokensDetails?.audioTokens,
    "gen_ai.usage.audio.output_tokens": usage?.completionTokensDetails?.audioTokens,
    "gen_ai.usage.cost": usage?.cost,
  };
}
