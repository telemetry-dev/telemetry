import type { Attributes } from "@opentelemetry/api";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";

interface MetricRecord {
  metric: "duration" | "tokens";
  tokenType?: "input" | "output";
  value: number;
  attributes: Attributes;
}

export function makeCapture() {
  const spanBatches: ReadableSpan[][] = [];
  const metrics: MetricRecord[] = [];

  const overrides = {
    sendSpans: async (spans: ReadableSpan[]) => {
      spanBatches.push(spans);
    },
    recordDuration: (value: number, attributes: Attributes) => {
      metrics.push({ metric: "duration", value, attributes });
    },
    recordTokens: (tokenType: "input" | "output", value: number, attributes: Attributes) => {
      metrics.push({ metric: "tokens", tokenType, value, attributes });
    },
  };

  return { spanBatches, metrics, overrides };
}

export const model = { provider: "openai", modelId: "gpt-4o" } as const;

export const baseOptions = {
  apiKey: "td_live_test",
  environment: "test",
  serviceName: "svc",
} as const;

export const spanId = (s: ReadableSpan) => s.spanContext().spanId;
export const traceId = (s: ReadableSpan) => s.spanContext().traceId;

export const byOperation = (spans: ReadableSpan[], operation: string) =>
  spans.filter((s) => s.attributes["gen_ai.operation.name"] === operation);

export const event = (s: ReadableSpan, name: string) => s.events.find((ev) => ev.name === name);

export const maskSecrets = (value: unknown): unknown =>
  typeof value === "string"
    ? value.replaceAll("secret", "[masked]")
    : Array.isArray(value)
      ? value.map(maskSecrets)
      : value !== null && typeof value === "object"
        ? Object.fromEntries(Object.entries(value).map(([key, item]) => [key, maskSecrets(item)]))
        : value;
