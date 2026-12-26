import type { Attributes } from "@opentelemetry/api";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";

import { telemetryDev } from "../src/index.ts";

/** A middleware whose flushed spans, metrics, and errors land in the returned arrays. */
export function capture() {
  const spans: ReadableSpan[] = [];
  const spanBatches: ReadableSpan[][] = [];
  const metrics: Array<{ type: string; value: number; attributes: Attributes }> = [];
  const errors: unknown[] = [];

  const middleware = telemetryDev(
    { apiKey: "td_live_test", onError: (error) => errors.push(error) },
    {
      sendSpans: async (batch) => {
        spans.push(...batch);
        spanBatches.push(batch);
      },
      recordDuration: (value, attributes) => metrics.push({ type: "duration", value, attributes }),
      recordTokens: (type, value, attributes) => metrics.push({ type, value, attributes }),
    },
  );

  return { middleware, spans, spanBatches, metrics, errors };
}
