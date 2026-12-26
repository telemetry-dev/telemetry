import { InMemoryLogRecordExporter } from "@opentelemetry/sdk-logs";
import {
  AggregationTemporality,
  type PushMetricExporter,
  type ResourceMetrics,
} from "@opentelemetry/sdk-metrics";
import { InMemorySpanExporter, type ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { expect } from "vitest";

import { type ClientOverrides, flush, init, type TelemetryClient } from "../src/client.ts";
import type { TelemetryOptions } from "../src/config.ts";

export interface Setup {
  client: TelemetryClient;
  spans: InMemorySpanExporter;
  logs: InMemoryLogRecordExporter;
}

export function setup(options?: TelemetryOptions, overrides?: ClientOverrides): Setup {
  const spans = new InMemorySpanExporter();
  const logs = new InMemoryLogRecordExporter();

  const client = init(
    {
      apiKey: "td_live_test",
      serviceName: "svc",
      environment: "test",
      exportMode: "immediate",
      logLevel: "silent",
      fetch: async () => new Response(null, { status: 200 }),
      ...options,
    },
    { spanExporter: spans, logRecordExporter: logs, ...overrides },
  );

  return { client, spans, logs };
}

export async function finishedSpans(
  exporter: InMemorySpanExporter,
  expectedCount: number,
): Promise<ReadableSpan[]> {
  for (let attempt = 0; attempt < 20; attempt += 1) {
    await flush();
    const spans = exporter.getFinishedSpans();

    if (spans.length === expectedCount) return spans;

    if (spans.length > expectedCount) expect(spans).toHaveLength(expectedCount);
    await Promise.resolve();
  }

  expect(exporter.getFinishedSpans()).toHaveLength(expectedCount);

  return exporter.getFinishedSpans();
}

export async function exportedSpan(exporter: InMemorySpanExporter): Promise<ReadableSpan> {
  const spans = await finishedSpans(exporter, 1);

  return spans[0]!;
}

export function jsonAttr<T>(span: ReadableSpan, key: string): T {
  const value = span.attributes[key];
  expect(String(value)).toBe(value);

  return JSON.parse(String(value)) as T;
}

export async function collectStream(stream: AsyncIterable<unknown>): Promise<unknown[]> {
  const chunks: unknown[] = [];

  for await (const chunk of stream) chunks.push(chunk);

  return chunks;
}

/**
 * The answer to the capture probe that the exporters send before their first export: capture
 * on. Undefined for another request.
 */
export function captureProbeAnswer(init?: RequestInit): Response | undefined {
  return new Headers(init?.headers).has("x-telemetry-dev-capture-probe")
    ? new Response(null, { status: 200, headers: { "x-telemetry-dev-capture": "on" } })
    : undefined;
}

export function makeMetricCapture() {
  const batches: ResourceMetrics[] = [];

  const exporter: PushMetricExporter = {
    export: (resourceMetrics, resultCallback) => {
      batches.push(resourceMetrics);
      resultCallback({ code: 0 });
    },
    selectAggregationTemporality: () => AggregationTemporality.DELTA,
    forceFlush: () => Promise.resolve(),
    shutdown: () => Promise.resolve(),
  };

  return { batches, exporter };
}
