import { createServer, type RequestListener } from "node:http";
import type { AddressInfo } from "node:net";

import { InMemoryLogRecordExporter } from "@opentelemetry/sdk-logs";
import {
  AggregationTemporality,
  type PushMetricExporter,
  type ResourceMetrics,
} from "@opentelemetry/sdk-metrics";
import { InMemorySpanExporter } from "@opentelemetry/sdk-trace-base";

import { type ClientOverrides, init, type TelemetryClient } from "../src/client.ts";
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

interface Call {
  url: URL;
  init: RequestInit | undefined;
}

type Reply = Record<string, unknown> | Response | Promise<Response> | Error;

/** Answers each call with the next reply, and repeats the last one. */
export function fakeFetch(...replies: Reply[]) {
  const calls: Call[] = [];

  const fetch = async (input: string | URL, init?: RequestInit) => {
    calls.push({ url: new URL(input), init });
    const reply = replies.length > 1 ? replies.shift()! : replies[0]!;

    if (reply instanceof Error) throw reply;

    if (reply instanceof Response) return reply.clone();

    if (reply instanceof Promise) return (await reply).clone();

    return Response.json(reply);
  };

  return { fetch: fetch as unknown as typeof globalThis.fetch, calls };
}

export async function serve(handler: RequestListener): Promise<{ url: string; close: () => void }> {
  const server = createServer(handler);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;

  return {
    url: `http://127.0.0.1:${port}`,
    close: () => {
      server.closeAllConnections();
      server.close();
    },
  };
}
