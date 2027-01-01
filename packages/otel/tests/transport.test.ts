import { ValueType } from "@opentelemetry/api";
import { ExportResultCode } from "@opentelemetry/core";
import {
  ProtobufLogsSerializer,
  ProtobufMetricsSerializer,
  ProtobufTraceSerializer,
} from "@opentelemetry/otlp-transformer";
import { resourceFromAttributes } from "@opentelemetry/resources";
import type { LogRecordExporter, ReadableLogRecord } from "@opentelemetry/sdk-logs";
import {
  AggregationTemporality,
  type DataPoint,
  DataPointType,
  type PushMetricExporter,
  type ResourceMetrics,
} from "@opentelemetry/sdk-metrics";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  type ReadableSpan,
  SimpleSpanProcessor,
  type SpanExporter,
} from "@opentelemetry/sdk-trace-base";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { createCapturePolicy } from "../src/capture.ts";
import {
  createExportFailures,
  createMetricExporter,
  createLogExporter,
  createTraceExporter,
  otlpHeaders,
} from "../src/transport.ts";

interface Call {
  url: string;
  headers: Record<string, string>;
  body: Uint8Array;
}

function makeFetch(statuses: number[], headers?: Record<string, string>) {
  const calls: Call[] = [];

  const fetchImpl: typeof fetch = (input, init) => {
    if (!init) throw new Error("expected request init");
    calls.push({
      url: input instanceof URL ? input.href : input instanceof Request ? input.url : input,
      headers: init.headers as Record<string, string>,
      body: init.body as Uint8Array,
    });
    const status = statuses[Math.min(calls.length - 1, statuses.length - 1)]!;

    return Promise.resolve(new Response(null, { status, headers }));
  };

  return { calls, fetchImpl };
}

function makeSpans(count: number, attrBytes = 0): ReadableSpan[] {
  const exporter = new InMemorySpanExporter();

  const provider = new BasicTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(exporter)],
    spanLimits: { attributeValueLengthLimit: 10_000_000 },
  });

  const tracer = provider.getTracer("test");

  for (let i = 0; i < count; i += 1) {
    const span = tracer.startSpan(`span-${i}`);

    if (attrBytes > 0) span.setAttribute("payload", "p".repeat(attrBytes));
    span.end();
  }

  return exporter.getFinishedSpans();
}

const target = { url: "https://ingest.example/v1/telemetry", headers: otlpHeaders("td_live_x") };

const exportSpans = (exporter: SpanExporter, spans: ReadableSpan[]): Promise<ExportResultCode> =>
  new Promise((resolve) => exporter.export(spans, (result) => resolve(result.code)));

function makeGaugeMetrics(dataPoints: DataPoint<number>[]): ResourceMetrics {
  return {
    resource: resourceFromAttributes({}),
    scopeMetrics: [
      {
        scope: { name: "s" },
        metrics: [
          {
            descriptor: { name: "gauge", description: "", unit: "", valueType: ValueType.DOUBLE },
            aggregationTemporality: AggregationTemporality.CUMULATIVE,
            dataPointType: DataPointType.GAUGE,
            dataPoints,
          },
        ],
      },
    ],
  };
}

const GAUGE_POINT: DataPoint<number> = {
  attributes: {},
  startTime: [1, 0],
  endTime: [2, 0],
  value: 1,
};

const LOG_RECORD: ReadableLogRecord = {
  hrTime: [1, 0],
  hrTimeObserved: [1, 0],
  body: "log",
  resource: resourceFromAttributes({}),
  instrumentationScope: { name: "test" },
  attributes: {},
  droppedAttributesCount: 0,
};

const exportMetrics = (
  exporter: PushMetricExporter,
  metrics: ResourceMetrics,
): Promise<ExportResultCode> =>
  new Promise((resolve) => exporter.export(metrics, (result) => resolve(result.code)));

test("retries on 429/503 then succeeds", async () => {
  const { calls, fetchImpl } = makeFetch([429, 503, 200]);

  const exporter = createTraceExporter(
    { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_x") },
    { fetchImpl },
  );

  const code = await exportSpans(exporter, makeSpans(1));
  expect(code).toBe(ExportResultCode.SUCCESS);
  expect(calls).toHaveLength(3);
  expect(calls[0]!.headers.authorization).toBe("Bearer td_live_x");
  expect(calls[0]!.headers["content-type"]).toBe("application/x-protobuf");
  expect(calls[0]!.headers["x-telemetry-dev-sdk"]).toBe("@telemetry-dev/otel");
});

test("does not retry non-retryable statuses and reports a series of failures once", async () => {
  const errors: unknown[] = [];
  const { calls, fetchImpl } = makeFetch([400, 400, 200, 400]);

  const exporter = createTraceExporter(
    { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_x") },
    { fetchImpl, onError: (e) => errors.push(e) },
  );

  const code = await exportSpans(exporter, makeSpans(1));
  expect(code).toBe(ExportResultCode.FAILED);
  expect(calls).toHaveLength(1);
  expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.FAILED);
  expect(errors).toHaveLength(1);
  expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.SUCCESS);
  expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.FAILED);
  expect(errors).toHaveLength(2);
});

test("exhausted retries surface as a failed export with onError", async () => {
  const errors: unknown[] = [];
  const { calls, fetchImpl } = makeFetch([503, 503, 503]);

  const exporter = createTraceExporter(
    { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_x") },
    { fetchImpl, onError: (e) => errors.push(e) },
  );

  const code = await exportSpans(exporter, makeSpans(1));
  expect(code).toBe(ExportResultCode.FAILED);
  expect(calls).toHaveLength(3);
  expect(String(errors[0])).toContain("503");
});

test("reports retry-after values beyond the local cap", async () => {
  const errors: unknown[] = [];
  const { calls, fetchImpl } = makeFetch([429, 200], { "retry-after": "60" });

  const exporter = createTraceExporter(
    { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_x") },
    { fetchImpl, onError: (error) => errors.push(error) },
  );

  const code = await exportSpans(exporter, makeSpans(1));
  expect(code).toBe(ExportResultCode.FAILED);
  expect(calls).toHaveLength(1);
  expect(String(errors[0])).toContain("retry-after 60 exceeds 2s retry cap");
});

/** A google.rpc.Status with a code and a message, as the ingest encodes it for protobuf. */
function protobufStatus(code: number, message: string): Uint8Array {
  const text = new TextEncoder().encode(message);
  const varint = (value: number) => {
    const bytes = [];

    for (; value >= 0x80; value >>>= 7) bytes.push((value & 0x7f) | 0x80);
    bytes.push(value);

    return bytes;
  };

  return new Uint8Array([0x08, ...varint(code), 0x12, ...varint(text.length), ...text]);
}

const PROTOBUF = { "content-type": "application/x-protobuf" };
const NO_TELEMETRY = "This API key cannot send telemetry. Create a key with Send telemetry access.";
// Over 127 bytes, so that its length takes two bytes.
const LONG_MESSAGE = `API key was not accepted. ${"x".repeat(120)}`;
const CHECK_KEY =
  "Check TELEMETRY_DEV_API_KEY or apiKey: the key may be mistyped, revoked, or for another server.";

test.each([
  {
    name: "a 403 with a protobuf Status",
    response: () =>
      new Response(protobufStatus(7, NO_TELEMETRY), { status: 403, headers: PROTOBUF }),
    message: `telemetry.dev trace ingest failed: 403 ${NO_TELEMETRY}`,
    rejected: 403,
  },
  {
    name: "a 401 with a protobuf Status of a long message",
    response: () =>
      new Response(protobufStatus(16, LONG_MESSAGE), { status: 401, headers: PROTOBUF }),
    message: `telemetry.dev trace ingest failed: 401 ${LONG_MESSAGE}`,
    line: `telemetry.dev trace ingest failed: 401 ${LONG_MESSAGE}. ${CHECK_KEY}`,
    rejected: 401,
  },
  {
    name: "a 403 with a Status in a body that does not end",
    // Only the first 4096 bytes are read; the rest of the body is not waited for.
    response: () =>
      new Response(
        new ReadableStream({
          start(controller) {
            const status = protobufStatus(7, NO_TELEMETRY);
            const padded = new Uint8Array(5000);
            padded.set(status);
            // Zero padding after the Status; the message is read before it.
            controller.enqueue(padded);
          },
        }),
        { status: 403, headers: PROTOBUF },
      ),
    message: `telemetry.dev trace ingest failed: 403 ${NO_TELEMETRY}`,
    rejected: 403,
  },
  {
    name: "a 401 with a JSON Status",
    response: () =>
      Response.json({ code: 16, message: "API key was not accepted" }, { status: 401 }),
    message: "telemetry.dev trace ingest failed: 401 API key was not accepted",
    line: `telemetry.dev trace ingest failed: 401 API key was not accepted. ${CHECK_KEY}`,
    rejected: 401,
  },
  {
    name: "a 400 with a body of another type",
    // Bytes that read as a protobuf Status, from a proxy that answers with text.
    response: () =>
      new Response("\x12\x04oops", { status: 400, headers: { "content-type": "text/plain" } }),
    message: "telemetry.dev trace ingest failed: 400",
    rejected: undefined,
  },
  {
    name: "an ingest that cannot be reached",
    response: (): Response => {
      throw new TypeError("fetch failed", { cause: new Error("connect ECONNREFUSED") });
    },
    message: "fetch failed",
    line: "telemetry.dev export failed: fetch failed (connect ECONNREFUSED). Check the network and the ingest URL (TELEMETRY_DEV_BASE_URL or baseUrl).",
    rejected: undefined,
  },
  {
    name: "a timeout of a custom fetch",
    response: (): Response => {
      throw new DOMException("The operation was aborted due to timeout", "TimeoutError");
    },
    message: "The operation was aborted due to timeout",
    // Not the export timeout of this SDK: exportTimeoutMillis does not help.
    line: "telemetry.dev export failed: The operation was aborted due to timeout. Check the network and the ingest URL (TELEMETRY_DEV_BASE_URL or baseUrl).",
    rejected: undefined,
  },
  {
    name: "a bug after the response, such as a custom fetch that returns no headers",
    response: () => ({}) as Response,
    message: "Cannot read properties of undefined (reading 'get')",
    // The error itself, with its stack: it is not a network failure.
    line: null,
    rejected: undefined,
  },
])("$name reports the message of the ingest", async ({ response, message, line, rejected }) => {
  const logged = vi.spyOn(console, "error").mockImplementation(() => {});
  const errors: Error[] = [];
  const failures = createExportFailures((error) => errors.push(error));
  let reached = false;
  const fetchImpl: typeof fetch = () =>
    Promise.resolve(reached ? new Response(null, { status: 200 }) : response());
  const exporter = createTraceExporter(
    { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_x") },
    { fetchImpl, failures },
  );

  expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.FAILED);
  expect(errors.map((error) => error.message)).toEqual([message]);
  expect(failures.rejected?.status).toBe(rejected);
  expect(failures.failure).toBe(errors[0]);
  // A refusal or an unreached ingest logs one line with what to do; another error keeps its stack.
  expect(logged.mock.calls).toEqual([
    ["[telemetry.dev]", line === null ? errors[0] : (line ?? message)],
  ]);

  // An export that reaches the ingest ends the rejection.
  reached = true;
  expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.SUCCESS);
  expect(failures.rejected).toBeUndefined();
  expect(failures.failure).toBeUndefined();
  logged.mockRestore();
});

test("an API key that is not a valid header value is not reported as an unreached ingest", async () => {
  const logged = vi.spyOn(console, "error").mockImplementation(() => {});
  const errors: Error[] = [];
  const failures = createExportFailures((error) => errors.push(error));
  const exporter = createTraceExporter(
    // Headers trims a final newline; a control character inside the value fails.
    { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_secret\u0000") },
    { fetchImpl: () => Promise.reject(new Error("not reached")), failures },
  );

  expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.FAILED);
  expect(errors).toHaveLength(1);
  // One line with what to check, no network advice, and never the key.
  expect(logged.mock.calls).toEqual([
    [
      "[telemetry.dev]",
      "telemetry.dev export failed (TypeError). Check TELEMETRY_DEV_API_KEY or apiKey for a line break, a control character, or a character pasted by mistake, such as a zero-width space.",
    ],
  ]);
  expect(failures.failure).toBe(errors[0]);
  expect(JSON.stringify([errors[0]!.message, String(errors[0]!.cause)])).not.toContain(
    "td_live_secret",
  );
  logged.mockRestore();
});

describe("retry-after", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  const startExport = (statuses: number[], headers: Record<string, string>) => {
    const { calls, fetchImpl } = makeFetch(statuses, headers);

    return {
      calls,
      pending: exportSpans(createTraceExporter(target, { fetchImpl }), makeSpans(1)),
    };
  };

  test("sets the delay before the next attempt", async () => {
    const { calls, pending } = startExport([503, 200], { "retry-after": "1" });
    await vi.advanceTimersByTimeAsync(999);
    expect(calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toHaveLength(2);
    expect(await pending).toBe(ExportResultCode.SUCCESS);
  });

  test("waits when retry-after fits under the cap", async () => {
    const { calls, pending } = startExport([503, 200], { "retry-after": "2" });
    await vi.advanceTimersByTimeAsync(1999);
    expect(calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toHaveLength(2);
    expect(await pending).toBe(ExportResultCode.SUCCESS);
  });

  test("an HTTP date sets the delay relative to now", async () => {
    vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));

    const { calls, pending } = startExport([503, 200], {
      "retry-after": new Date(Date.now() + 1000).toUTCString(),
    });

    await vi.advanceTimersByTimeAsync(999);
    expect(calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toHaveLength(2);
    expect(await pending).toBe(ExportResultCode.SUCCESS);
  });

  test.each(["Thursday, 01-Jan-26 00:00:01 GMT", "Thu Jan  1 00:00:01 2026"])(
    "accepts obsolete HTTP date %s",
    async (retryAfter) => {
      vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));
      const { calls, pending } = startExport([503, 200], { "retry-after": retryAfter });
      await vi.advanceTimersByTimeAsync(999);
      expect(calls).toHaveLength(1);
      await vi.advanceTimersByTimeAsync(1);
      expect(calls).toHaveLength(2);
      expect(await pending).toBe(ExportResultCode.SUCCESS);
    },
  );

  test("falls back to the fixed schedule when unparseable", async () => {
    const { calls, pending } = startExport([503, 200], { "retry-after": "soon" });
    await vi.advanceTimersByTimeAsync(100);
    expect(calls).toHaveLength(2);
    expect(await pending).toBe(ExportResultCode.SUCCESS);
  });

  test.each([
    "+1",
    "1.5",
    "2026-01-01T00:00:01Z",
    "Thu, 31 Feb 2026 00:00:01 GMT",
    "Fri, 01 Jan 2026 00:00:01 GMT",
    "Friday, 01-Jan-26 00:00:01 GMT",
    "Thursday, 31-Feb-26 00:00:01 GMT",
    "Fri Jan  1 00:00:01 2026",
    "Thu Feb 31 00:00:01 2026",
    "January 1, 2026 00:00:01 GMT",
  ])("falls back to the fixed schedule for invalid value %s", async (retryAfter) => {
    vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));
    const { calls, pending } = startExport([503, 200], { "retry-after": retryAfter });
    await vi.advanceTimersByTimeAsync(99);
    expect(calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toHaveLength(2);
    expect(await pending).toBe(ExportResultCode.SUCCESS);
  });
});

const gunzip = async (body: Uint8Array) =>
  new Uint8Array(
    await new Response(
      new Blob([body as Uint8Array<ArrayBuffer>])
        .stream()
        .pipeThrough(new DecompressionStream("gzip")),
    ).arrayBuffer(),
  );

test.each([
  { name: "large", attrBytes: 10_000, compressionStream: true, encoding: "gzip" },
  { name: "small", attrBytes: 0, compressionStream: true, encoding: undefined },
  {
    name: "large without CompressionStream",
    attrBytes: 10_000,
    compressionStream: false,
    encoding: undefined,
  },
])(
  "$name batches post the serialized request with content-encoding $encoding",
  async ({ attrBytes, compressionStream, encoding }) => {
    if (!compressionStream) vi.stubGlobal("CompressionStream", undefined);

    try {
      const { calls, fetchImpl } = makeFetch([200]);
      const spans = makeSpans(1, attrBytes);
      const serialized = ProtobufTraceSerializer.serializeRequest(spans)!;
      expect(await exportSpans(createTraceExporter(target, { fetchImpl }), spans)).toBe(
        ExportResultCode.SUCCESS,
      );
      expect(calls).toHaveLength(1);
      const { headers, body } = calls[0]!;
      expect(headers["content-encoding"]).toBe(encoding);
      expect(body.byteLength < serialized.byteLength).toBe(encoding === "gzip");
      expect(encoding === "gzip" ? await gunzip(body) : body).toEqual(serialized);
    } finally {
      vi.unstubAllGlobals();
    }
  },
);

const MAX_BODY_BYTES = 16 * 1024 * 1024;

const countByte = (body: Uint8Array, char: string) => {
  const code = char.charCodeAt(0);
  let count = 0;

  for (const byte of body) if (byte === code) count += 1;

  return count;
};

// Payloads near the 16 MiB limit take seconds to serialize.
const LARGE_PAYLOAD_TIMEOUT_MS = 30_000;

test(
  "oversized batches split into multiple POSTs that each fit the limit and get their own timeout",
  async () => {
    const { calls, fetchImpl } = makeFetch([200]);
    const REQUEST_MS = 600;

    const slowFetch: typeof fetch = (input, init) =>
      new Promise((resolve) => setTimeout(() => resolve(fetchImpl(input, init)), REQUEST_MS));

    // Two requests take longer than one timeout, so a timeout over the whole export fails this.
    const exporter = createTraceExporter(
      { url: "https://ingest.example/v1/traces", headers: otlpHeaders("td_live_x") },
      { fetchImpl: slowFetch, exportTimeoutMillis: 1_000 },
    );

    // Two 9 MB spans: together they exceed the 16 MiB limit, each one fits.
    const code = await exportSpans(exporter, makeSpans(2, 9_000_000));
    expect(code).toBe(ExportResultCode.SUCCESS);
    expect(calls).toHaveLength(2);

    for (const call of calls) {
      const body = await gunzip(call.body);
      expect(body.byteLength).toBeLessThanOrEqual(MAX_BODY_BYTES);
      expect(countByte(body, "p")).toBeGreaterThanOrEqual(9_000_000);
    }
  },
  LARGE_PAYLOAD_TIMEOUT_MS,
);

// The flag's key followed by its value, an AnyValue with bool_value true.
const TRUNCATED_FLAG = Buffer.from("telemetry.dev.capture.truncated\x12\x02\x10\x01", "latin1");

const oversizedAttributes = {
  first: "a".repeat(10_000_000),
  other: "z".repeat(9_000_000),
  keep: "kept",
};

test.each([
  {
    name: "span",
    send: (fetchImpl: typeof fetch, onError: (error: Error) => void) => {
      const [span] = makeSpans(1);
      const record = Object.create(span!, { attributes: { value: oversizedAttributes } });

      return exportSpans(createTraceExporter(target, { fetchImpl, onError }), [record]);
    },
  },
  {
    name: "log record",
    send: (fetchImpl: typeof fetch, onError: (error: Error) => void) =>
      new Promise<ExportResultCode>((resolve) =>
        createLogExporter(target, { fetchImpl, onError }).export(
          [{ ...LOG_RECORD, attributes: oversizedAttributes }],
          (result) => resolve(result.code),
        ),
      ),
  },
])(
  "a $name over the limit is sent with its longest attribute cut and flagged",
  async ({ send }) => {
    const errors: Error[] = [];
    const { calls, fetchImpl } = makeFetch([200]);

    expect(await send(fetchImpl, (error) => errors.push(error))).toBe(ExportResultCode.SUCCESS);
    expect(calls).toHaveLength(1);
    const body = await gunzip(calls[0]!.body);
    const text = new TextDecoder().decode(body);

    // Only the excess is cut: the request ends up just under the limit, not far below it.
    expect(body.byteLength).toBeLessThanOrEqual(MAX_BODY_BYTES);
    expect(body.byteLength).toBeGreaterThan(MAX_BODY_BYTES - 64);
    // The shorter attribute is whole; span and trace ids can add a few more "z" bytes.
    expect(countByte(body, "z")).toBeGreaterThanOrEqual(9_000_000);
    expect(text).toContain("a...[truncated]");
    expect(text).toContain("kept");
    expect(Buffer.from(body).includes(TRUNCATED_FLAG)).toBe(true);
    expect(String(errors[0])).toContain("longest values were truncated");
  },
  LARGE_PAYLOAD_TIMEOUT_MS,
);

test(
  "a log record whose message is over the limit is sent with its message cut and flagged",
  async () => {
    const errors: Error[] = [];
    const { calls, fetchImpl } = makeFetch([200]);

    const code = await new Promise<ExportResultCode>((resolve) =>
      createLogExporter(target, { fetchImpl, onError: (error) => errors.push(error) }).export(
        [{ ...LOG_RECORD, body: "b".repeat(17_000_000), attributes: { keep: "kept" } }],
        (result) => resolve(result.code),
      ),
    );

    expect(code).toBe(ExportResultCode.SUCCESS);
    expect(calls).toHaveLength(1);
    const body = await gunzip(calls[0]!.body);
    const text = new TextDecoder().decode(body);
    expect(body.byteLength).toBeLessThanOrEqual(MAX_BODY_BYTES);
    expect(body.byteLength).toBeGreaterThan(MAX_BODY_BYTES - 64);
    expect(text).toContain("b...[truncated]");
    expect(text).toContain("kept");
    expect(Buffer.from(body).includes(TRUNCATED_FLAG)).toBe(true);
    expect(String(errors[0])).toContain("longest values were truncated");
  },
  LARGE_PAYLOAD_TIMEOUT_MS,
);

test(
  "a span that fits once its multi-byte text is cut is sent, not dropped",
  async () => {
    const [span] = makeSpans(1);

    const withPayload = (length: number): ReadableSpan =>
      Object.create(span!, {
        attributes: { value: { payload: ["p".repeat(length)], emoji: "🤖".repeat(100) } },
      });

    // The array cannot be cut. Cutting the emoji to the marker removes 386 bytes but only 186
    // UTF-16 units, so the count of units alone says the span still does not fit.
    const base = ProtobufTraceSerializer.serializeRequest([withPayload(16_000_000)])!.byteLength;
    const record = withPayload(16_000_000 + MAX_BODY_BYTES - base + 300);
    const { calls, fetchImpl } = makeFetch([200]);

    expect(await exportSpans(createTraceExporter(target, { fetchImpl }), [record])).toBe(
      ExportResultCode.SUCCESS,
    );
    expect(calls).toHaveLength(1);
    const body = await gunzip(calls[0]!.body);
    expect(body.byteLength).toBeLessThanOrEqual(MAX_BODY_BYTES);
    expect(Buffer.from(body).includes(TRUNCATED_FLAG)).toBe(true);
    expect(new TextDecoder().decode(body)).not.toContain("🤖");
  },
  LARGE_PAYLOAD_TIMEOUT_MS,
);

test(
  "a split batch stops at its first failed request",
  async () => {
    const { calls, fetchImpl } = makeFetch([400]);
    const exporter = createTraceExporter(target, { fetchImpl });

    // Two 9 MB spans: together they exceed the 16 MiB limit, so the batch splits in two.
    expect(await exportSpans(exporter, makeSpans(2, 9_000_000))).toBe(ExportResultCode.FAILED);
    expect(calls).toHaveLength(1);
  },
  LARGE_PAYLOAD_TIMEOUT_MS,
);

test(
  "a span over the limit without a string to cut is dropped with onError and does not end a failure series",
  async () => {
    const errors: unknown[] = [];
    const { calls, fetchImpl } = makeFetch([400]);
    const exporter = createTraceExporter(target, { fetchImpl, onError: (e) => errors.push(e) });
    const [span] = makeSpans(1);
    // Nothing in it can be cut, so it is dropped without a request.
    const dropped = Object.create(span!, {
      attributes: { value: { payload: ["p".repeat(17_000_000)] } },
    });

    expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.FAILED);
    expect(await exportSpans(exporter, [dropped])).toBe(ExportResultCode.SUCCESS);
    expect(await exportSpans(exporter, makeSpans(1))).toBe(ExportResultCode.FAILED);
    expect(calls).toHaveLength(2);
    // The first failure and the drop; the second failure continues the series.
    expect(errors).toHaveLength(2);
    expect(String(errors[1])).toContain("exceeds max export size, dropped");
  },
  LARGE_PAYLOAD_TIMEOUT_MS,
);

test("metric exporter skips POSTs when every data point set is empty", async () => {
  const { calls, fetchImpl } = makeFetch([200]);

  const exporter = createMetricExporter(
    { url: "https://ingest.example/v1/metrics", headers: otlpHeaders("td_live_x") },
    { fetchImpl },
  );

  const code = await exportMetrics(exporter, makeGaugeMetrics([]));
  expect(code).toBe(ExportResultCode.SUCCESS);
  expect(calls).toHaveLength(0);
});

test.each([429, 503])("metric exporter retries status %s", async (status) => {
  const { calls, fetchImpl } = makeFetch([status, 200]);

  const exporter = createMetricExporter(
    { url: "https://ingest.example/v1/metrics", headers: otlpHeaders("td_live_x") },
    { fetchImpl },
  );

  const code = await exportMetrics(exporter, makeGaugeMetrics([GAUGE_POINT]));
  expect(code).toBe(ExportResultCode.SUCCESS);
  expect(calls).toHaveLength(2);
  expect(calls[1]!.body).toEqual(calls[0]!.body);
});

test("metric exporter exhausts retries for a network failure", async () => {
  const errors: unknown[] = [];
  let calls = 0;

  const fetchImpl: typeof fetch = () => {
    calls += 1;

    return Promise.reject(new Error("connection reset"));
  };

  const exporter = createMetricExporter(
    { url: "https://ingest.example/v1/metrics", headers: otlpHeaders("td_live_x") },
    { fetchImpl, onError: (e) => errors.push(e) },
  );

  const code = await exportMetrics(exporter, makeGaugeMetrics([GAUGE_POINT]));
  expect(code).toBe(ExportResultCode.FAILED);
  expect(calls).toBe(3);
  expect(String(errors[0])).toContain("connection reset");
});

const lifecycleCases = [
  {
    name: "trace",
    create: (fetchImpl: typeof fetch) => createTraceExporter(target, { fetchImpl }),
    start: (exporter: SpanExporter, callback: (code: ExportResultCode) => void) =>
      exporter.export(makeSpans(1), (result) => callback(result.code)),
  },
  {
    name: "log",
    create: (fetchImpl: typeof fetch) => createLogExporter(target, { fetchImpl }),
    start: (exporter: LogRecordExporter, callback: (code: ExportResultCode) => void) =>
      exporter.export([LOG_RECORD], (result) => callback(result.code)),
  },
  {
    name: "metric",
    create: (fetchImpl: typeof fetch) => createMetricExporter(target, { fetchImpl }),
    start: (exporter: PushMetricExporter, callback: (code: ExportResultCode) => void) =>
      exporter.export(makeGaugeMetrics([GAUGE_POINT]), (result) => callback(result.code)),
  },
] as const;

describe.each(lifecycleCases)("$name exporter lifecycle", ({ create, start }) => {
  test("shutdown waits for active sends and rejects later exports", async () => {
    let resolveFetch: ((response: Response) => void) | undefined;

    const fetchImpl: typeof fetch = () =>
      new Promise((resolve) => {
        resolveFetch = resolve;
      });

    const exporter = create(fetchImpl);
    const events: string[] = [];
    start(exporter as never, (code) => events.push(`active:${code}`));
    await vi.waitFor(() => expect(resolveFetch).toBeDefined());

    const shutdown = exporter.shutdown().then(() => {
      events.push("shutdown");
    });

    await Promise.resolve();
    expect(events).toEqual([]);
    start(exporter as never, (code) => events.push(`late:${code}`));
    expect(events).toEqual([`late:${ExportResultCode.FAILED}`]);
    resolveFetch!(new Response(null, { status: 200 }));
    await shutdown;
    expect(events).toEqual([
      `late:${ExportResultCode.FAILED}`,
      `active:${ExportResultCode.SUCCESS}`,
      "shutdown",
    ]);
  });

  test("forceFlush resolves after every send active when it begins", async () => {
    const resolvers: Array<(response: Response) => void> = [];

    const fetchImpl: typeof fetch = () =>
      new Promise((resolve) => {
        resolvers.push(resolve);
      });

    const exporter = create(fetchImpl);
    const events: string[] = [];
    start(exporter as never, (code) => events.push(`first:${code}`));
    start(exporter as never, (code) => events.push(`second:${code}`));
    await vi.waitFor(() => expect(resolvers).toHaveLength(2));

    const flush = exporter.forceFlush!().then(() => {
      events.push("flush");
    });

    resolvers[0]!(new Response(null, { status: 200 }));
    await vi.waitFor(() => expect(events).toEqual([`first:${ExportResultCode.SUCCESS}`]));
    resolvers[1]!(new Response(null, { status: 200 }));
    await flush;
    expect(events).toEqual([
      `first:${ExportResultCode.SUCCESS}`,
      `second:${ExportResultCode.SUCCESS}`,
      "flush",
    ]);
  });
});

test("forceFlush waits through a retry delay", async () => {
  vi.useFakeTimers();

  try {
    const { calls, fetchImpl } = makeFetch([503, 200]);
    const exporter = createTraceExporter(target, { fetchImpl });
    exporter.export(makeSpans(1), () => undefined);
    let flushed = false;

    const flush = exporter.forceFlush!().then(() => {
      flushed = true;
    });

    await vi.advanceTimersByTimeAsync(99);
    expect(calls).toHaveLength(1);
    expect(flushed).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    await flush;
    expect(calls).toHaveLength(2);
  } finally {
    vi.useRealTimers();
  }
});

test.each([
  ["trace", ProtobufTraceSerializer],
  ["log", ProtobufLogsSerializer],
  ["metric", ProtobufMetricsSerializer],
] as const)(
  "%s serializer throws produce a failed result without stranding flush",
  async (name, serializer) => {
    vi.spyOn(serializer, "serializeRequest").mockImplementationOnce(() => {
      throw new Error("serialize failed");
    });
    const { fetchImpl } = makeFetch([200]);
    const lifecycle = lifecycleCases.find((entry) => entry.name === name)!;
    const exporter = lifecycle.create(fetchImpl);
    const results: ExportResultCode[] = [];
    lifecycle.start(exporter as never, (code) => results.push(code));
    await expect(exporter.forceFlush!()).resolves.toBeUndefined();
    expect(results).toEqual([ExportResultCode.FAILED]);
  },
);

test("callback and onError throws do not strand lifecycle state", async () => {
  const exporter = createTraceExporter(target, {
    fetchImpl: () => Promise.resolve(new Response(null, { status: 400 })),
    onError: () => {
      throw new Error("onError failed");
    },
  });

  exporter.export(makeSpans(1), () => {
    throw new Error("callback failed");
  });
  await expect(exporter.forceFlush!()).resolves.toBeUndefined();
  await expect(exporter.shutdown()).resolves.toBeUndefined();
});

test("never-settling sends time out once and release lifecycle state", async () => {
  const spans = makeSpans(1);
  vi.useFakeTimers();

  try {
    const signals: AbortSignal[] = [];
    const results: ExportResultCode[][] = [[], []];

    const fetchImpl: typeof fetch = (_input, init) => {
      signals.push(init!.signal!);

      return new Promise(() => undefined);
    };

    const exporter = createTraceExporter(target, {
      fetchImpl,
      exportTimeoutMillis: 100,
      onError: () => {
        throw new Error("onError failed");
      },
    });

    exporter.export(spans, (result) => {
      results[0]!.push(result.code);
      throw new Error("callback failed");
    });
    exporter.export(spans, (result) => results[1]!.push(result.code));
    await Promise.resolve();
    await Promise.resolve();
    expect(signals).toHaveLength(2);

    const flush = exporter.forceFlush!();
    const shutdown = exporter.shutdown();
    await vi.advanceTimersByTimeAsync(100);
    await expect(flush).resolves.toBeUndefined();
    await expect(shutdown).resolves.toBeUndefined();

    expect(results).toEqual([[ExportResultCode.FAILED], [ExportResultCode.FAILED]]);
    expect(signals.every((signal) => signal.aborted)).toBe(true);
    expect(vi.getTimerCount()).toBe(0);

    exporter.export(spans, (result) => results[0]!.push(result.code));
    expect(results[0]).toEqual([ExportResultCode.FAILED, ExportResultCode.FAILED]);
    expect(signals).toHaveLength(2);
    expect(vi.getTimerCount()).toBe(0);
  } finally {
    vi.useRealTimers();
  }
});

test.each([-1, Number.NaN, Number.POSITIVE_INFINITY, 2_147_483_648])(
  "invalid export timeout %s uses the default",
  async (exportTimeoutMillis) => {
    vi.useFakeTimers();

    try {
      const signals: AbortSignal[] = [];
      const results: ExportResultCode[] = [];

      const exporter = createTraceExporter(target, {
        fetchImpl: (_input, init) => {
          signals.push(init!.signal!);

          return new Promise(() => undefined);
        },
        exportTimeoutMillis,
      });

      exporter.export(makeSpans(1), (result) => results.push(result.code));
      await Promise.resolve();
      await Promise.resolve();

      await vi.advanceTimersByTimeAsync(29_999);
      expect(results).toEqual([]);
      expect(signals[0]!.aborted).toBe(false);
      await vi.advanceTimersByTimeAsync(1);
      expect(results).toEqual([ExportResultCode.FAILED]);
      expect(signals[0]!.aborted).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  },
);

describe("the project's capture answer", () => {
  const PROBE_HEADER = "x-telemetry-dev-capture-probe";

  /** Answers the probe and each export with the next status and capture answer of `answers`. */
  function ingest(
    answers: { status?: number; capture?: string; reject?: boolean; message?: string }[],
  ) {
    const requests: { probe: boolean; contentType: string; text: string }[] = [];

    const fetchImpl: typeof fetch = async (_input, init) => {
      const headers = new Headers(init!.headers);
      const raw = init!.body as string | Uint8Array;
      const body =
        headers.get("content-encoding") === "gzip" ? await gunzip(raw as Uint8Array) : raw;
      requests.push({
        probe: headers.has(PROBE_HEADER),
        contentType: headers.get("content-type") ?? "",
        text: typeof body === "string" ? body : new TextDecoder().decode(body),
      });
      const answer = answers[Math.min(requests.length - 1, answers.length - 1)]!;

      if (answer.reject) throw new TypeError("fetch failed");

      return new Response(
        answer.message === undefined ? null : JSON.stringify({ message: answer.message }),
        {
          status: answer.status ?? 200,
          headers: {
            "content-type": "application/json",
            ...(answer.capture === undefined ? {} : { "x-telemetry-dev-capture": answer.capture }),
          },
        },
      );
    };

    return { requests, fetchImpl };
  }

  /** A chat span with content, a tool list, an exception, and a non-content attribute. */
  function chatSpan(): ReadableSpan {
    const exporter = new InMemorySpanExporter();
    const provider = new BasicTracerProvider({
      resource: resourceFromAttributes({ "deployment.environment.name": "staging" }),
      spanProcessors: [new SimpleSpanProcessor(exporter)],
    });
    const span = provider.getTracer("test").startSpan("chat");
    span.setAttributes({
      "gen_ai.request.model": "model-kept",
      "gen_ai.input.messages": "secret-prompt",
      "gen_ai.output.messages": "secret-reply",
      "ai.response.reasoning": "secret-reasoning",
      "ai.response.files": "secret-file",
      "pi.cwd": "secret-pi-cwd",
      "omp.cwd": "secret-omp-cwd",
      "cursor.workspace": "secret-workspace",
      "cursor.file_path": "secret-file-path",
      "cursor.edit_count": 7,
      "cursor.generation_id": "generation-kept",
      "pi.session.reason": "pi-reason-kept",
      "omp.turn.index": 3,
      "gen_ai.tool.definitions": JSON.stringify([
        { type: "function", name: "lookup", description: "secret-description" },
      ]),
    });
    span.addEvent("exception", {
      "exception.type": "TypeErrorKept",
      "exception.message": "secret-error",
    });
    span.end();

    return exporter.getFinishedSpans()[0]!;
  }

  test("capture off leaves content out, keeps the rest, and marks the span", async () => {
    const { requests, fetchImpl } = ingest([{ capture: "off" }]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    expect(await exportSpans(exporter, [chatSpan()])).toBe(ExportResultCode.SUCCESS);

    const [probe, sent] = requests;
    expect(probe).toMatchObject({ probe: true, contentType: "application/json" });
    expect(JSON.parse(probe!.text)).toEqual({
      resourceSpans: [
        {
          resource: {
            attributes: expect.arrayContaining([
              { key: "deployment.environment.name", value: { stringValue: "staging" } },
            ]),
          },
        },
      ],
    });
    expect(sent!.probe).toBe(false);

    for (const secret of [
      "secret-prompt",
      "secret-reply",
      "secret-reasoning",
      "secret-file",
      "secret-description",
      "secret-error",
      "secret-pi-cwd",
      "secret-omp-cwd",
      "secret-workspace",
      "secret-file-path",
    ]) {
      expect(sent!.text).not.toContain(secret);
    }

    for (const kept of [
      "model-kept",
      "TypeErrorKept",
      '{"type":"function","name":"lookup"}',
      "generation-kept",
      "cursor.edit_count",
      "pi-reason-kept",
      "omp.turn.index",
    ]) {
      expect(sent!.text).toContain(kept);
    }
    expect(sent!.text).toContain("telemetry.dev.capture.omitted");
  });

  test("capture on sends the span as recorded", async () => {
    const { requests, fetchImpl } = ingest([{ capture: "on" }]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    await exportSpans(exporter, [chatSpan()]);

    expect(requests.map((request) => request.probe)).toEqual([true, false]);
    expect(requests[1]!.text).toContain("secret-prompt");
    expect(requests[1]!.text).toContain("secret-description");
    expect(requests[1]!.text).toContain("secret-workspace");
    expect(requests[1]!.text).not.toContain("telemetry.dev.capture.omitted");
  });

  test("the probe calls fetch as a plain function, as Workers and browsers need", async () => {
    const { requests, fetchImpl } = ingest([{ capture: "on" }]);
    // A strict function called as a method of an object gets that object as `this`.
    const strictFetch: typeof fetch = function (this: unknown, input, init) {
      if (this !== undefined) throw new TypeError("Illegal invocation");

      return fetchImpl(input, init);
    };
    const exporter = createTraceExporter(target, {
      fetchImpl: strictFetch,
      capture: createCapturePolicy(),
    });

    await exportSpans(exporter, [chatSpan()]);

    expect(requests.map((request) => request.probe)).toEqual([true, false]);
    expect(requests[1]!.text).toContain("secret-prompt");
  });

  test("a probe that never settles leaves content out of the export that waits for it", async () => {
    vi.useFakeTimers();

    try {
      const { requests, fetchImpl } = ingest([{ capture: "on" }]);
      const capture = createCapturePolicy();
      const exporter = createTraceExporter(target, { fetchImpl, capture });
      // On Workers, the probe of a request that ended.
      void capture.allows(() => new Promise(() => {}));

      const waiting = exportSpans(exporter, [chatSpan()]);
      await vi.advanceTimersByTimeAsync(2_000);
      expect(await waiting).toBe(ExportResultCode.SUCCESS);
      await exportSpans(exporter, [chatSpan()]);

      expect(requests.map((request) => request.probe)).toEqual([false, false]);
      expect(requests[0]!.text).not.toContain("secret-prompt");
      expect(requests[1]!.text).toContain("secret-prompt");
    } finally {
      vi.useRealTimers();
    }
  });

  test("one probe serves the trace and log exporters of one policy", async () => {
    const { requests, fetchImpl } = ingest([{ capture: "on" }]);
    const capture = createCapturePolicy();
    const traces = createTraceExporter(target, { fetchImpl, capture });
    const logs = createLogExporter(target, { fetchImpl, capture });

    const log = { ...LOG_RECORD, attributes: { "exception.message": "secret-log-error" } };

    await Promise.all([
      exportSpans(traces, [chatSpan()]),
      new Promise((resolve) => logs.export([log], resolve)),
    ]);

    expect(requests.filter((request) => request.probe)).toHaveLength(1);
    expect(requests).toHaveLength(3);
    // The log export started during the probe, waited for it, and took its answer.
    const sentLog = requests.find((request) => request.text.includes("secret-log-error"));
    expect(sentLog?.text).not.toContain("telemetry.dev.capture.omitted");
  });

  test("a failed probe leaves content out until an export's answer, and is not repeated", async () => {
    const { requests, fetchImpl } = ingest([{ reject: true }, { capture: "on" }]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    await exportSpans(exporter, [chatSpan()]);
    await exportSpans(exporter, [chatSpan()]);

    // The probe has one attempt; the first export goes without content and answers on.
    expect(requests.map((request) => request.probe)).toEqual([true, false, false]);
    expect(requests[1]!.text).not.toContain("secret-prompt");
    expect(requests[2]!.text).toContain("secret-prompt");
  });

  test("an answer that turns off applies to the next export", async () => {
    const { requests, fetchImpl } = ingest([{ capture: "on" }, { capture: "off" }]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    await exportSpans(exporter, [chatSpan()]);
    await exportSpans(exporter, [chatSpan()]);

    expect(requests[1]!.text).toContain("secret-prompt");
    expect(requests[2]!.text).not.toContain("secret-prompt");
  });

  test.each([
    { name: "the empty payload 400", status: 400, message: "Request contains no spans" },
    { name: "a success without the header", status: 200, message: undefined },
  ])("an ingest that answers the probe with $name gets content", async ({ status, message }) => {
    const { requests, fetchImpl } = ingest([{ status, message }, { status: 200 }]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    expect(await exportSpans(exporter, [chatSpan()])).toBe(ExportResultCode.SUCCESS);
    expect(requests[1]!.text).toContain("secret-prompt");
  });

  test("a probe 400 that is not the empty payload's leaves content out", async () => {
    const { requests, fetchImpl } = ingest([
      { status: 400, message: "Failed to decompress gzip body" },
      { status: 200 },
    ]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    await exportSpans(exporter, [chatSpan()]);

    expect(requests[1]!.text).not.toContain("secret-prompt");
  });

  test("a refused probe leaves content out", async () => {
    const { requests, fetchImpl } = ingest([{ status: 403 }, { status: 403 }]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    await exportSpans(exporter, [chatSpan()]);

    expect(requests[1]!.text).not.toContain("secret-prompt");
  });

  test("only the probe's 400 reads as an older ingest, not an export's", async () => {
    const { requests, fetchImpl } = ingest([
      { reject: true },
      { status: 400, message: "Request contains no spans" },
      { status: 200 },
    ]);
    const exporter = createTraceExporter(target, { fetchImpl, capture: createCapturePolicy() });

    await exportSpans(exporter, [chatSpan()]);
    await exportSpans(exporter, [chatSpan()]);

    expect(requests.map((request) => request.probe)).toEqual([true, false, false]);
    expect(requests[2]!.text).not.toContain("secret-prompt");
  });

  test("a late answer to an earlier request does not overwrite a newer one", async () => {
    const traceTarget = { ...target, url: "https://ingest.example/v1/traces" };
    const logTarget = { ...target, url: "https://ingest.example/v1/logs" };
    const sentSpans: string[] = [];
    let releaseLogs!: () => void;
    const logsHeld = new Promise<void>((resolve) => (releaseLogs = resolve));
    let logSent!: () => void;
    const logStarted = new Promise<void>((resolve) => (logSent = resolve));

    // The project turns capture off: the log export, sent first, still answers on but arrives
    // after the trace export that answers off.
    const fetchImpl: typeof fetch = async (input, init) => {
      const headers = new Headers(init!.headers);
      const answer = (capture: string) =>
        new Response(null, { status: 200, headers: { "x-telemetry-dev-capture": capture } });

      if (headers.has(PROBE_HEADER)) return answer("on");

      const url = input instanceof Request ? input.url : input.toString();

      if (url.endsWith("/v1/logs")) {
        logSent();
        await logsHeld;

        return answer("on");
      }
      const raw = init!.body as Uint8Array;
      const body = headers.get("content-encoding") === "gzip" ? await gunzip(raw) : raw;
      sentSpans.push(new TextDecoder().decode(body));

      return answer("off");
    };
    const capture = createCapturePolicy();
    const traces = createTraceExporter(traceTarget, { fetchImpl, capture });
    const logs = createLogExporter(logTarget, { fetchImpl, capture });

    await exportSpans(traces, [chatSpan()]);
    const logExport = new Promise((resolve) => logs.export([LOG_RECORD], resolve));
    await logStarted;
    await exportSpans(traces, [chatSpan()]);
    releaseLogs();
    await logExport;
    await exportSpans(traces, [chatSpan()]);

    expect(sentSpans).toHaveLength(3);
    expect(sentSpans[2]).not.toContain("secret-prompt");
  });

  test("a retry sent after another export's request gives the newer answer", async () => {
    const traceTarget = { ...target, url: "https://ingest.example/v1/traces" };
    const logTarget = { ...target, url: "https://ingest.example/v1/logs" };
    const sentSpans: string[] = [];
    let traceAttempts = 0;
    let firstAttemptDone!: () => void;
    const firstAttempt = new Promise<void>((resolve) => (firstAttemptDone = resolve));

    // The first span export gets a 503; while it waits to retry, a log export answers on; then
    // the project turns capture off, and the retry answers off.
    const fetchImpl: typeof fetch = async (input, init) => {
      const headers = new Headers(init!.headers);
      const answer = (capture: string) =>
        new Response(null, { status: 200, headers: { "x-telemetry-dev-capture": capture } });
      const url = input instanceof Request ? input.url : input.toString();

      if (headers.has(PROBE_HEADER) || url.endsWith("/v1/logs")) return answer("on");
      traceAttempts += 1;

      if (traceAttempts === 1) {
        firstAttemptDone();

        return new Response(null, { status: 503 });
      }
      const raw = init!.body as Uint8Array;
      const body = headers.get("content-encoding") === "gzip" ? await gunzip(raw) : raw;
      sentSpans.push(new TextDecoder().decode(body));

      return answer("off");
    };
    const capture = createCapturePolicy();
    const traces = createTraceExporter(traceTarget, { fetchImpl, capture });
    const logs = createLogExporter(logTarget, { fetchImpl, capture });

    const retried = exportSpans(traces, [chatSpan()]);
    await firstAttempt;
    await new Promise((resolve) => logs.export([LOG_RECORD], resolve));
    await retried;
    await exportSpans(traces, [chatSpan()]);

    expect(sentSpans).toHaveLength(2);
    expect(sentSpans[1]).not.toContain("secret-prompt");
  });

  test("a metric export's answer does not overwrite the answer for spans", async () => {
    const { requests, fetchImpl } = ingest([
      { capture: "off" },
      { capture: "off" },
      { capture: "on" },
    ]);
    const capture = createCapturePolicy();
    const traces = createTraceExporter(target, { fetchImpl, capture });
    const metrics = createMetricExporter(target, { fetchImpl, capture });

    await exportSpans(traces, [chatSpan()]);
    await exportMetrics(metrics, makeGaugeMetrics([GAUGE_POINT]));
    await exportSpans(traces, [chatSpan()]);

    expect(requests).toHaveLength(4);
    expect(requests[3]!.text).not.toContain("secret-prompt");
  });
});
