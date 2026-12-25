import {
  type ExportResult,
  ExportResultCode,
  loggingErrorHandler,
  setGlobalErrorHandler,
} from "@opentelemetry/core";
import { diag, trace } from "@opentelemetry/api";
import type { LogRecordExporter } from "@opentelemetry/sdk-logs";
import { InMemorySpanExporter, type SpanExporter } from "@opentelemetry/sdk-trace-base";
import { afterEach, expect, test, vi } from "vitest";

import {
  captureMasked,
  flush,
  init,
  log,
  MAX_RECORD_BYTES,
  shutdown,
  startSpan,
  StreamCapture,
  type TelemetryOptions,
} from "../src/index.ts";
import { captureProbeAnswer, setup } from "./helpers.ts";

afterEach(async () => {
  await shutdown();
  vi.restoreAllMocks();
});

test("primitives are safe no-ops before init", async () => {
  // A fresh module: after an earlier test's shutdown, flush() reports shut_down.
  vi.resetModules();
  const { flush, log, observe, shutdown, startSpan } = await import("../src/index.ts");
  const handle = startSpan("orphan");
  expect(handle.isRecording).toBe(false);
  expect(handle.traceparent).toBeNull();
  handle.update({ output: "x" }).end();
  log("nobody listening");
  const fn = observe((a: number) => a * 2);
  expect(fn(21)).toBe(42);
  await expect(flush()).resolves.toEqual({ ok: false, reason: "not_initialized" });
  await expect(shutdown()).resolves.toBeUndefined();
});

test("enabled:false yields a no-op client even with a key", () => {
  const spans = new InMemorySpanExporter();

  const client = init(
    { apiKey: "td_live_test", enabled: false, exportMode: "immediate", logLevel: "silent" },
    { spanExporter: spans },
  );

  expect(client.enabled).toBe(false);
  startSpan("nope").end();
  expect(spans.getFinishedSpans()).toHaveLength(0);
});

test.each([-1, 1.5, Number.NaN, Number.NEGATIVE_INFINITY])(
  "invalid maxAttributeLength %s fails open through onError",
  (maxAttributeLength) => {
    const errors: Error[] = [];
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});

    const client = init({
      apiKey: "td_live_test",
      maxAttributeLength: maxAttributeLength as number,
      onError: (error) => errors.push(error),
      logLevel: "silent",
    });

    expect(client.enabled).toBe(false);
    expect(errors[0]).toBeInstanceOf(RangeError);
    expect(logged).not.toHaveBeenCalled();
  },
);

test.each([
  ["maxStreamBytes", 1.5],
  ["maxStreamBytes", Number.NaN],
  ["maxStreamBytes", -1],
  ["maxQueueBytes", -1],
])("invalid batch.%s %s fails open through onError", (key, value) => {
  const errors: Error[] = [];

  const client = init({
    apiKey: "td_live_test",
    batch: { [key]: value },
    onError: (error) => errors.push(error),
    logLevel: "silent",
  });

  expect(client.enabled).toBe(false);
  expect(errors).toHaveLength(1);
  expect(errors[0]).toBeInstanceOf(RangeError);
  expect(errors[0]?.message).toContain(key);
});

test("batch.maxStreamBytes Infinity is no bound on the streams in flight", () => {
  setup({ batch: { maxStreamBytes: Number.POSITIVE_INFINITY } });
  // Past the default bound of 64 MiB, so with it a new stream would get no room.
  const others = new StreamCapture(70 * 1024 * 1024);

  try {
    expect(new StreamCapture().limit).toBe(MAX_RECORD_BYTES);
  } finally {
    others.release();
  }
});

test("batch.maxQueueBytes Infinity is no bound on the queued spans", async () => {
  const errors: Error[] = [];
  const { spans } = setup({
    exportMode: "batched",
    batch: { scheduledDelayMillis: 1_000_000, maxQueueBytes: Number.POSITIVE_INFINITY },
    onError: (error) => errors.push(error),
  });
  // One string held by five spans: 70 MiB in the queue, past the default bound of 64 MiB.
  const payload = "q".repeat(14 * 1024 * 1024);

  for (let i = 0; i < 5; i += 1) startSpan("queued", { attributes: { payload } }).end();
  await flush();

  expect(spans.getFinishedSpans()).toHaveLength(5);
  expect(errors).toEqual([]);
});

test("null maxAttributeLength sends values whole for untyped callers", async () => {
  const untypedOptions: TelemetryOptions = JSON.parse('{"maxAttributeLength":null}');
  const { client, spans } = setup(untypedOptions);

  expect(client.enabled).toBe(true);
  startSpan("default-limit", { output: "x".repeat(70_000) }).end();
  await flush();
  expect(spans.getFinishedSpans()[0]?.attributes["gen_ai.output.messages"]).toBe(
    "x".repeat(70_000),
  );
});

test("maxAttributeLength Infinity preserves unlimited capture", async () => {
  const { client, spans } = setup({ maxAttributeLength: Number.POSITIVE_INFINITY });

  expect(client.enabled).toBe(true);
  startSpan("unlimited", { output: "x".repeat(70_000) }).end();
  await flush();
  expect(spans.getFinishedSpans()[0]?.attributes["gen_ai.output.messages"]).toBe(
    "x".repeat(70_000),
  );
});

test("maxAttributeLength 0 drops content and leaves raw attributes whole", async () => {
  const warned = vi.spyOn(diag, "warn");
  const { client, spans } = setup({ maxAttributeLength: 0 });

  expect(client.enabled).toBe(true);
  startSpan("zero-limit", { model: "m".repeat(70_000), output: "secret" }).end();
  await flush();
  const attributes = spans.getFinishedSpans()[0]?.attributes ?? {};
  expect(attributes["gen_ai.output.messages"] ?? "").toBe("");
  expect(attributes["gen_ai.request.model"]).toBe("m".repeat(70_000));
  expect(warned).not.toHaveBeenCalled();
});

test("invalid reinitialization shuts down the previous client", async () => {
  const previous = setup();

  const replacement = init({
    apiKey: "td_live_test",
    logLevel: "silent",
    maxAttributeLength: Number.NaN,
  });

  expect(replacement.enabled).toBe(false);
  expect(previous.client.enabled).toBe(false);
  startSpan("after-invalid-reinit").end();
  await flush();
  expect(previous.spans.getFinishedSpans()).toHaveLength(0);
});

test("synchronous shutdown failure cannot escape reinitialization", () => {
  const previous = setup();
  const shutdownError = new Error("shutdown failed synchronously");
  const errors: Error[] = [];
  vi.spyOn(previous.client, "shutdown").mockImplementation(() => {
    throw shutdownError;
  });

  const replacement = init({
    apiKey: "td_live_test",
    logLevel: "silent",
    maxAttributeLength: Number.NaN,
    onError: (error) => errors.push(error),
  });

  expect(replacement.enabled).toBe(false);
  expect(errors).toHaveLength(2);
  expect(errors[0]).toBeInstanceOf(RangeError);
  expect(errors[1]).toBe(shutdownError);
});

test("a throwing logLevel getter fails open", () => {
  const error = new Error("logLevel getter failed");
  const errors: Error[] = [];

  const options = {
    apiKey: "td_live_test",
    onError: (cause: Error) => errors.push(cause),
    get logLevel(): never {
      throw error;
    },
  };

  expect(init(options)).toMatchObject({ enabled: false });
  expect(errors).toEqual([error]);
});

test("failed reinitialization preserves a client created by the previous shutdown handoff", async () => {
  const replacementSpans = new InMemorySpanExporter();
  let replacement: ReturnType<typeof init> | undefined;
  setup({
    waitUntil: () => {
      replacement = init(
        { exportMode: "immediate", logLevel: "silent" },
        { spanExporter: replacementSpans },
      );
    },
  });

  const failed = init({
    apiKey: "td_live_test",
    logLevel: "silent",
    maxAttributeLength: Number.NaN,
  });

  expect(failed.enabled).toBe(false);
  expect(replacement?.enabled).toBe(true);
  startSpan("replacement-survived").end();
  await flush();
  expect(replacementSpans.getFinishedSpans()).toHaveLength(1);
});

test("a missing api key disables the client and warns once per process", async () => {
  vi.stubEnv("TELEMETRY_DEV_API_KEY", undefined);
  const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
  // A fresh module, so that no earlier test has spent the warning of the process.
  vi.resetModules();
  const sdk = await import("../src/index.ts");

  try {
    // Turned off on purpose, sent elsewhere, or silenced: no warning, and none spent.
    sdk.init({ enabled: false });
    sdk.init({ exportMode: "immediate" }, { spanExporter: new InMemorySpanExporter() });
    sdk.init({ logLevel: "silent" });
    expect(warned).not.toHaveBeenCalled();

    const client = sdk.init();
    expect(client.enabled).toBe(false);
    expect(sdk.startSpan("nope").isRecording).toBe(false);
    await expect(sdk.flush()).resolves.toEqual({ ok: false, reason: "no_api_key" });

    // A handler that calls init() on each request, and a processor of the same process.
    sdk.init();
    new sdk.TelemetrySpanProcessor();
    expect(warned.mock.calls).toEqual([
      [
        "[telemetry.dev]",
        "telemetry is off: no API key. Set TELEMETRY_DEV_API_KEY or pass apiKey. Pass enabled: false to turn telemetry off without this message.",
      ],
    ]);

    sdk.init({ enabled: false });
    await expect(sdk.flush()).resolves.toEqual({ ok: false, reason: "disabled" });
  } finally {
    await sdk.shutdown();
    vi.unstubAllEnvs();
  }
});

test("an exporter override enables the client without an api key", async () => {
  const previous = process.env.TELEMETRY_DEV_API_KEY;
  delete process.env.TELEMETRY_DEV_API_KEY;

  try {
    const spans = new InMemorySpanExporter();
    const client = init({ exportMode: "immediate", logLevel: "silent" }, { spanExporter: spans });
    expect(client.enabled).toBe(true);
    startSpan("works").end();
    await flush();
    expect(spans.getFinishedSpans()).toHaveLength(1);
  } finally {
    if (previous !== undefined) process.env.TELEMETRY_DEV_API_KEY = previous;
  }
});

const failingOnce = (error?: Error) => {
  const state = { fail: true };
  const exporter: SpanExporter & LogRecordExporter = {
    export(_items: unknown[], callback: (result: ExportResult) => void) {
      callback(
        state.fail ? { code: ExportResultCode.FAILED, error } : { code: ExportResultCode.SUCCESS },
      );
    },
    forceFlush: () => Promise.resolve(),
    shutdown: () => Promise.resolve(),
  };

  return { state, exporter };
};

// Immediate mode exports when the span or the record ends, before the flush starts. A result with
// no error gets one, which the batch processor's rejection then carries too.
test.each([
  ["batched", "trace", undefined],
  ["immediate", "trace", new Error("override exporter down")],
  ["immediate", "log", new Error("override exporter down")],
  ["batched", "log", undefined],
] as const)(
  "a failed export of an exporter override fails only the next flush (%s %s)",
  async (exportMode, signal, down) => {
    vi.stubEnv("TELEMETRY_DEV_API_KEY", undefined);
    const { state, exporter } = failingOnce(down);
    const errors: Error[] = [];
    const send = (name: string) => (signal === "trace" ? startSpan(name).end() : log(name));

    try {
      init(
        { exportMode, logLevel: "silent", onError: (error) => errors.push(error) },
        signal === "trace"
          ? { spanExporter: exporter }
          : { spanExporter: new InMemorySpanExporter(), logRecordExporter: exporter },
      );
      send("refused");
      await new Promise((resolve) => setTimeout(resolve));
      const error = down ?? new Error(`telemetry.dev ${signal} exporter override failed to export`);
      await expect(flush()).resolves.toEqual({ ok: false, reason: "export_failed", error });
      expect(errors).toEqual([error]);

      // No ingest can tell this SDK that exports pass again: the next flush stands on its own.
      state.fail = false;
      send("delivered");
      await expect(flush()).resolves.toEqual({ ok: true });
    } finally {
      vi.unstubAllEnvs();
    }
  },
);

test("a flush reports a failure of an override next to a refusal the ingest exporter reported", async () => {
  const down = new Error("override exporter down");
  const { exporter } = failingOnce(down);
  const errors: Error[] = [];
  init(
    {
      apiKey: "td_live_test",
      baseUrl: "https://ingest.test",
      exportMode: "batched",
      logLevel: "silent",
      onError: (error) => errors.push(error),
      fetch: async () => new Response(null, { status: 400 }),
    },
    { spanExporter: exporter },
  );

  startSpan("span").end();
  log("refused");
  const result = await flush();
  // Each failure once: the refusal from the log exporter, and the override's failure.
  expect(errors).toHaveLength(2);
  expect(errors).toContain(down);
  const refusal = errors.find((error) => error !== down);
  expect(refusal).toMatchObject({ status: 400 });
  // The ingest's refusal stands until an export passes, so it is the result.
  expect(result).toEqual({ ok: false, reason: "export_failed", error: refusal });
});

test("double init replaces the previous client", async () => {
  const first = setup();
  const second = setup();
  startSpan("after-replace").end();
  await flush();
  expect(first.spans.getFinishedSpans()).toHaveLength(0);
  expect(second.spans.getFinishedSpans()).toHaveLength(1);
});

test("flush and shutdown are idempotent", async () => {
  const { client } = setup();
  startSpan("s").end();
  await client.flush();
  await client.flush();
  await client.shutdown();
  await client.shutdown();
  expect(client.enabled).toBe(false);
  await expect(client.flush()).resolves.toEqual({ ok: false, reason: "shut_down" });
  // post-shutdown primitives no-op
  const handle = startSpan("late");
  expect(handle.isRecording).toBe(false);
});

test("concurrent flush calls both resolve and export the span exactly once", async () => {
  const { spans } = setup({ exportMode: "batched" });
  startSpan("buffered-once").end();
  await Promise.all([flush(), flush()]);
  expect(spans.getFinishedSpans()).toHaveLength(1);
});

test("waitUntil receives the flush promise instead of awaiting", async () => {
  let resultCallback: Parameters<SpanExporter["export"]>[1] | undefined;
  let resolveExportStarted!: () => void;

  const exportStarted = new Promise<void>((resolve) => {
    resolveExportStarted = resolve;
  });

  const exporter: SpanExporter = {
    export: (_spans, callback) => {
      resultCallback = callback;
      resolveExportStarted();
    },
    shutdown: () => Promise.resolve(),
  };

  let handoff: Promise<unknown> | undefined;
  setup(
    {
      exportMode: "batched",
      waitUntil: (promise) => {
        handoff = promise;
      },
    },
    { spanExporter: exporter },
  );
  startSpan("buffered").end();
  const flushPromise = flush();
  await exportStarted;

  const exportPromise = handoff;
  const callback = resultCallback;

  try {
    expect(exportPromise).toBeDefined();
    expect(callback).toBeDefined();

    if (!exportPromise || !callback) {
      throw new Error("waitUntil did not receive an in-flight export");
    }

    let flushSettled = false;
    void flushPromise.then(() => {
      flushSettled = true;
    });
    let exportSettled = false;
    void exportPromise.then(() => {
      exportSettled = true;
    });
    await Promise.resolve();
    expect(flushSettled).toBe(true);
    expect(exportSettled).toBe(false);
    // The export of this flush is not counted yet.
    await expect(flushPromise).resolves.toEqual({ ok: true, pending: true });
  } finally {
    callback?.({ code: ExportResultCode.SUCCESS });
    await Promise.all([flushPromise, exportPromise ?? Promise.resolve()]);
  }
});

test("a flush reports a refused signal even when another signal reaches the ingest after it", async () => {
  init({
    apiKey: "td_live_test",
    baseUrl: "https://ingest.test",
    logLevel: "silent",
    onError: () => {},
    fetch: async (input) => {
      const path = new URL(new Request(input).url).pathname;

      if (path === "/v1/logs") return new Response(null, { status: 400 });
      // The span export reaches the ingest after the log export was refused.
      await new Promise((resolve) => setTimeout(resolve, 20));

      return new Response(null, { status: 200 });
    },
  });

  startSpan("delivered", { type: "tool" }).end();
  log("refused");
  await expect(flush()).resolves.toMatchObject({
    ok: false,
    reason: "export_failed",
    error: { status: 400 },
  });
});

test.each([
  // The log processor resolves its flush; only since() keeps the refusal for the first flush.
  ["/v1/logs", "/v1/traces"],
  // The tracer provider rejects its flush with the refusal its exporter already reported.
  ["/v1/traces", "/v1/logs"],
])(
  "a flush that starts during another does not hide the first one's refusal of %s",
  async (refusedPath, heldPath) => {
    let refused!: () => void;
    const wasRefused = new Promise<void>((resolve) => (refused = resolve));
    let release!: () => void;
    const released = new Promise<void>((resolve) => (release = resolve));

    init({
      apiKey: "td_live_test",
      baseUrl: "https://ingest.test",
      logLevel: "silent",
      onError: () => refused(),
      fetch: async (input) => {
        const path = new URL(new Request(input).url).pathname;

        if (path === refusedPath) return new Response(null, { status: 400 });
        // The other export reaches the ingest after the second flush started.
        if (path === heldPath) await released;

        return new Response(null, { status: 200 });
      },
    });

    startSpan("span", { type: "tool" }).end();
    log("log");
    const first = flush();
    await wasRefused;
    const second = flush();
    release();

    await expect(first).resolves.toMatchObject({ ok: false, error: { status: 400 } });
    await expect(second).resolves.toEqual({ ok: true });
  },
);

test("a waitUntil that throws is reported, and flush reports the export itself", async () => {
  const thrown = new TypeError("Illegal invocation");
  const errors: Error[] = [];
  init({
    apiKey: "td_live_test",
    baseUrl: "https://ingest.test",
    logLevel: "silent",
    onError: (error) => errors.push(error),
    waitUntil: () => {
      throw thrown;
    },
    fetch: async () => new Response(null, { status: 401 }),
  });

  startSpan("refused", { type: "tool" }).end();
  await expect(flush()).resolves.toMatchObject({
    ok: false,
    reason: "export_failed",
    error: { status: 401 },
  });
  expect(errors[0]).toBe(thrown);
  expect(errors.map((error) => (error as { status?: number }).status)).toContain(401);
});

test("registerGlobal exports only this SDK's scope by default and cleans up on shutdown", async () => {
  const { spans, client } = setup({ registerGlobal: true });
  // Foreign instrumentation routed to our (now global) provider is filtered out.
  trace.getTracer("some-http-lib").startSpan("infra-noise").end();
  startSpan("ours").end();
  await flush();
  const exported = spans.getFinishedSpans();
  expect(exported).toHaveLength(1);
  expect(exported[0]!.name).toBe("ours");
  await client.shutdown();
  // After shutdown the global tracer provider registration is released.
  const orphan = trace.getTracer("some-http-lib").startSpan("post-shutdown");
  expect(orphan.isRecording()).toBe(false);
  orphan.end();
});

test("spanFilter overrides the default global filter", async () => {
  const { spans } = setup({ registerGlobal: true, spanFilter: () => true });
  trace.getTracer("some-http-lib").startSpan("kept").end();
  await flush();
  expect(spans.getFinishedSpans()).toHaveLength(1);
});

test("resource carries service name and environment", async () => {
  const { spans } = setup();
  startSpan("s").end();
  await flush();
  const span = spans.getFinishedSpans()[0]!;
  expect(span.resource.attributes["service.name"]).toBe("svc");
  expect(span.resource.attributes["deployment.environment.name"]).toBe("test");
  expect(span.instrumentationScope.name).toBe("@telemetry-dev/sdk");
});

test("OTLP requests identify the calling SDK package", async () => {
  const requests: Request[] = [];
  init({
    apiKey: "td_live_test",
    baseUrl: "https://ingest.test",
    exportMode: "immediate",
    sdkName: "@telemetry-dev/cursor",
    fetch: async (input, init) => {
      requests.push(new Request(input, init));

      return new Response(null, { status: 200 });
    },
  });

  startSpan("identified").end();
  await flush();

  expect(requests[0]?.headers.get("x-telemetry-dev-sdk")).toBe("@telemetry-dev/cursor");
});

test("a flush in immediate mode waits for the log exports in flight", async () => {
  let delivered = false;
  init({
    apiKey: "td_live_test",
    baseUrl: "https://ingest.test",
    exportMode: "immediate",
    logLevel: "silent",
    fetch: async (_input, request) => {
      const probe = captureProbeAnswer(request);

      if (probe) return probe;
      await new Promise((resolve) => setTimeout(resolve, 50));
      delivered = true;

      return new Response(null, { status: 200 });
    },
  });

  log("last line");
  await flush();

  expect(delivered).toBe(true);
});

test("an ingest outage reaches onError once until an export gets through again", async () => {
  vi.useFakeTimers();

  try {
    let ingestUp = false;
    const requests: string[] = [];
    const errors: Error[] = [];

    init({
      apiKey: "td_live_test",
      baseUrl: "https://ingest.test",
      logLevel: "silent",
      onError: (error) => errors.push(error),
      fetch: async (input) => {
        requests.push(new URL(new Request(input).url).pathname);

        if (!ingestUp) throw new TypeError("fetch failed");

        return new Response(null, { status: 200 });
      },
    });

    // The transport tries a failed request three times, with 600 ms of delays in total; the
    // first flush also waits for the capture probe, which fails the same way.
    const flushThroughRetries = async () => {
      const flushed = flush();
      await vi.advanceTimersByTimeAsync(2_000);

      return flushed;
    };

    startSpan("first outage", { type: "tool" }).end();
    log("first outage");
    await flushThroughRetries();
    log("still in the first outage");
    const failed = await flushThroughRetries();
    expect(failed).toMatchObject({
      ok: false,
      reason: "export_failed",
      error: { message: "fetch failed" },
    });

    expect(new Set(requests)).toEqual(new Set(["/v1/traces", "/v1/logs", "/v1/metrics"]));
    expect(errors.map((error) => error.message)).toEqual(["fetch failed"]);

    ingestUp = true;
    startSpan("ingest is back", { type: "tool" }).end();
    await expect(flushThroughRetries()).resolves.toEqual({ ok: true });
    ingestUp = false;
    startSpan("second outage", { type: "tool" }).end();
    await flushThroughRetries();

    expect(errors.map((error) => error.message)).toEqual(["fetch failed", "fetch failed"]);
  } finally {
    vi.useRealTimers();
  }
});

test("batched spans and logs past maxQueueBytes are dropped and reported once until the queue drains", async () => {
  const errors: Error[] = [];

  const { spans, logs } = setup({
    exportMode: "batched",
    // Nothing exports before flush(), so every record waits in the queue.
    batch: { scheduledDelayMillis: 1_000_000, maxQueueBytes: 2_500 },
    onError: (error) => errors.push(error),
  });

  const emit = (count: number) => {
    for (let i = 0; i < count; i += 1) {
      startSpan("tool", { type: "tool", input: "i".repeat(1_000) }).end();
      log("l".repeat(1_000));
    }
  };

  // Two records of about 1,000 characters fit in 2,500; the third and later are dropped.
  emit(4);
  expect(errors.map((error) => error.message)).toEqual([
    expect.stringContaining("span export queue is full"),
    expect.stringContaining("log export queue is full"),
  ]);
  await flush();
  expect(spans.getFinishedSpans()).toHaveLength(2);
  expect(logs.getFinishedLogRecords()).toHaveLength(2);

  // The flush freed the queue, so new records are admitted and a new drop is reported again.
  emit(3);
  await flush();
  expect(spans.getFinishedSpans()).toHaveLength(4);
  expect(logs.getFinishedLogRecords()).toHaveLength(4);
  expect(errors).toHaveLength(4);

  // A record larger than maxQueueBytes still enters an empty queue.
  startSpan("tool", { type: "tool", input: "i".repeat(5_000) }).end();
  log("l".repeat(5_000));
  await flush();
  expect(spans.getFinishedSpans()).toHaveLength(5);
  expect(logs.getFinishedLogRecords()).toHaveLength(5);
  expect(errors).toHaveLength(4);
});

test.each([
  [
    "span",
    "/v1/traces",
    (value: string) => startSpan("large", { type: "tool", input: value }).end(),
  ],
  ["log", "/v1/logs", (value: string) => log(value)],
])(
  "a batch of %s records split into two requests may take one timeout for each request",
  async (_kind, path, record) => {
    const REQUEST_MS = 600;
    const errors: unknown[] = [];
    const requests: string[] = [];
    // The log batch processor reports its timeout here rather than to onError.
    setGlobalErrorHandler((error) => errors.push(error));

    try {
      init({
        apiKey: "td_live_test",
        baseUrl: "https://ingest.test",
        exportMode: "batched",
        // Two requests take longer than one timeout, so a batch timeout of one request fails this.
        batch: { scheduledDelayMillis: 1_000_000, exportTimeoutMillis: 1_000 },
        logLevel: "silent",
        onError: (error) => errors.push(error),
        fetch: async (input, request) => {
          const probe = captureProbeAnswer(request);

          if (probe) return probe;
          const pathname = new URL(input instanceof Request ? input.url : input).pathname;
          requests.push(pathname);
          // Only the requests under test are slow: a metric export in flight while a 9 MB record
          // serializes would time out on the blocked event loop.
          if (pathname === path) await new Promise((resolve) => setTimeout(resolve, REQUEST_MS));

          return new Response(null, { status: 200 });
        },
      });

      // Two values of 9 MB: together they exceed the 16 MiB request limit, each one fits.
      record("p".repeat(9_000_000));
      record("q".repeat(9_000_000));
      await flush();

      expect(errors).toEqual([]);
      expect(requests.filter((pathname) => pathname === path)).toHaveLength(2);
    } finally {
      setGlobalErrorHandler(loggingErrorHandler());
    }
  },
  // Values near the 16 MiB limit take seconds to serialize.
  30_000,
);

test("captureMasked reports whether the active client has a mask", () => {
  expect(captureMasked()).toBe(false);

  init({ apiKey: "td_live_test", logLevel: "silent" });
  expect(captureMasked()).toBe(false);

  init({ apiKey: "td_live_test", logLevel: "silent", mask: (value) => value });
  expect(captureMasked()).toBe(true);

  init({ apiKey: "td_live_test", enabled: false, mask: (value) => value, logLevel: "silent" });
  expect(captureMasked()).toBe(false);
});
