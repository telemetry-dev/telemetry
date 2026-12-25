import { type Attributes, ROOT_CONTEXT, SpanKind, SpanStatusCode } from "@opentelemetry/api";
import {
  AlwaysOffSampler,
  AlwaysOnSampler,
  ParentBasedSampler,
  type ReadableSpan,
  type Sampler,
  SamplingDecision,
  TraceIdRatioBasedSampler,
} from "@opentelemetry/sdk-trace-base";
import { chat, type ChatMiddlewareContext, embed, type EmbeddingAdapter } from "@tanstack/ai";
import { sessionSpanContext } from "@telemetry-dev/otel";
import { expect, test, vi } from "vitest";

import { telemetryDev } from "../src/index.ts";

type TestValue =
  | string
  | number
  | bigint
  | boolean
  | null
  | TestValue[]
  | { [key: string]: TestValue };

interface MetricRecord {
  metric: "duration" | "tokens";
  tokenType?: "input" | "output";
  value: number;
  attributes: Attributes;
}

function makeCapture() {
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

// Mutable stand-in for the engine's per-chat middleware context. The middleware only reads
// identity fields, `phase`, `options.metadata`, `modelOptions`, and `accumulatedContent`.
function makeCtx(over?: Record<string, TestValue>): ChatMiddlewareContext {
  const ctx: Partial<ChatMiddlewareContext> = {
    requestId: "req_1",
    streamId: "stream_1",
    runId: "run_1",
    threadId: "thread_1",
    phase: "beforeModel",
    iteration: 0,
    chunkIndex: 0,
    provider: "openai",
    model: "gpt-4o",
    signal: undefined,
    abort: () => {},
    context: undefined,
    source: "server",
    streaming: true,
    systemPrompts: [],
    options: undefined,
    modelOptions: undefined,
    messages: [],
    messageCount: 0,
    hasTools: false,
    currentMessageId: null,
    accumulatedContent: "",
    createId: (prefix: string) => `${prefix}_1`,
    defer: () => {},
    activity: "chat",
    emitCustomEvent: () => {},
    ...over,
  };

  return ctx as ChatMiddlewareContext;
}

const chatConfig = (over?: Record<string, TestValue>) =>
  ({
    messages: [{ role: "user", content: "hi" }],
    systemPrompts: [],
    tools: [],
    ...over,
  }) as never;

const spanId = (s: ReadableSpan) => s.spanContext().spanId;
const traceId = (s: ReadableSpan) => s.spanContext().traceId;

const byOperation = (spans: ReadableSpan[], operation: string) =>
  spans.filter((s) => s.attributes["gen_ai.operation.name"] === operation);

const event = (s: ReadableSpan, name: string) => s.events.find((ev) => ev.name === name);

const middleware = (overrides: ReturnType<typeof makeCapture>["overrides"]) =>
  telemetryDev({ apiKey: "td_live_test", environment: "test", serviceName: "svc" }, overrides);

test.each([true, false])(
  "single-iteration chat emits spans and usage with activity present=%s",
  async (hasActivity) => {
    const { spanBatches, metrics, overrides } = makeCapture();
    const mw = middleware(overrides);
    const ctx = makeCtx({ options: { metadata: { userId: "u1", feature: "support" } } });

    if (!hasActivity) Reflect.deleteProperty(ctx, "activity");

    await mw.onStart?.(ctx);
    await mw.onConfig?.(
      ctx,
      chatConfig({
        systemPrompts: ["be helpful"],
        modelOptions: { temperature: 0.7, top_p: 0.9, max_output_tokens: 256 },
      }),
    );
    (ctx as { accumulatedContent: string }).accumulatedContent = "hello there";
    await mw.onChunk?.(ctx, {
      type: "RUN_FINISHED",
      finishReason: "stop",
      model: "gpt-4o-2024-11-20",
    } as never);
    await mw.onUsage?.(ctx, {
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      promptTokensDetails: { cachedTokens: 3, cacheWriteTokens: 2 },
      completionTokensDetails: { reasoningTokens: 4 },
      cost: 0.012,
    } as never);
    await mw.onFinish?.(ctx, {
      finishReason: "stop",
      duration: 120,
      content: "hello there",
    } as never);

    expect(spanBatches).toHaveLength(1);
    const spans = spanBatches[0]!;
    expect(spans).toHaveLength(2);

    const root = spans.find((s) => s.kind === SpanKind.INTERNAL)!;
    const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;

    // Resource + scope ride along on every span (proves they serialize as gen_ai OTLP).
    expect(root.resource.attributes["service.name"]).toBe("svc");
    expect(root.resource.attributes["deployment.environment.name"]).toBe("test");
    expect(root.instrumentationScope.name).toBe("@telemetry-dev/tanstack-ai");

    expect(root.name).toBe("chat");
    expect(root.attributes["gen_ai.operation.name"]).toBe("chat");
    expect(root.attributes["gen_ai.provider.name"]).toBe("openai");
    expect(root.attributes["gen_ai.request.model"]).toBe("gpt-4o");
    expect(root.attributes["gen_ai.response.model"]).toBe("gpt-4o-2024-11-20");
    expect(root.attributes["user.id"]).toBe("u1");
    expect(root.attributes["td.metadata.feature"]).toBe("support");
    expect(root.attributes["gen_ai.request.temperature"]).toBe(0.7);
    expect(root.attributes["gen_ai.output.messages"]).toBe("hello there");
    expect(root.attributes["gen_ai.response.finish_reasons"]).toEqual(["stop"]);
    expect(root.status.code).toBe(SpanStatusCode.UNSET);
    expect(root.parentSpanContext?.spanId).toBe(
      sessionSpanContext("td_live_test", "thread_1").spanId,
    );
    // Rolled-up usage lives on the summary event only — root usage attrs would double-count in
    // the ingest's per-trace sum.
    expect(root.attributes["gen_ai.usage.input_tokens"]).toBeUndefined();
    expect(root.attributes["gen_ai.usage.output_tokens"]).toBeUndefined();

    expect(iteration.name).toBe("chat");
    expect(iteration.parentSpanContext?.spanId).toBe(spanId(root));
    expect(traceId(iteration)).toBe(traceId(root));
    expect(iteration.attributes["gen_ai.operation.name"]).toBe("chat");
    expect(iteration.attributes["gen_ai.request.temperature"]).toBe(0.7);
    expect(iteration.attributes["gen_ai.request.top_p"]).toBe(0.9);
    expect(iteration.attributes["gen_ai.request.max_tokens"]).toBe(256);
    expect(JSON.parse(String(iteration.attributes["gen_ai.input.messages"]))).toEqual([
      { role: "system", content: "be helpful" },
      { role: "user", content: "hi" },
    ]);
    expect(iteration.attributes["gen_ai.usage.input_tokens"]).toBe(10);
    expect(iteration.attributes["gen_ai.usage.output_tokens"]).toBe(5);
    expect(iteration.attributes["gen_ai.usage.cache_read.input_tokens"]).toBe(3);
    expect(iteration.attributes["gen_ai.usage.cache_creation.input_tokens"]).toBe(2);
    expect(iteration.attributes["gen_ai.usage.reasoning.output_tokens"]).toBe(4);
    expect(iteration.attributes["gen_ai.usage.cost"]).toBe(0.012);
    expect(iteration.attributes["gen_ai.response.finish_reasons"]).toEqual(["stop"]);
    expect(iteration.attributes["gen_ai.response.model"]).toBe("gpt-4o-2024-11-20");
    expect(iteration.attributes["gen_ai.output.messages"]).toBe("hello there");

    // No explicit sessionId: conversation.id falls back to the chat's threadId.
    for (const s of spans) {
      expect(s.attributes["gen_ai.conversation.id"]).toBe("thread_1");
    }

    const durations = metrics.filter((m) => m.metric === "duration");
    const tokens = metrics.filter((m) => m.metric === "tokens");
    expect(durations).toHaveLength(1);
    expect(tokens).toHaveLength(2);
    expect(durations[0]!.attributes["gen_ai.operation.name"]).toBe("chat");
    expect(durations[0]!.attributes["gen_ai.provider.name"]).toBe("openai");
    expect(durations[0]!.attributes["gen_ai.request.model"]).toBe("gpt-4o");
    expect(durations[0]!.attributes["gen_ai.response.model"]).toBe("gpt-4o-2024-11-20");
    expect(tokens.find((m) => m.tokenType === "input")?.value).toBe(10);
    expect(tokens.find((m) => m.tokenType === "output")?.value).toBe(5);

    const summary = event(root, "generation.summary");
    expect(summary?.attributes?.["log.severity_number"]).toBe(9);
    expect(String(summary?.attributes?.["log.message"])).toContain("10 in / 5 out");
    expect(summary?.attributes?.["gen_ai.usage.input_tokens"]).toBe(10);
    expect(summary?.attributes?.["gen_ai.usage.output_tokens"]).toBe(5);
  },
);

test.each([
  { provider: "anthropic", input: 10 + 3 + 2 },
  { provider: "bedrock-converse", input: 10 + 3 + 2 },
  { provider: "openrouter", input: 10 },
])(
  "$provider input tokens include cache reads and writes exactly once",
  async ({ provider, input }) => {
    const { spanBatches, metrics, overrides } = makeCapture();
    const mw = middleware(overrides);
    const ctx = makeCtx({ provider });

    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());
    await mw.onUsage?.(ctx, {
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      promptTokensDetails: { cachedTokens: 3, cacheWriteTokens: 2 },
    } as never);
    await mw.onFinish?.(ctx, { finishReason: "stop", duration: 120, content: "hi" } as never);

    const spans = spanBatches[0]!;
    const root = spans.find((s) => s.kind === SpanKind.INTERNAL)!;
    const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
    expect(iteration.attributes["gen_ai.usage.input_tokens"]).toBe(input);
    expect(metrics.find((m) => m.metric === "tokens" && m.tokenType === "input")?.value).toBe(
      input,
    );
    expect(event(root, "generation.summary")?.attributes?.["gen_ai.usage.input_tokens"]).toBe(
      input,
    );
  },
);

const MODALITY_ATTRS = [
  "gen_ai.usage.text.input_tokens",
  "gen_ai.usage.text.output_tokens",
  "gen_ai.usage.image.input_tokens",
  "gen_ai.usage.image.output_tokens",
  "gen_ai.usage.audio.input_tokens",
  "gen_ai.usage.audio.output_tokens",
] as const;

test.each([
  {
    name: "provider modality details",
    details: {
      promptTokensDetails: { textTokens: 11, imageTokens: 12, audioTokens: 13 },
      completionTokensDetails: { textTokens: 21, imageTokens: 22, audioTokens: 23 },
    },
    expected: {
      "gen_ai.usage.text.input_tokens": 11,
      "gen_ai.usage.text.output_tokens": 21,
      "gen_ai.usage.image.input_tokens": 12,
      "gen_ai.usage.image.output_tokens": 22,
      "gen_ai.usage.audio.input_tokens": 13,
      "gen_ai.usage.audio.output_tokens": 23,
    },
  },
  { name: "no modality details", details: {}, expected: {} },
])("chat iteration records $name as usage modality attributes", async ({ details, expected }) => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onUsage?.(ctx, {
    promptTokens: 40,
    completionTokens: 70,
    totalTokens: 110,
    ...details,
  } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 120, content: "hi" } as never);

  const spans = spanBatches[0]!;
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL)!;
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;

  const recorded: Attributes = {};

  for (const key of MODALITY_ATTRS) {
    if (key in iteration.attributes) recorded[key] = iteration.attributes[key];
  }

  expect(recorded).toEqual(expected);

  // Per-span usage only: a root rollup would double-count in the ingest's per-trace sum.
  for (const key of MODALITY_ATTRS) {
    expect(root.attributes[key]).toBeUndefined();
    expect(event(root, "generation.summary")?.attributes?.[key]).toBeUndefined();
  }
});

test.each([
  { kind: "bigint", userId: 2n, sessionId: 9n, user: "2", conversation: "9" },
  { kind: "string", userId: "u2", sessionId: "sess_9", user: "u2", conversation: "sess_9" },
])(
  "$kind metadata IDs override threadId and populate user and conversation attributes",
  async ({ userId, sessionId, user, conversation }) => {
    const { spanBatches, overrides } = makeCapture();
    const mw = middleware(overrides);
    const ctx = makeCtx({ options: { metadata: { userId, sessionId } } });

    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());
    await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
    await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

    const spans = spanBatches[0]!;

    for (const s of spans) {
      expect(s.attributes["gen_ai.conversation.id"]).toBe(conversation);
    }

    const root = spans.find((s) => s.kind === SpanKind.INTERNAL)!;
    expect(root.attributes["user.id"]).toBe(user);
    // Reserved keys never leak into td.metadata.*.
    expect(root.attributes["td.metadata.userId"]).toBeUndefined();
    expect(root.attributes["td.metadata.sessionId"]).toBeUndefined();
  },
);

test("multi-iteration run with a tool yields invoke_agent root and parents the tool to its iteration", async () => {
  const { spanBatches, metrics, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx({ hasTools: true });

  await mw.onStart?.(ctx);
  // Iteration 0: model asks for a tool.
  await mw.onConfig?.(ctx, chatConfig({ messages: [{ role: "user", content: "weather?" }] }));
  await mw.onChunk?.(ctx, {
    type: "RUN_FINISHED",
    finishReason: "tool_calls",
    model: "gpt-4o",
  } as never);
  await mw.onUsage?.(ctx, { promptTokens: 8, completionTokens: 2, totalTokens: 10 } as never);
  await mw.onBeforeToolCall?.(ctx, {
    toolName: "getWeather",
    toolCallId: "call_1",
    args: { city: "SF" },
  } as never);
  await mw.onAfterToolCall?.(ctx, {
    toolName: "getWeather",
    toolCallId: "call_1",
    ok: true,
    duration: 42,
    result: { tempF: 70 },
  } as never);
  // Iteration 1: final answer. Opening it closes iteration 0's span.
  (ctx as { iteration: number }).iteration = 1;
  await mw.onConfig?.(ctx, chatConfig({ messages: [{ role: "user", content: "weather?" }] }));
  (ctx as { accumulatedContent: string }).accumulatedContent = "It is 70F in SF.";
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop", model: "gpt-4o" } as never);
  await mw.onUsage?.(ctx, { promptTokens: 12, completionTokens: 6, totalTokens: 18 } as never);
  await mw.onFinish?.(ctx, {
    finishReason: "stop",
    duration: 90,
    content: "It is 70F in SF.",
  } as never);

  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(4);
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  const iterations = byOperation(spans, "chat").filter((s) => s.kind === SpanKind.CLIENT);
  const tool = byOperation(spans, "execute_tool")[0]!;
  expect(iterations).toHaveLength(2);

  // Tools push the root operation to invoke_agent.
  expect(root.attributes["gen_ai.operation.name"]).toBe("invoke_agent");

  // The tool span is parented to iteration 0 (the one whose model call requested it).
  const iteration0 = iterations.find((s) => s.attributes["gen_ai.usage.input_tokens"] === 8)!;
  expect(tool.parentSpanContext?.spanId).toBe(spanId(iteration0));
  expect(tool.attributes["gen_ai.tool.name"]).toBe("getWeather");
  expect(tool.attributes["gen_ai.tool.call.id"]).toBe("call_1");
  expect(tool.attributes["gen_ai.tool.call.arguments"]).toBe(JSON.stringify({ city: "SF" }));
  expect(tool.attributes["gen_ai.tool.call.result"]).toBe(JSON.stringify({ tempF: 70 }));
  expect(tool.status.code).toBe(SpanStatusCode.UNSET);
  expect(iteration0.attributes["gen_ai.response.finish_reasons"]).toEqual(["tool_calls"]);

  const durations = metrics.filter((m) => m.metric === "duration");
  expect(durations.filter((m) => m.attributes["gen_ai.operation.name"] === "chat")).toHaveLength(2);
  expect(
    durations.filter((m) => m.attributes["gen_ai.operation.name"] === "execute_tool"),
  ).toHaveLength(1);
  expect(metrics.filter((m) => m.metric === "tokens")).toHaveLength(4);
});

test("a failed tool call records ERROR status and an exception event", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onBeforeToolCall?.(ctx, { toolName: "t1", toolCallId: "a", args: { n: 1 } } as never);
  await mw.onBeforeToolCall?.(ctx, { toolName: "t2", toolCallId: "b", args: { n: 2 } } as never);
  await mw.onAfterToolCall?.(ctx, {
    toolName: "t1",
    toolCallId: "a",
    ok: true,
    duration: 10,
    result: "ra",
  } as never);
  await mw.onAfterToolCall?.(ctx, {
    toolName: "t2",
    toolCallId: "b",
    ok: false,
    duration: 20,
    error: new Error("kaboom"),
  } as never);
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 50, content: "done" } as never);

  const spans = spanBatches[0]!;
  const tools = byOperation(spans, "execute_tool");
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(tools).toHaveLength(2);

  for (const t of tools) {
    expect(t.parentSpanContext?.spanId).toBe(spanId(iteration));
  }

  const failed = tools.find((t) => t.attributes["gen_ai.tool.name"] === "t2")!;
  expect(failed.status.code).toBe(SpanStatusCode.ERROR);
  expect(failed.attributes["error.type"]).toBe("Error");
  expect(failed.attributes["gen_ai.tool.call.result"]).toBeUndefined();
  const exc = event(failed, "exception");
  expect(exc?.attributes?.["exception.message"]).toBe("kaboom");
  expect(exc?.attributes?.["log.severity_number"]).toBe(17);
});

test("onError marks open iteration and root ERROR and still flushes the batch", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onError?.(ctx, { error: new TypeError("boom"), duration: 30 } as never);

  expect(spanBatches).toHaveLength(1);
  const spans = spanBatches[0]!;
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL)!;
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(root.status.code).toBe(SpanStatusCode.ERROR);
  expect(root.attributes["error.type"]).toBe("TypeError");
  expect(iteration.status.code).toBe(SpanStatusCode.ERROR);
  expect(iteration.attributes["error.type"]).toBe("TypeError");
  const exc = event(root, "exception");
  expect(exc?.attributes?.["exception.message"]).toBe("boom");
  expect(exc?.attributes?.["log.severity_number"]).toBe(17);
  const summary = event(root, "generation.summary");
  expect(summary?.attributes?.["log.severity_number"]).toBe(17);
});

test.each(["chat", "tool"])(
  "%s errors with throwing getters still close and export spans",
  async (path) => {
    const { spanBatches, overrides } = makeCapture();
    const mw = middleware(overrides);
    const ctx = makeCtx();

    const error = Object.defineProperty({}, "message", {
      get() {
        throw new Error("getter failed");
      },
    });

    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());

    if (path === "tool") {
      await mw.onBeforeToolCall?.(ctx, {
        toolName: "lookup",
        toolCallId: "call_error",
        args: {},
      } as never);
      await mw.onAfterToolCall?.(ctx, {
        toolName: "lookup",
        toolCallId: "call_error",
        ok: false,
        error,
        duration: 5,
      } as never);
    }

    await mw.onError?.(ctx, { error, duration: 30 } as never);
    await mw.onError?.(ctx, { error, duration: 30 } as never);

    expect(spanBatches).toHaveLength(1);
    expect(spanBatches[0]).toHaveLength(path === "tool" ? 3 : 2);

    for (const span of spanBatches[0]!) {
      expect(span.ended).toBe(true);
      expect(span.status.code).toBe(SpanStatusCode.ERROR);

      if (span.kind !== SpanKind.CLIENT) {
        expect(event(span, "exception")?.attributes?.["exception.message"]).toBe("Unknown error");
      }
    }
  },
);

test("onAbort closes everything as cancelled", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onBeforeToolCall?.(ctx, { toolName: "slow", toolCallId: "c", args: {} } as never);
  await mw.onAbort?.(ctx, { reason: "user navigated away", duration: 15 } as never);

  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(3);
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  expect(root.status.code).toBe(SpanStatusCode.ERROR);
  expect(root.attributes["error.type"]).toBe("cancelled");
  expect(root.attributes["gen_ai.response.finish_reasons"]).toEqual(["cancelled"]);
  const tool = byOperation(spans, "execute_tool")[0]!;
  expect(tool.status.code).toBe(SpanStatusCode.ERROR);
  expect(tool.attributes["error.type"]).toBe("cancelled");
});

test("no apiKey makes chat and generation hooks a complete no-op that warns once", async () => {
  // The middleware falls back to this variable, which a developer's shell can export.
  vi.stubEnv("TELEMETRY_DEV_API_KEY", undefined);
  const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
  // A fresh module, so that no earlier test has spent the warning of the process.
  vi.resetModules();
  const { telemetryDev } = await import("../src/index.ts");

  try {
    let calls = 0;

    const mw = telemetryDev({
      environment: "test",
      serviceName: "svc",
      fetch: async () => {
        calls += 1;

        return new Response(null, { status: 200 });
      },
    });

    const ctx = makeCtx();

    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());
    await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
    await mw.onUsage?.(ctx, { promptTokens: 1, completionTokens: 1, totalTokens: 2 } as never);
    await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "y" } as never);

    const result = await embed({
      adapter: {
        kind: "embedding",
        name: "openai",
        model: "text-embedding-3-small",
        "~types": {},
        createEmbeddings: async () => ({
          id: "e1",
          model: "text-embedding-3-small",
          embeddings: [{ index: 0, vector: [0.1] }],
          usage: { promptTokens: 1, completionTokens: 0, totalTokens: 1 },
        }),
      } as unknown as EmbeddingAdapter,
      input: "x",
      middleware: [mw as never],
    });

    expect(result).toMatchObject({ id: "e1" });
    expect(calls).toBe(0);
    // The chat and generation parts each read the key: one warning.
    expect(warned.mock.calls).toEqual([
      [
        "[telemetry.dev]",
        'telemetry is off: no API key. Set TELEMETRY_DEV_API_KEY or pass apiKey. Add the middleware only when telemetry is on, or call setLogLevel("error") from @telemetry-dev/tanstack-ai before you create it, and after any init(), to hide this message.',
      ],
    ]);
  } finally {
    warned.mockRestore();
    vi.unstubAllEnvs();
  }
});

test("one middleware instance handles concurrent chats independently", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctxA = makeCtx({ threadId: "thread_a" });
  const ctxB = makeCtx({ threadId: "thread_b", model: "gpt-4o-mini" });

  // Interleave two runs through the SAME instance: per-ctx WeakMap state keeps them apart.
  await mw.onStart?.(ctxA);
  await mw.onStart?.(ctxB);
  await mw.onConfig?.(ctxA, chatConfig());
  await mw.onConfig?.(ctxB, chatConfig());
  await mw.onChunk?.(ctxA, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onUsage?.(ctxA, { promptTokens: 1, completionTokens: 1, totalTokens: 2 } as never);
  await mw.onChunk?.(ctxB, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onUsage?.(ctxB, { promptTokens: 7, completionTokens: 3, totalTokens: 10 } as never);
  await mw.onFinish?.(ctxA, { finishReason: "stop", duration: 5, content: "a" } as never);
  await mw.onFinish?.(ctxB, { finishReason: "stop", duration: 5, content: "b" } as never);

  expect(spanBatches).toHaveLength(2);
  const [batchA, batchB] = [spanBatches[0]!, spanBatches[1]!];
  expect(traceId(batchA[0]!)).not.toBe(traceId(batchB[0]!));
  const rootA = batchA.find((s) => s.kind === SpanKind.INTERNAL)!;
  const rootB = batchB.find((s) => s.kind === SpanKind.INTERNAL)!;
  expect(rootA.attributes["gen_ai.conversation.id"]).toBe("thread_a");
  expect(rootB.attributes["gen_ai.conversation.id"]).toBe("thread_b");
  expect(rootB.attributes["gen_ai.request.model"]).toBe("gpt-4o-mini");
  const iterB = batchB.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(iterB.attributes["gen_ai.usage.input_tokens"]).toBe(7);
});

test("chats on one thread share one trace under the session parent", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);

  const run = async (ctx: ChatMiddlewareContext) => {
    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());
    await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
    await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);
  };

  await run(makeCtx({ runId: "run_1" }));
  await run(makeCtx({ runId: "run_2" }));
  await run(makeCtx({ threadId: "thread_other" }));

  const session = sessionSpanContext("td_live_test", "thread_1");
  const [batch1, batch2, batch3] = spanBatches;

  for (const s of [...batch1!, ...batch2!]) expect(s.spanContext().traceId).toBe(session.traceId);

  for (const batch of [batch1!, batch2!]) {
    const root = batch.find((s) => s.kind === SpanKind.INTERNAL)!;
    expect(root.parentSpanContext?.spanId).toBe(session.spanId);
  }

  expect(batch3![0]!.spanContext().traceId).not.toBe(session.traceId);
});

test("export failure reaches onError even on the waitUntil path", async () => {
  const errors: unknown[] = [];
  let handed: Promise<unknown> | undefined;

  const mw = telemetryDev(
    {
      apiKey: "td_live_test",
      environment: "test",
      serviceName: "svc",
      waitUntil: (p) => {
        handed = p;
      },
      onError: (e) => {
        errors.push(e);
      },
    },
    {
      sendSpans: async () => {
        throw new Error("trace export boom");
      },
      recordDuration: () => {},
      recordTokens: () => {},
    },
  );

  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

  // waitUntil received the handed-off flush promise, which never rejects.
  expect(handed).toBeDefined();
  await expect(handed).resolves.toBeUndefined();
  // The trace-export rejection still surfaced through onError.
  expect(errors).toHaveLength(1);
  expect((errors[0] as Error).message).toBe("trace export boom");
});

test.each(["finish", "error", "abort"])(
  "a throwing onError cannot fail the chat %s hook when span export fails",
  async (terminal) => {
    const reported: unknown[] = [];

    const mw = telemetryDev(
      {
        apiKey: "td_live_test",
        onError: (e) => {
          reported.push(e);
          throw new Error("onError failed");
        },
      },
      {
        sendSpans: async () => {
          throw new Error("trace export boom");
        },
        recordDuration: () => {},
        recordTokens: () => {},
      },
    );

    const ctx = makeCtx();

    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());

    const runTerminal = () => {
      if (terminal === "finish")
        return mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

      if (terminal === "error")
        return mw.onError?.(ctx, { error: new Error("boom"), duration: 5 } as never);

      return mw.onAbort?.(ctx, { reason: "stop", duration: 5 } as never);
    };

    const hook = runTerminal();

    await expect(hook).resolves.toBeUndefined();
    expect(reported.map((e) => (e as Error).message)).toEqual(["trace export boom"]);
  },
);

test("chat telemetry reaches the configured ingest through the configured fetch", async () => {
  const errors: unknown[] = [];
  const posts: Array<{ url: string; authorization: string | null }> = [];

  const mw = telemetryDev({
    apiKey: "td_live_wiring",
    baseUrl: "https://ingest.example.test/",
    environment: "test",
    serviceName: "wiring",
    fetch: async (url: string | Request | URL, init?: RequestInit) => {
      posts.push({
        url: url instanceof Request ? url.url : url.toString(),
        authorization: new Headers(init?.headers).get("authorization"),
      });

      return new Response(null, { status: 200 });
    },
    onError: (e) => {
      errors.push(e);
    },
  });

  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onUsage?.(ctx, { promptTokens: 10, completionTokens: 5, totalTokens: 15 } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

  // The capture probe, the span export, and the metric export.
  expect(posts).toEqual([
    { url: "https://ingest.example.test/v1/traces", authorization: "Bearer td_live_wiring" },
    { url: "https://ingest.example.test/v1/traces", authorization: "Bearer td_live_wiring" },
    { url: "https://ingest.example.test/v1/metrics", authorization: "Bearer td_live_wiring" },
  ]);
  expect(errors).toEqual([]);
});

test("Ollama-style nested sampling options populate gen_ai.request attrs", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(
    ctx,
    chatConfig({ modelOptions: { options: { temperature: 0.2, num_predict: 64 } } }),
  );
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

  const iteration = spanBatches[0]!.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(iteration.attributes["gen_ai.request.temperature"]).toBe(0.2);
  expect(iteration.attributes["gen_ai.request.max_tokens"]).toBe(64);
});

test("an iteration with no usage records no token attributes or metrics (not zeros)", async () => {
  const { spanBatches, metrics, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

  expect(metrics.filter((m) => m.metric === "tokens")).toHaveLength(0);
  expect(metrics.filter((m) => m.metric === "duration")).toHaveLength(1);

  const spans = spanBatches[0]!;
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(iteration.attributes["gen_ai.usage.input_tokens"]).toBeUndefined();
  expect(iteration.attributes["gen_ai.usage.output_tokens"]).toBeUndefined();

  const root = spans.find((s) => s.kind === SpanKind.INTERNAL)!;
  const summary = event(root, "generation.summary");
  expect(summary?.attributes?.["gen_ai.usage.input_tokens"]).toBeUndefined();
  expect(summary?.attributes?.["gen_ai.usage.output_tokens"]).toBeUndefined();
  expect(String(summary?.attributes?.["log.message"])).not.toContain("tokens");
});

// The other chat tests script the hook order; this one pins it to the real engine, which fires
// onConfig for phase "init" before onStart and again before each model call.
test("a real chat() run opens one iteration span per model call", async () => {
  const { spanBatches, metrics, overrides } = makeCapture();
  const timestamp = Date.now();

  const adapter = {
    kind: "text",
    name: "openai",
    model: "gpt-4o",
    "~types": {},
    async *chatStream() {
      yield { type: "RUN_STARTED", runId: "run_real", threadId: "thread_real", timestamp };
      yield { type: "TEXT_MESSAGE_START", messageId: "m1", role: "assistant", timestamp };
      yield { type: "TEXT_MESSAGE_CONTENT", messageId: "m1", delta: "hello", timestamp };
      yield { type: "TEXT_MESSAGE_END", messageId: "m1", timestamp };
      yield {
        type: "RUN_FINISHED",
        runId: "run_real",
        threadId: "thread_real",
        finishReason: "stop",
        model: "gpt-4o-2024-11-20",
        usage: { promptTokens: 3, completionTokens: 2, totalTokens: 5 },
        timestamp,
      };
    },
    structuredOutput: async () => ({ data: {}, rawText: "{}" }),
  };

  const stream = chat({
    adapter: adapter as never,
    messages: [{ role: "user", content: "hi" }],
    middleware: [middleware(overrides)],
  });

  for await (const _chunk of stream);

  expect(spanBatches).toHaveLength(1);
  const spans = spanBatches[0]!;
  expect(spans.filter((s) => s.kind === SpanKind.INTERNAL)).toHaveLength(1);
  const iterations = spans.filter((s) => s.kind === SpanKind.CLIENT);
  expect(iterations).toHaveLength(1);
  const iteration = iterations[0]!;
  expect(JSON.parse(String(iteration.attributes["gen_ai.input.messages"]))).toEqual([
    { role: "user", content: "hi" },
  ]);
  expect(iteration.attributes["gen_ai.output.messages"]).toBe("hello");
  expect(iteration.attributes["gen_ai.usage.input_tokens"]).toBe(3);
  expect(iteration.attributes["gen_ai.response.model"]).toBe("gpt-4o-2024-11-20");
  expect(metrics.filter((m) => m.metric === "duration")).toHaveLength(1);
});

test("chat metrics hold each model call's own time and response model", async () => {
  vi.useFakeTimers({ toFake: ["Date"] });

  try {
    const { metrics, overrides } = makeCapture();
    const toolCallId = "call_1";
    let modelCalls = 0;

    const adapter = {
      kind: "text",
      name: "openrouter",
      model: "openrouter/auto",
      "~types": {},
      async *chatStream() {
        modelCalls += 1;
        yield { type: "RUN_STARTED", runId: "run_real", threadId: "thread_real" };

        if (modelCalls === 1) {
          yield { type: "TOOL_CALL_START", toolCallId, toolCallName: "search", index: 0 };
          yield { type: "TOOL_CALL_ARGS", toolCallId, delta: "{}" };
          yield { type: "TOOL_CALL_END", toolCallId };
        }

        vi.advanceTimersByTime(modelCalls * 1000);
        yield {
          type: "RUN_FINISHED",
          runId: "run_real",
          threadId: "thread_real",
          finishReason: modelCalls === 1 ? "tool_calls" : "stop",
          model: `model-${modelCalls}`,
          usage: { promptTokens: 8, completionTokens: 2, totalTokens: 10 },
        };
      },
      structuredOutput: async () => ({ data: {}, rawText: "{}" }),
    };

    const search = {
      name: "search",
      description: "Search",
      execute: async () => {
        vi.advanceTimersByTime(30_000);

        return "found";
      },
    };

    const stream = chat({
      adapter: adapter as never,
      messages: [{ role: "user", content: "hi" }],
      tools: [search],
      middleware: [middleware(overrides)],
    });

    for await (const _chunk of stream);

    const chatMetrics = metrics.filter((m) => m.attributes["gen_ai.operation.name"] === "chat");

    expect(
      chatMetrics.map((m) => [
        m.tokenType ?? m.metric,
        m.value,
        m.attributes["gen_ai.response.model"],
      ]),
    ).toEqual([
      ["duration", 1, "model-1"],
      ["input", 8, "model-1"],
      ["output", 2, "model-1"],
      ["duration", 2, "model-2"],
      ["input", 8, "model-2"],
      ["output", 2, "model-2"],
    ]);
  } finally {
    vi.useRealTimers();
  }
});

test("input messages keep tool calls and the call id of tool results", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  const call = {
    id: "call_1",
    type: "function",
    function: { name: "getWeather", arguments: '{"city":"SF"}' },
  };

  await mw.onStart?.(ctx);
  await mw.onConfig?.(
    ctx,
    chatConfig({
      messages: [
        { role: "user", content: "weather?" },
        { role: "assistant", content: null, toolCalls: [call] },
        { role: "tool", content: "70F", toolCallId: "call_1" },
      ],
    }),
  );
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

  for (const span of spanBatches[0]!) {
    expect(JSON.parse(String(span.attributes["gen_ai.input.messages"]))).toEqual([
      { role: "user", content: "weather?" },
      { role: "assistant", content: null, tool_calls: [call] },
      { role: "tool", content: "70F", tool_call_id: "call_1" },
    ]);
  }
});

// Supported engines call onConfig after onStart only before a model call, so no engine run reaches
// the phase guard; this calls it directly.
test.each(["init", "afterModel", "modelStream", "beforeTools", "afterTools"] as const)(
  "onConfig for phase %s after onStart opens no iteration span",
  async (phase) => {
    const { spanBatches, overrides } = makeCapture();
    const mw = middleware(overrides);
    const ctx = makeCtx();

    await mw.onStart?.(ctx);
    await mw.onConfig?.(ctx, chatConfig());
    Object.assign(ctx, { phase });
    await mw.onConfig?.(ctx, chatConfig());
    await mw.onUsage?.(ctx, { promptTokens: 10, completionTokens: 5, totalTokens: 15 } as never);
    await mw.onFinish?.(ctx, { finishReason: "stop", duration: 50, content: "done" } as never);

    const iterations = spanBatches[0]!.filter((s) => s.kind === SpanKind.CLIENT);
    expect(iterations).toHaveLength(1);
    expect(iterations[0]!.attributes["gen_ai.usage.input_tokens"]).toBe(10);
  },
);

test("structured output finalization records a separate iteration span", async () => {
  const { spanBatches, metrics, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  Object.assign(ctx, { accumulatedContent: "agent loop text" });
  await mw.onChunk?.(ctx, {
    type: "RUN_FINISHED",
    finishReason: "stop",
    model: "gpt-4o-2024-11-20",
  } as never);
  await mw.onUsage?.(ctx, {
    promptTokens: 10,
    completionTokens: 5,
    totalTokens: 15,
    cost: 0.01,
  } as never);

  Object.assign(ctx, { phase: "structuredOutput" });
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, {
    type: "CUSTOM",
    name: "structured-output.complete",
    value: { object: { a: 1 }, raw: '{"a":1}' },
  } as never);
  await mw.onUsage?.(ctx, { promptTokens: 7, completionTokens: 3, totalTokens: 10 } as never);
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 50, content: '{"a":1}' } as never);

  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(3);

  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  const iterations = byOperation(spans, "chat").filter((s) => s.kind === SpanKind.CLIENT);
  expect(iterations).toHaveLength(2);

  const agentIteration = iterations.find((s) => s.attributes["gen_ai.output.type"] === "text")!;
  expect(agentIteration.attributes["gen_ai.usage.input_tokens"]).toBe(10);
  expect(agentIteration.attributes["gen_ai.usage.output_tokens"]).toBe(5);
  expect(agentIteration.attributes["gen_ai.usage.cost"]).toBe(0.01);
  expect(agentIteration.attributes["gen_ai.output.messages"]).toBe("agent loop text");

  const structuredIteration = iterations.find(
    (s) => s.attributes["gen_ai.output.type"] === "json",
  )!;

  expect(structuredIteration.attributes["gen_ai.usage.input_tokens"]).toBe(7);
  expect(structuredIteration.attributes["gen_ai.usage.output_tokens"]).toBe(3);
  expect(structuredIteration.attributes["gen_ai.output.messages"]).toBe('{"a":1}');

  const summary = event(root, "generation.summary");
  expect(summary?.attributes?.["gen_ai.usage.input_tokens"]).toBe(17);
  expect(summary?.attributes?.["gen_ai.usage.output_tokens"]).toBe(8);

  const inputTokens = metrics
    .filter((m) => m.metric === "tokens" && m.tokenType === "input")
    .map((m) => m.value);

  expect(inputTokens).toEqual([10, 7]);
});

test("RUN_FINISHED usage is kept as a fallback when onUsage never fires", async () => {
  const { spanBatches, metrics, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, {
    type: "RUN_FINISHED",
    finishReason: "stop",
    usage: { promptTokens: 4, completionTokens: 2, totalTokens: 6 },
  } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);

  const iteration = spanBatches[0]!.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(iteration.attributes["gen_ai.usage.input_tokens"]).toBe(4);
  expect(iteration.attributes["gen_ai.usage.output_tokens"]).toBe(2);
  expect(metrics.filter((m) => m.metric === "tokens")).toHaveLength(2);
});

test("tool wait finalization flushes an invoke_agent run once and ignores later finish", async () => {
  const { spanBatches, metrics, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  Object.assign(ctx, { accumulatedContent: "Waiting on external tools." });
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "tool_calls" } as never);
  await mw.onToolPhaseComplete?.(ctx, {
    toolCalls: [],
    results: [],
    needsApproval: [
      {
        toolCallId: "call_approve",
        toolName: "approveTransfer",
        input: { amount: 25 },
        approvalId: "approval_1",
      },
    ],
    needsClientExecution: [
      { toolCallId: "call_client", toolName: "clientLookup", input: { id: "cust_1" } },
    ],
  } as never);

  expect(spanBatches).toHaveLength(1);
  expect(metrics.filter((m) => m.metric === "duration")).toHaveLength(1);

  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(2);
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(root.endTime[0]).toBeGreaterThan(0);
  expect(iteration.endTime[0]).toBeGreaterThan(0);
  expect(iteration.parentSpanContext?.spanId).toBe(spanId(root));
  expect(root.attributes["gen_ai.operation.name"]).toBe("invoke_agent");
  expect(root.attributes["gen_ai.response.finish_reasons"]).toEqual(["tool_calls"]);
  expect(root.attributes["gen_ai.output.messages"]).toBe("Waiting on external tools.");
  expect(root.status.code).toBe(SpanStatusCode.UNSET);

  const summary = event(root, "generation.summary");
  expect(summary?.attributes?.["log.severity_number"]).toBe(9);
  expect(String(summary?.attributes?.["log.message"])).toContain(
    "Generation paused awaiting tools",
  );
  expect(String(summary?.attributes?.["log.message"])).toContain("approveTransfer");
  expect(String(summary?.attributes?.["log.message"])).toContain("clientLookup");
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "late finish" } as never);
  expect(spanBatches).toHaveLength(1);
});

test("tool phase completion with no pending work is a no-op and later finish flushes normally", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onToolPhaseComplete?.(ctx, {
    toolCalls: [],
    results: [],
    needsApproval: [],
    needsClientExecution: [],
  } as never);
  expect(spanBatches).toHaveLength(0);

  Object.assign(ctx, { accumulatedContent: "normal final answer" });
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, {
    finishReason: "stop",
    duration: 5,
    content: "normal final answer",
  } as never);

  expect(spanBatches).toHaveLength(1);
  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(2);
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(root.attributes["gen_ai.operation.name"]).toBe("chat");
  expect(root.attributes["gen_ai.response.finish_reasons"]).toEqual(["stop"]);
  expect(root.attributes["gen_ai.output.messages"]).toBe("normal final answer");
  expect(iteration.attributes["gen_ai.output.messages"]).toBe("normal final answer");
  expect(String(event(root, "generation.summary")?.attributes?.["log.message"])).toContain(
    "Generation completed (stop)",
  );
});

test("tool wait finalization ends and flushes a dangling tool span", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx({ hasTools: true });

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "tool_calls" } as never);
  await mw.onBeforeToolCall?.(ctx, {
    toolName: "serverApprovalTool",
    toolCallId: "call_open",
    args: { id: "abc" },
  } as never);
  await mw.onToolPhaseComplete?.(ctx, {
    toolCalls: [],
    results: [],
    needsApproval: [
      {
        toolCallId: "call_waiting",
        toolName: "approveServerTool",
        input: { id: "abc" },
        approvalId: "approval_2",
      },
    ],
    needsClientExecution: [],
  } as never);

  expect(spanBatches).toHaveLength(1);
  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(3);
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  const iteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  const tool = byOperation(spans, "execute_tool")[0]!;
  expect(root.attributes["gen_ai.operation.name"]).toBe("invoke_agent");
  expect(tool.parentSpanContext?.spanId).toBe(spanId(iteration));
  expect(tool.attributes["gen_ai.tool.name"]).toBe("serverApprovalTool");
  expect(tool.attributes["gen_ai.tool.call.id"]).toBe("call_open");
  expect(tool.attributes["gen_ai.tool.call.arguments"]).toBe(JSON.stringify({ id: "abc" }));
  expect(tool.status.code).toBe(SpanStatusCode.UNSET);
  expect(tool.endTime[0]).toBeGreaterThan(0);
});

test("structured output root prefers finalization JSON over stale finish content", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx();

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  Object.assign(ctx, { accumulatedContent: "agent loop text" });
  await mw.onChunk?.(ctx, {
    type: "RUN_FINISHED",
    finishReason: "stop",
    model: "gpt-4o-2024-11-20",
  } as never);

  Object.assign(ctx, { phase: "structuredOutput" });
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, {
    type: "CUSTOM",
    name: "structured-output.complete",
    value: { object: { final: true }, raw: '{"final":true}' },
  } as never);
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, {
    finishReason: "stop",
    duration: 50,
    content: "agent loop text",
  } as never);

  const root = spanBatches[0]!.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  expect(root.attributes["gen_ai.output.messages"]).toBe('{"final":true}');
  expect(root.attributes["gen_ai.output.messages"]).not.toBe("agent loop text");
});

test("structured output root records finalization JSON when finish content is empty", async () => {
  const { spanBatches, overrides } = makeCapture();
  const mw = middleware(overrides);
  const ctx = makeCtx({ phase: "structuredOutput" });

  await mw.onStart?.(ctx);
  await mw.onConfig?.(ctx, chatConfig());
  await mw.onChunk?.(ctx, {
    type: "CUSTOM",
    name: "structured-output.complete",
    value: { object: { skipped: true }, raw: '{"skipped":true}' },
  } as never);
  await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
  await mw.onFinish?.(ctx, { finishReason: "stop", duration: 50, content: "" } as never);

  const spans = spanBatches[0]!;
  expect(spans).toHaveLength(2);
  const root = spans.find((s) => s.kind === SpanKind.INTERNAL && s.name === "chat")!;
  const structuredIteration = spans.find((s) => s.kind === SpanKind.CLIENT)!;
  expect(structuredIteration.attributes["gen_ai.output.type"]).toBe("json");
  expect(structuredIteration.attributes["gen_ai.output.messages"]).toBe('{"skipped":true}');
  expect(root.attributes["gen_ai.output.messages"]).toBe('{"skipped":true}');
});

test("session chats export spans only when the configured sampler selects them", async () => {
  const roots: Sampler[] = [
    new AlwaysOnSampler(),
    new AlwaysOffSampler(),
    new TraceIdRatioBasedSampler(0.5),
    { shouldSample: () => ({ decision: SamplingDecision.RECORD }), toString: () => "RecordOnly" },
  ];

  for (const root of roots) {
    const sampler = new ParentBasedSampler({ root });
    const { spanBatches, overrides } = makeCapture();
    const errors: unknown[] = [];

    const mw = telemetryDev(
      {
        apiKey: "td_live_test",
        serviceName: "sampling",
        sampler,
        onError: (error) => errors.push(error),
      },
      overrides,
    );

    const expected: string[] = [];

    for (let i = 0; i < 20; i++) {
      const threadId = `session-${i}`;
      const id = sessionSpanContext("td_live_test", threadId).traceId;

      if (
        sampler.shouldSample(ROOT_CONTEXT, id, "chat", SpanKind.INTERNAL, {}, []).decision ===
        SamplingDecision.RECORD_AND_SAMPLED
      )
        expected.push(id, id);
      const ctx = makeCtx({ threadId });
      await mw.onStart?.(ctx);
      await mw.onConfig?.(ctx, chatConfig());
      await mw.onChunk?.(ctx, { type: "RUN_FINISHED", finishReason: "stop" } as never);
      await mw.onFinish?.(ctx, { finishReason: "stop", duration: 5, content: "ok" } as never);
    }

    expect(spanBatches.flat().map(traceId)).toEqual(expected);
    expect(errors).toEqual([]);
  }
});
