import { SpanStatusCode } from "@opentelemetry/api";
import { InMemoryLogRecordExporter } from "@opentelemetry/sdk-logs";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  type ReadableSpan,
} from "@opentelemetry/sdk-trace-base";
import { flush, type ClientOverrides } from "@telemetry-dev/sdk";
import { Client, SessionStore, type SessionEvent } from "eve/client";
import type { HookContext } from "eve/hooks";
import type { InstrumentationModelStartedInput } from "eve/instrumentation";
import { afterEach, expect, test, vi } from "vitest";

import { wrapEveClient } from "../src/client.ts";
import { resetForTesting } from "../src/config.ts";
import { telemetryDevHook } from "../src/hook.ts";
import { telemetryDevOtelIntegration } from "../src/otel.ts";

interface Exporters extends ClientOverrides {
  logs: InMemoryLogRecordExporter;
  spans: InMemorySpanExporter;
}

function makeExporters(): Exporters {
  const spans = new InMemorySpanExporter();
  const logs = new InMemoryLogRecordExporter();

  return { logRecordExporter: logs, logs, spanExporter: spans, spans };
}

function telemetryOptions<TOptions extends object>(options?: TOptions) {
  return {
    environment: "test",
    exportMode: "immediate" as const,
    logLevel: "silent" as const,
    fetch: async () => new Response(null, { status: 200 }),
    ...options,
  };
}

function requestUrl(input: Parameters<typeof fetch>[0]): string {
  if (input instanceof URL) return input.href;

  if (input instanceof Request) return input.url;

  return String(input);
}

afterEach(async () => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  await resetForTesting();
});

type Auth = { principalId: string; principalType: string } | null;

function modelStarted(current: Auth, initiator: Auth = null): InstrumentationModelStartedInput {
  const context = (auth: Auth) =>
    auth && { ...auth, attributes: {}, authenticator: "test", issuer: undefined };

  return {
    channel: { kind: "http", metadata: {} },
    modelInput: { messages: [] },
    run: { attempt: 0, id: "run_0" },
    session: { auth: { current: context(current), initiator: context(initiator) }, id: "s1" },
  } as never;
}

test.each([
  {
    name: "the current caller",
    current: { principalId: "alice", principalType: "user" },
    initiator: { principalId: "bob", principalType: "user" },
    expected: { "user.id": "alice" },
  },
  {
    name: "the initiator when there is no current caller",
    current: null,
    initiator: { principalId: "bob", principalType: "user" },
    expected: { "user.id": "bob" },
  },
  {
    name: "the user who started a session a service continues",
    current: { principalId: "deploy-bot", principalType: "service" },
    initiator: { principalId: "bob", principalType: "user" },
    expected: { "user.id": "bob" },
  },
  {
    name: "no one for a scheduled run",
    current: { principalId: "eve:app", principalType: "runtime" },
    initiator: null,
    expected: undefined,
  },
  {
    name: "no one for an anonymous caller",
    current: { principalId: "anonymous", principalType: "anonymous" },
    initiator: null,
    expected: undefined,
  },
])("server integration adds user.id from $name", ({ current, initiator, expected }) => {
  const integration = telemetryDevOtelIntegration({ logLevel: "silent" } as never);

  expect(integration.runtimeContext?.(modelStarted(current, initiator))).toEqual(expected);
});

test("server integration merges the caller's runtime context over user.id and survives its errors", () => {
  const errors: string[] = [];
  const input = modelStarted({ principalId: "alice", principalType: "user" });

  const merged = telemetryDevOtelIntegration({
    runtimeContext: () => ({ "team.id": "support", "user.id": "override" }),
  });

  expect(merged.runtimeContext?.(input)).toEqual({ "team.id": "support", "user.id": "override" });

  const failing = telemetryDevOtelIntegration({
    onError: (error) => {
      errors.push(error.message);
      throw new Error("onError must not escape");
    },
    runtimeContext: () => {
      throw new Error("bad context");
    },
  });

  expect(failing.runtimeContext?.(input)).toEqual({ "user.id": "alice" });
  expect(errors).toEqual(["bad context"]);
});

test.each([
  { name: "default", options: {}, exported: ["invoke_agent support", "ai.streamText", "sdk-span"] },
  {
    name: "custom",
    options: { spanFilter: (span: ReadableSpan) => span.instrumentationScope.name === "workflow" },
    exported: ["step.execute"],
  },
])("server integration exports spans by the $name filter", async ({ options, exported }) => {
  const sent: string[] = [];
  const bodies: string[] = [];

  const integration = telemetryDevOtelIntegration({
    apiKey: "td_live_test",
    baseUrl: "https://ingest.test",
    exportMode: "immediate",
    metrics: false,
    fetch: async (input, init) => {
      if (!new Headers(init?.headers).has("x-telemetry-dev-capture-probe")) {
        sent.push(requestUrl(input));
        bodies.push(Buffer.from(init?.body as Uint8Array).toString("latin1"));
      }

      return new Response(null, { status: 200 });
    },
    ...options,
  });

  const provider = new BasicTracerProvider({
    spanProcessors: integration.spanProcessors.filter((processor) => typeof processor !== "string"),
  });

  try {
    provider.getTracer("eve.agent").startSpan("invoke_agent support").end();
    provider.getTracer("gen_ai").startSpan("ai.streamText").end();
    provider.getTracer("@telemetry-dev/sdk").startSpan("sdk-span").end();
    provider.getTracer("workflow").startSpan("step.execute").end();
    provider.getTracer("eve.channel").startSpan("POST /eve/v1/session").end();
    await provider.forceFlush();
  } finally {
    await provider.shutdown();
  }

  // Each exported span is one immediate export request; span names are plain strings in the
  // protobuf body.
  expect(sent).toEqual(Array(exported.length).fill("https://ingest.test/v1/traces"));
  const names = ["invoke_agent support", "ai.streamText", "sdk-span", "step.execute", "POST /eve"];
  expect(names.filter((name) => bodies.some((body) => body.includes(name)))).toEqual(exported);
});

test.each([
  { name: "recordInputs", option: { recordInputs: false } },
  { name: "captureInput", option: { captureInput: false } },
])(
  "server integration still removes content that the 0.x $name switch turned off",
  async ({ option }) => {
    const bodies: string[] = [];

    const integration = telemetryDevOtelIntegration({
      apiKey: "td_live_test",
      baseUrl: "https://ingest.test",
      exportMode: "immediate",
      metrics: false,
      ...option,
      fetch: async (_input, init) => {
        if (!new Headers(init?.headers).has("x-telemetry-dev-capture-probe")) {
          bodies.push(Buffer.from(init?.body as Uint8Array).toString("latin1"));
        }

        return new Response(null, { status: 200 });
      },
    });

    const provider = new BasicTracerProvider({
      spanProcessors: integration.spanProcessors.filter(
        (processor) => typeof processor !== "string",
      ),
    });

    try {
      provider
        .getTracer("eve.agent")
        .startSpan("invoke_agent support", {
          attributes: {
            "gen_ai.input.messages": "the prompt",
            "gen_ai.output.messages": "the reply",
          },
        })
        .end();
      await provider.forceFlush();
    } finally {
      await provider.shutdown();
    }

    expect(bodies).toHaveLength(1);
    expect(bodies[0]).not.toContain("the prompt");
    expect(bodies[0]).toContain("the reply");
  },
);

function hookContext(sessionId = "session-log"): HookContext<"*"> {
  return {
    agent: { name: "support-agent" },
    channel: { kind: "http", metadata: {} },
    session: {
      auth: { current: null, initiator: null },
      id: sessionId,
      turn: { id: "turn_3", sequence: 3 },
    },
  } as never;
}

/** Runs events through the hook; an event's `session` names another session than the default. */
async function hookLogs(
  events: ReadonlyArray<SessionEvent & { session?: string }>,
  onError?: (error: Error) => void,
) {
  const exporters = makeExporters();
  const hook = telemetryDevHook(telemetryOptions({ onError }), exporters);

  for (const { session, ...event } of events) {
    await hook.events["*"]?.(event as never, hookContext(session));
  }

  await flush();

  return exporters.logs.getFinishedLogRecords().map((record) => ({
    body: record.body,
    eventName: record.eventName,
    severity: record.severityText,
    attributes: record.attributes,
  }));
}

test("hook logs failures with their codes and names the tool or subagent that failed", async () => {
  const scope = { runId: "run_0", turnId: "turn_3" };

  const logs = await hookLogs([
    {
      type: "call.requested",
      scope,
      data: {
        callId: "call-1",
        capability: { kind: "tool", name: "lookup" },
        owner: { runId: "run_0" },
      },
    },
    // Call ids come from the model and repeat across sessions.
    {
      type: "call.requested",
      session: "session-other",
      scope,
      data: {
        callId: "call-1",
        capability: { kind: "tool", name: "delete_file" },
        owner: { runId: "run_0" },
      },
    },
    {
      type: "call.requested",
      scope,
      data: {
        callId: "call-2",
        capability: { kind: "agent", name: "researcher" },
        owner: { runId: "run_0" },
      },
    },
    { type: "call.settled", scope, data: { callId: "call-0", outcome: "completed" } },
    {
      type: "call.settled",
      scope,
      data: { callId: "call-1", outcome: "failed", error: { code: "TOOL_ERROR", message: "boom" } },
    },
    {
      type: "call.settled",
      scope,
      data: { callId: "call-2", outcome: "rejected", reason: "declined" },
    },
    {
      type: "context.settled",
      data: {
        changeId: "change_1",
        kind: "compaction",
        outcome: "failed",
        error: { code: "COMPACTION_FAILED", message: "summary too long" },
      },
    },
    {
      type: "turn.settled",
      scope: { turnId: "turn_3" },
      data: {
        turnId: "turn_3",
        outcome: "failed",
        error: { code: "MODEL_CALL_FAILED", message: "provider down", id: "err_1" },
      },
    },
  ]);

  expect(logs).toEqual([
    {
      body: "Tool failed: boom",
      eventName: "call.settled",
      severity: "ERROR",
      attributes: expect.objectContaining({
        "gen_ai.conversation.id": "session-log",
        "gen_ai.agent.name": "support-agent",
        "eve.turn.id": "turn_3",
        "eve.run.id": "run_0",
        "gen_ai.tool.call.id": "call-1",
        "gen_ai.tool.name": "lookup",
        "eve.call.outcome": "failed",
        "error.code": "TOOL_ERROR",
      }),
    },
    {
      body: "Subagent rejected: declined",
      eventName: "call.settled",
      severity: "WARN",
      attributes: expect.objectContaining({
        "gen_ai.tool.name": "eve:subagent:researcher",
        "eve.subagent.name": "researcher",
      }),
    },
    {
      body: "Context compaction failed: summary too long",
      eventName: "context.settled",
      severity: "ERROR",
      attributes: expect.objectContaining({ "error.code": "COMPACTION_FAILED" }),
    },
    {
      body: "Turn failed: provider down",
      eventName: "turn.settled",
      severity: "ERROR",
      attributes: expect.objectContaining({
        "error.code": "MODEL_CALL_FAILED",
        "eve.error.id": "err_1",
      }),
    },
  ]);
});

test("hook logs usage and input requests but never message, tool, or reply content", async () => {
  const scope = { runId: "run_0", turnId: "turn_3" };

  const logs = await hookLogs([
    {
      type: "delivery.consumed",
      scope: { turnId: "turn_3" },
      data: {
        deliveryId: "d1",
        turnId: "turn_3",
        parts: [{ kind: "text", text: "my card is 4111 1111" }],
      },
    },
    {
      type: "call.requested",
      scope,
      data: {
        callId: "call-1",
        capability: { kind: "tool", name: "charge" },
        input: { card: "4111 1111" },
        owner: { runId: "run_0" },
      },
    },
    {
      type: "interaction.opened",
      scope: { turnId: "turn_3" },
      data: {
        interactionId: "i1",
        subject: { callId: "call-1" },
        request: { kind: "approval", prompt: "Charge 4111 1111?" },
      },
    },
    {
      type: "interaction.settled",
      scope: { turnId: "turn_3" },
      data: { interactionId: "i1", outcome: "declined", response: { note: "4111 1111" } },
    },
    {
      type: "content.completed",
      scope,
      data: { kind: "text", partId: "p1", phase: "reply", value: "charged 4111 1111" },
    },
    {
      type: "usage.recorded",
      scope,
      data: {
        kind: "model",
        usage: { inputTokens: 11, outputTokens: 7, cacheReadTokens: 2, cacheWriteTokens: 3 },
      },
    },
  ]);

  expect(logs.map(({ body, severity }) => [body, severity])).toEqual([
    ["Message received", "DEBUG"],
    ["Input requested (approval)", "INFO"],
    ["Input declined (approval)", "WARN"],
    ["Usage recorded (model): 11 in / 7 out tokens", "INFO"],
  ]);
  expect(logs.at(-1)?.attributes).toEqual(
    expect.objectContaining({
      "gen_ai.usage.input_tokens": 11,
      "gen_ai.usage.output_tokens": 7,
      "eve.usage.cache_read_tokens": 2,
      "eve.usage.cache_write_tokens": 3,
    }),
  );
  expect(JSON.stringify(logs)).not.toContain("4111");
});

test("hook swallows its own failures even when onError throws", async () => {
  const errors: string[] = [];

  const logs = await hookLogs(
    [{ type: "turn.paused", scope: { turnId: "turn_3" }, data: null } as never],
    (error) => {
      errors.push(error.message);
      throw new Error("onError must not escape");
    },
  );

  expect(logs).toEqual([]);
  expect(errors).toHaveLength(1);
});

const SESSION = "wrun_test";

type Line = { at: string; facts: SessionEvent[] } | { progress: SessionEvent };

const commit = (...facts: SessionEvent[]): Line => ({ at: "2026-12-07T19:33:42.212Z", facts });

function turnLines(
  deliveryId: string,
  turnId: string,
  ending: readonly Line[],
  middle: readonly Line[] = [],
): Line[] {
  return [
    commit({
      type: "delivery.admitted",
      data: { deliveryId, principal: { id: "alice", type: "user" } },
    }),
    commit(
      {
        type: "turn.started",
        scope: { turnId },
        data: { turnId, cause: { deliveryId }, follows: null },
      },
      {
        type: "delivery.consumed",
        scope: { turnId },
        data: { deliveryId, turnId, parts: [{ kind: "text", text: "hi" }] },
      },
    ),
    ...middle,
    ...ending,
  ];
}

function settled(
  deliveryId: string,
  turnId: string,
  turn: Record<string, unknown>,
  delivery: string,
): Line[] {
  return [
    commit(
      { type: "turn.settled", scope: { turnId }, data: { turnId, ...turn } } as never,
      { type: "delivery.settled", data: { deliveryId, outcome: delivery, turnId } } as never,
    ),
  ];
}

const content = (runId: string, text: string, phase: string, finishReason = "stop"): Line[] => [
  {
    progress: {
      type: "content.delta",
      scope: { runId },
      data: { partId: `${runId}.0`, kind: "text", delta: text },
    },
  },
  commit({
    type: "content.completed",
    scope: { runId },
    data: { kind: "text", partId: `${runId}.0`, phase, runId, value: text },
  }),
  commit(
    {
      type: "model.settled",
      scope: { runId },
      data: { runId, outcome: "completed", finishReason },
    },
    {
      type: "usage.recorded",
      scope: { runId },
      data: {
        kind: "model",
        owner: { runId },
        usage: {
          inputTokens: 120,
          outputTokens: 30,
          cacheReadTokens: 20,
          cacheWriteTokens: 0,
          costUsd: 0.01,
        },
      },
    },
  ),
];

/**
 * A fake eve server: POSTs accept the next delivery, and stream reads serve the session's
 * stored lines from the requested index, as eve 1.9's HTTP channel does.
 */
function stubEve(
  deliveries: ReadonlyArray<{ id: string; lines: readonly Line[] }>,
  postStatus = 202,
  /** When set, stream reads need this authorization header. */
  authorize?: string,
  /** How each stream read ends: a lease end makes the reader reconnect, an end stops it. */
  streamEnd: "stream.lease-ended" | "stream.ended" = "stream.lease-ended",
) {
  const stored: Line[] = [
    commit({ type: "session.started", data: { runtime: { agentId: "a", eveVersion: "1.9.0" } } }),
  ];
  const queue = [...deliveries];
  const posts: unknown[] = [];
  const reads: Array<{ startIndex: number; authorization: string | null }> = [];

  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: Parameters<typeof fetch>[0], init?: RequestInit) => {
      const url = new URL(requestUrl(input));

      if (init?.method === "POST") {
        posts.push(typeof init.body === "string" ? JSON.parse(init.body) : null);

        if (postStatus >= 400) return new Response("unavailable", { status: postStatus });
        const next = queue.shift();

        if (!next) throw new Error("unexpected POST");
        stored.push(...next.lines);

        return Response.json(
          { ok: true, sessionId: SESSION, deliveryId: next.id },
          { status: 202, headers: { "x-eve-session-id": SESSION } },
        );
      }

      const start = Number(url.searchParams.get("startIndex") ?? 0);
      const authorization = new Headers(init?.headers).get("authorization");
      reads.push({ startIndex: start, authorization });

      if (authorize && authorization !== authorize) {
        return new Response("unauthorized", { status: 401 });
      }

      const body = stored
        .slice(start)
        .map((line) => `${JSON.stringify(line)}\n`)
        .join("");

      return new Response(`${body}${JSON.stringify({ $eve: streamEnd })}\n`, {
        headers: {
          "content-type": "application/x-ndjson; charset=utf-8",
          "x-eve-session-id": SESSION,
          "x-eve-stream-format": "ndjson",
          "x-eve-stream-version": "27",
        },
      });
    }),
  );

  return { posts, reads };
}

function wrapClient(exporters: Exporters) {
  return wrapEveClient(
    new Client({ baseUrl: "https://eve.test" }),
    telemetryOptions({ apiKey: "td_live_test", agentName: "wrapped-agent" }),
    exporters,
  );
}

async function finishedSpans(exporters: Exporters, count: number): Promise<ReadableSpan[]> {
  await vi.waitFor(async () => {
    await flush();
    expect(exporters.spans.getFinishedSpans()).toHaveLength(count);
  });

  return exporters.spans.getFinishedSpans();
}

test("wrapped client traces a turn from its input to its reply, without usage", async () => {
  stubEve([
    {
      id: "d1",
      lines: turnLines(
        "d1",
        "turn_0",
        settled("d1", "turn_0", { outcome: "completed", reply: ["run_1.0", "run_2.0"] }, "handled"),
        [
          ...content("run_0", "Checking.", "narration", "tool-calls"),
          ...content("run_1", "It is sunny.", "reply", "tool-calls"),
          ...content("run_2", "Take a hat.", "reply"),
        ],
      ),
    },
  ]);
  const exporters = makeExporters();

  const { delivery } = await wrapClient(exporters).sessions.create({ message: "Weather?" });

  // The caller's own read is unaffected by the wrapper's.
  await expect(delivery.result()).resolves.toMatchObject({ reply: "It is sunny.\nTake a hat." });

  const [span] = await finishedSpans(exporters, 1);

  expect(span!.name).toBe("invoke_agent");
  expect(span!.status.code).not.toBe(SpanStatusCode.ERROR);
  expect(span!.attributes).toEqual(
    expect.objectContaining({
      "gen_ai.operation.name": "invoke_agent",
      "gen_ai.agent.name": "wrapped-agent",
      "gen_ai.conversation.id": SESSION,
      "gen_ai.input.messages": "Weather?",
      "gen_ai.output.messages": "It is sunny.\nTake a hat.",
      "gen_ai.response.finish_reasons": ["stop"],
      "eve.delivery.id": "d1",
      "eve.delivery.outcome": "handled",
      "eve.turn.id": "turn_0",
    }),
  );
  expect(span!.attributes["gen_ai.response.time_to_first_chunk"]).toEqual(expect.any(Number));
  // The server's spans count each call; eve 1.x never puts them in the caller's trace.
  expect(
    Object.keys(span!.attributes).filter((key) => key.includes("usage") || key.includes("cost")),
  ).toEqual([]);
});

test("wrapped client traces each turn of an idle-created session, and respond() answers", async () => {
  const waiting = commit(
    {
      type: "interaction.opened",
      scope: { turnId: "turn_0" },
      data: {
        interactionId: "i1",
        subject: { turnId: "turn_0" },
        request: { kind: "approval", prompt: "ok?" },
      },
    },
    {
      type: "turn.paused",
      scope: { turnId: "turn_0" },
      data: { turnId: "turn_0", awaiting: [{ interactionId: "i1" }] },
    },
    {
      type: "delivery.settled",
      data: { deliveryId: "d1", outcome: "awaiting-input", turnId: "turn_0" },
    },
  );
  const { posts } = stubEve([
    { id: "d0", lines: [] },
    { id: "d1", lines: turnLines("d1", "turn_0", [waiting]) },
    {
      id: "d2",
      lines: turnLines(
        "d2",
        "turn_1",
        settled("d2", "turn_1", { outcome: "completed" }, "handled"),
      ),
    },
  ]);
  const exporters = makeExporters();

  const { session } = await wrapClient(exporters).sessions.create();
  await session.send("Delete the file");
  await finishedSpans(exporters, 1);
  // The wrapper reads through a handle of its own, so the caller's stored cursor stays put.
  expect(session.state.streamIndex).toBe(0);
  await session.respond([{ interactionId: "i1", optionId: "approve" }] as never);
  const spans = await finishedSpans(exporters, 2);

  expect(posts).toEqual([
    null,
    { message: "Delete the file" },
    { answers: [{ interactionId: "i1", optionId: "approve" }] },
  ]);
  expect(spans.map((span) => span.attributes["eve.delivery.outcome"])).toEqual([
    "awaiting-input",
    "handled",
  ]);
  expect(spans[0]!.status.code).not.toBe(SpanStatusCode.ERROR);
  expect(spans[0]!.events.map((event) => event.name)).toEqual(["input.requested"]);
  expect(spans[1]!.attributes["gen_ai.input.messages"]).toContain("approve");
});

test.each<{ name: string; lines: Line[]; code: string | undefined; finishReason: string }>([
  {
    name: "a failed turn, by the turn's error code",
    lines: turnLines(
      "d1",
      "turn_0",
      settled(
        "d1",
        "turn_0",
        { outcome: "failed", error: { code: "MODEL_CALL_FAILED", message: "provider down" } },
        "failed",
      ),
    ),
    code: "MODEL_CALL_FAILED",
    finishReason: "error",
  },
  {
    name: "a refused delivery",
    lines: turnLines("d1", "turn_0", [
      commit({
        type: "delivery.settled",
        data: { deliveryId: "d1", outcome: "refused", reason: "busy" },
      }),
    ]),
    code: "delivery_refused",
    finishReason: "error",
  },
  {
    name: "a failed session, by the session's error code",
    lines: turnLines("d1", "turn_0", [
      commit(
        {
          type: "turn.settled",
          scope: { turnId: "turn_0" },
          data: { turnId: "turn_0", outcome: "cancelled" },
        },
        {
          type: "delivery.settled",
          data: { deliveryId: "d1", outcome: "handled", turnId: "turn_0" },
        },
        {
          type: "session.ended",
          data: {
            outcome: "failed",
            cause: { turnId: "turn_0" },
            error: { code: "SESSION_CRASHED", message: "worker lost" },
          },
        } as never,
      ),
    ]),
    code: "SESSION_CRASHED",
    finishReason: "error",
  },
  {
    name: "a message a failed session cut before any turn took it, by the session's error code",
    lines: [
      commit({
        type: "delivery.admitted",
        data: { deliveryId: "d1", principal: { id: "alice", type: "user" } },
      }),
      commit(
        {
          type: "delivery.settled",
          data: { deliveryId: "d1", outcome: "failed", reason: "session-ended" },
        },
        {
          type: "session.ended",
          data: { outcome: "failed", error: { code: "MODEL_ERROR", message: "boom" } },
        } as never,
      ),
    ],
    code: "MODEL_ERROR",
    finishReason: "error",
  },
  {
    name: "a cancelled turn",
    lines: turnLines("d1", "turn_0", settled("d1", "turn_0", { outcome: "cancelled" }, "handled")),
    code: undefined,
    finishReason: "cancelled",
  },
])("wrapped client marks $name as an error", async ({ lines, code, finishReason }) => {
  stubEve([{ id: "d1", lines }]);
  const exporters = makeExporters();

  await wrapClient(exporters).sessions.create({ message: "hi" });
  const [span] = await finishedSpans(exporters, 1);

  expect(span!.status.code).toBe(SpanStatusCode.ERROR);
  expect(span!.attributes["error.code"]).toBe(code);
  expect(span!.attributes["gen_ai.response.finish_reasons"]).toEqual([finishReason]);
});

test("wrapped client keeps another turn's events off its span", async () => {
  const other = { turnId: "turn_other" };
  // Queued behind turn_other: admitted while it still streams, consumed once it settles.
  const [admitted, consumed] = turnLines("d1", "turn_0", []);

  stubEve([
    {
      id: "d1",
      lines: [
        admitted!,
        {
          progress: {
            type: "content.delta",
            scope: { runId: "run_x" },
            data: { partId: "run_x.0", kind: "text", delta: "earlier" },
          },
        },
        commit(
          {
            type: "model.settled",
            scope: { runId: "run_x" },
            data: { runId: "run_x", outcome: "completed", finishReason: "length" },
          },
          {
            type: "child.opened",
            scope: { runId: "run_x" },
            data: { name: "researcher", owner: { callId: "c" }, sessionId: "child", stream: {} },
          } as never,
          {
            type: "turn.settled",
            scope: other,
            data: {
              turnId: "turn_other",
              outcome: "failed",
              error: { code: "OTHER", message: "x" },
            },
          },
        ),
        consumed!,
        // This turn's model call has no settlement, so a leaked finish reason would show.
        ...content("run_0", "Done.", "reply").slice(0, 2),
        ...settled("d1", "turn_0", { outcome: "completed", reply: ["run_0.0"] }, "handled"),
      ],
    },
  ]);
  const exporters = makeExporters();

  await wrapClient(exporters).sessions.create({ message: "hi" });
  const [span] = await finishedSpans(exporters, 1);

  expect(span!.status.code).not.toBe(SpanStatusCode.ERROR);
  expect(span!.events).toEqual([]);
  expect(span!.attributes["gen_ai.response.finish_reasons"]).toBeUndefined();
  expect(span!.attributes["gen_ai.output.messages"]).toBe("Done.");
});

test("wrapped client records a turn's structured result as its output", async () => {
  stubEve([
    {
      id: "d1",
      lines: turnLines(
        "d1",
        "turn_0",
        settled("d1", "turn_0", { outcome: "completed", reply: ["run_0.0", "run_0.1"] }, "handled"),
        [
          ...content("run_0", "Here it is.", "reply"),
          commit({
            type: "content.completed",
            scope: { runId: "run_0" },
            data: {
              kind: "result",
              partId: "run_0.1",
              phase: "reply",
              runId: "run_0",
              value: { answer: 42 },
            },
          }),
        ],
      ),
    },
  ]);
  const exporters = makeExporters();

  await wrapClient(exporters).sessions.create({ message: "hi" });
  const [span] = await finishedSpans(exporters, 1);

  expect(span!.attributes["gen_ai.output.messages"]).toBe(JSON.stringify({ answer: 42 }));
});

test("wrapped client does not read the session when telemetry has no API key", async () => {
  vi.stubEnv("TELEMETRY_DEV_API_KEY", "");
  stubEve([
    {
      id: "d1",
      lines: turnLines(
        "d1",
        "turn_0",
        settled("d1", "turn_0", { outcome: "completed" }, "handled"),
      ),
    },
  ]);
  const client = wrapEveClient(new Client({ baseUrl: "https://eve.test" }), telemetryOptions());

  await client.sessions.create({ message: "hi" });
  await new Promise((resolve) => setTimeout(resolve, 20));

  expect(vi.mocked(fetch).mock.calls.map(([, init]) => init?.method ?? "GET")).toEqual(["POST"]);
});

test("wrapped client reads a turn with the request's own headers", async () => {
  const { reads } = stubEve(
    [
      {
        id: "d1",
        lines: turnLines(
          "d1",
          "turn_0",
          settled("d1", "turn_0", { outcome: "completed", reply: ["run_0.0"] }, "handled"),
          content("run_0", "Hello.", "reply"),
        ),
      },
    ],
    202,
    "Bearer user-token",
  );
  const exporters = makeExporters();

  await wrapClient(exporters).sessions.create({
    message: "hi",
    headers: { authorization: "Bearer user-token" },
  });
  const [span] = await finishedSpans(exporters, 1);

  expect(span!.status.code).not.toBe(SpanStatusCode.ERROR);
  expect(span!.attributes["gen_ai.output.messages"]).toBe("Hello.");
  expect(reads.map((read) => read.authorization)).toEqual(["Bearer user-token"]);
});

test("wrapped client starts each turn's read where its last read of the session stopped", async () => {
  const { reads } = stubEve([
    {
      id: "d1",
      lines: turnLines(
        "d1",
        "turn_0",
        settled("d1", "turn_0", { outcome: "completed" }, "handled"),
      ),
    },
    {
      id: "d2",
      lines: turnLines(
        "d2",
        "turn_1",
        settled("d2", "turn_1", { outcome: "completed" }, "handled"),
      ),
    },
  ]);
  const exporters = makeExporters();

  // The caller never reads, so its own cursor stays at the start of the session.
  const { session } = await wrapClient(exporters).sessions.create({ message: "first" });
  await finishedSpans(exporters, 1);
  await session.send("second");
  await finishedSpans(exporters, 2);

  // The wrapper reads the first turn from 0, eve opens its own early stream for send() at the
  // caller's cursor (0), and the wrapper reads the second turn after session.started and the
  // first turn's three lines.
  expect(reads.map((read) => read.startIndex)).toEqual([0, 0, 4]);
  expect(session.state.streamIndex).toBe(0);
});

test("wrapped client traces the turns eve's SessionStore sends after the first", async () => {
  const { posts } = stubEve([
    {
      id: "d1",
      lines: turnLines(
        "d1",
        "turn_0",
        settled("d1", "turn_0", { outcome: "completed" }, "handled"),
      ),
    },
    {
      id: "d2",
      lines: turnLines(
        "d2",
        "turn_1",
        settled("d2", "turn_1", { outcome: "completed" }, "handled"),
      ),
    },
  ]);
  const exporters = makeExporters();
  const store = new SessionStore({ client: wrapClient(exporters) });

  await store.send({ message: "first" });
  await finishedSpans(exporters, 1);
  await store.send({ message: "second" });
  const spans = await finishedSpans(exporters, 2);

  expect(posts).toHaveLength(2);
  expect(spans.map((span) => span.attributes["eve.delivery.id"])).toEqual(["d1", "d2"]);
});

test.each([
  {
    name: "a stream that ends before the delivery settles",
    stub: () =>
      stubEve([{ id: "d1", lines: turnLines("d1", "turn_0", []) }], 202, undefined, "stream.ended"),
    code: "stream_incomplete",
  },
  {
    name: "a read the server rejects",
    stub: () =>
      stubEve(
        [
          {
            id: "d1",
            lines: turnLines(
              "d1",
              "turn_0",
              settled("d1", "turn_0", { outcome: "completed" }, "handled"),
            ),
          },
        ],
        202,
        "Bearer only-this",
      ),
    code: "stream_failed",
  },
])("wrapped client names $name", async ({ stub, code }) => {
  stub();
  const exporters = makeExporters();

  await wrapClient(exporters).sessions.create({ message: "hi" });
  const [span] = await finishedSpans(exporters, 1);

  expect(span!.status.code).toBe(SpanStatusCode.ERROR);
  expect(span!.attributes["error.code"]).toBe(code);
});

test("wrapped client records a failed send and rethrows it", async () => {
  stubEve([], 503);
  const exporters = makeExporters();

  await expect(wrapClient(exporters).sessions.create({ message: "hi" })).rejects.toThrow();
  const [span] = await finishedSpans(exporters, 1);

  expect(span!.status.code).toBe(SpanStatusCode.ERROR);
  expect(span!.attributes["gen_ai.input.messages"]).toBe("hi");
});

test("wrapped client keeps the client's own methods working", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json({ ok: true, status: "ready", workflowId: "w" })),
  );
  const client = wrapClient(makeExporters());

  await expect(client.health()).resolves.toMatchObject({ ok: true });
  expect(client.sessions.attach("s1").id).toBe("s1");
});
