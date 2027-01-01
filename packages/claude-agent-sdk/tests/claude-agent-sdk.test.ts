import type {
  createSdkMcpServer,
  Options,
  prewarm,
  query,
  SDKMessage,
  SDKUserMessage,
  startup,
} from "@anthropic-ai/claude-agent-sdk";
import { readFileSync } from "node:fs";

import { InMemorySpanExporter, type ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { flush, startActiveSpan } from "@telemetry-dev/sdk";
import { afterEach, expect, test, vi } from "vitest";

import { resetForTesting } from "../src/config.ts";
import { wrapClaudeAgentSDK } from "../src/index.ts";

type Json = Record<string, unknown>;
type Query = typeof query;
type Params = Parameters<Query>[0];

let exporter: InMemorySpanExporter;

afterEach(async () => {
  vi.unstubAllEnvs();
  await resetForTesting();
});

/**
 * A `query` that sends `script` instead of starting Claude Code. A script step is a message, or a
 * function that runs between two messages, such as a tool handler that Claude Code calls.
 */
function fakeQuery(
  script: (params: Params) => AsyncIterable<SDKMessage | (() => unknown)> | Iterable<unknown>,
) {
  const calls: Params[] = [];
  const interrupt = vi.fn(async () => undefined);
  const close = vi.fn(() => {});
  const setModel = vi.fn(async function (this: unknown, _model?: string) {});

  const fake = ((params: Params) => {
    calls.push(params);

    async function* run() {
      for await (const step of script(params) as AsyncIterable<unknown>) {
        if (typeof step === "function") await (step as () => unknown)();
        else yield step as SDKMessage;
      }
    }

    return Object.assign(run(), {
      interrupt,
      close,
      setModel,
      streamInput: vi.fn(async () => {}),
    });
  }) as unknown as Query;

  return { fake, calls, interrupt, close, setModel };
}

function wrap(fake: Query, options: Json = {}, create?: typeof createSdkMcpServer) {
  exporter = new InMemorySpanExporter();

  return wrapClaudeAgentSDK(
    { query: fake, createSdkMcpServer: create },
    {
      apiKey: "td_live_test",
      environment: "test",
      exportMode: "immediate",
      logLevel: "silent",
      fetch: async () => new Response(null, { status: 200 }),
      ...options,
    },
    { spanExporter: exporter },
  );
}

async function drain(stream: AsyncIterable<SDKMessage>): Promise<SDKMessage[]> {
  const out: SDKMessage[] = [];

  for await (const message of stream) out.push(message);

  return out;
}

async function exported(): Promise<ReadableSpan[]> {
  await flush();

  return exporter.getFinishedSpans();
}

const parentOf = (span: ReadableSpan) => span.parentSpanContext?.spanId;
const idOf = (span: ReadableSpan) => span.spanContext().spanId;

function only(spans: ReadableSpan[], name: string): ReadableSpan {
  const matches = spans.filter((span) => span.name === name);
  expect(matches.map((span) => span.name)).toEqual([name]);

  return matches[0]!;
}

const json = (span: ReadableSpan, key: string): unknown =>
  JSON.parse(span.attributes[key] as string);

// Messages as Claude Code sends them. Only the fields the tracer reads are filled in.

const SESSION = "session-1";
const SONNET = "claude-sonnet-5-5";
const HAIKU = "claude-haiku-5-5";

const init = (extra: Json = {}): SDKMessage =>
  ({
    type: "system",
    subtype: "init",
    session_id: SESSION,
    tools: ["Bash", "Agent", "mcp__docs__search"],
    mcp_servers: [],
    model: SONNET,
    ...extra,
  }) as unknown as SDKMessage;

function event(event: Json, parent: string | null = null, extra: Json = {}): SDKMessage {
  return {
    type: "stream_event",
    event,
    parent_tool_use_id: parent,
    session_id: SESSION,
    ...extra,
  } as unknown as SDKMessage;
}

/** The stream events of one model call: start, one text delta, and the final usage. */
function streamed(id: string, model: string, usage: Json, stop = "end_turn", extra: Json = {}) {
  return [
    event(
      { type: "message_start", message: { id, model, usage: { ...usage, output_tokens: 1 } } },
      null,
      extra,
    ),
    event({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "x" } }),
    event({
      type: "message_delta",
      delta: { stop_reason: stop },
      usage: { output_tokens: usage.output_tokens },
    }),
  ];
}

function assistant(id: string, model: string, content: Json[], extra: Json = {}): SDKMessage {
  return {
    type: "assistant",
    message: { id, model, role: "assistant", content, stop_reason: null },
    parent_tool_use_id: null,
    session_id: SESSION,
    ...extra,
  } as unknown as SDKMessage;
}

const text = (value: string) => ({ type: "text", text: value });
const toolUse = (id: string, name: string, input: Json) => ({ type: "tool_use", id, name, input });

function toolResult(
  id: string,
  content: string,
  extra: { isError?: boolean; parent?: string } = {},
): SDKMessage {
  return {
    type: "user",
    message: {
      role: "user",
      content: [{ type: "tool_result", tool_use_id: id, content, is_error: extra.isError }],
    },
    parent_tool_use_id: extra.parent ?? null,
    session_id: SESSION,
  } as unknown as SDKMessage;
}

const usage = (input: number, output: number, cacheRead = 0) => ({
  inputTokens: input,
  outputTokens: output,
  cacheReadInputTokens: cacheRead,
  cacheCreationInputTokens: 0,
  webSearchRequests: 0,
  costUSD: 0,
  contextWindow: 200_000,
  maxOutputTokens: 64_000,
});

function result(extra: Json = {}): SDKMessage {
  return {
    type: "result",
    subtype: "success",
    is_error: false,
    result: "done",
    num_turns: 1,
    stop_reason: "end_turn",
    total_cost_usd: 0.5,
    modelUsage: {},
    permission_denials: [],
    terminal_reason: "completed",
    session_id: SESSION,
    ...extra,
  } as unknown as SDKMessage;
}

test("one turn makes one chat span for each message ID, with its tokens from the stream", async () => {
  const { fake, calls } = fakeQuery(() => [
    init(),
    // Claude Code names the prompt by a UUID of its own, which the application never saw.
    ...streamed(
      "msg_1",
      SONNET,
      { input_tokens: 100, output_tokens: 30, cache_read_input_tokens: 50 },
      "tool_use",
      { user_message_uuids: ["cli-uuid-1"] },
    ),
    // Claude Code sends each content block of a reply as its own message.
    assistant("msg_1", SONNET, [text("Listing.")], { request_id: "req_1" }),
    assistant("msg_1", SONNET, [toolUse("tu_1", "Bash", { command: "ls" })]),
    toolResult("tu_1", "a.txt"),
    ...streamed("msg_2", SONNET, { input_tokens: 200, output_tokens: 5 }),
    assistant("msg_2", SONNET, [text("One file.")]),
    result({ modelUsage: { [SONNET]: usage(300, 35, 50) } }),
  ]);

  const sdk = wrap(fake);
  const seen = await drain(sdk.query!({ prompt: "List the files." }));
  const spans = await exported();

  // The application asked for no partial messages, so it gets none.
  expect(seen.map((message) => message.type)).toEqual([
    "system",
    "assistant",
    "assistant",
    "user",
    "assistant",
    "result",
  ]);
  expect(calls[0]!.options).toMatchObject({
    includePartialMessages: true,
    forwardSubagentText: true,
  });

  const turn = only(spans, "invoke_agent");
  const chats = spans.filter((span) => span.name === `chat ${SONNET}`);
  const tool = only(spans, "execute_tool Bash");

  expect(chats).toHaveLength(2);
  const [first, second] = chats.sort((a, b) =>
    String(a.attributes["gen_ai.response.id"]).localeCompare(
      String(b.attributes["gen_ai.response.id"]),
    ),
  );

  expect(first!.attributes).toMatchObject({
    "gen_ai.response.id": "msg_1",
    "anthropic.request.id": "req_1",
    "gen_ai.usage.input_tokens": 150,
    "gen_ai.usage.output_tokens": 30,
    "gen_ai.usage.cache_read.input_tokens": 50,
    "gen_ai.response.finish_reasons": ["tool_use"],
  });
  expect(json(first!, "gen_ai.output.messages")).toEqual([
    { role: "assistant", content: [text("Listing."), toolUse("tu_1", "Bash", { command: "ls" })] },
  ]);
  expect(json(first!, "gen_ai.tool.definitions")).toEqual([
    { type: "function", name: "Bash" },
    { type: "function", name: "Agent" },
    { type: "function", name: "mcp__docs__search" },
  ]);

  // The second call sees the conversation so far.
  expect(json(second!, "gen_ai.input.messages")).toHaveLength(3);
  expect(second!.attributes["gen_ai.usage.input_tokens"]).toBe(200);

  for (const span of [first!, second!, tool]) expect(parentOf(span)).toBe(idOf(turn));

  expect(tool.attributes).toMatchObject({ "gen_ai.tool.call.id": "tu_1" });
  expect(tool.attributes["gen_ai.tool.call.result"]).toBe("a.txt");
  expect(turn.attributes).toMatchObject({
    "gen_ai.conversation.id": SESSION,
    "claude_agent_sdk.turn.origin": "user",
    "claude_agent_sdk.result.subtype": "success",
  });
  expect(json(turn, "gen_ai.input.messages")).toEqual([
    { role: "user", content: "List the files." },
  ]);
  // The chat spans recorded every token of the result, so no usage span repeats them.
  expect(spans.filter((span) => span.attributes["claude_agent_sdk.usage_only"])).toEqual([]);
  // total_cost_usd is not a cost: ingest prices each span.
  expect(spans.some((span) => span.attributes["gen_ai.usage.cost"] !== undefined)).toBe(false);
});

test("a subagent is an agent span under its Agent tool call, and its tokens go on a usage span", async () => {
  const sub = { parent_tool_use_id: "tu_agent", agent_id: "a1", subagent_type: "reviewer" };

  const { fake } = fakeQuery(() => [
    init(),
    ...streamed("msg_1", SONNET, { input_tokens: 100, output_tokens: 20 }, "tool_use"),
    assistant("msg_1", SONNET, [
      toolUse("tu_agent", "Agent", { subagent_type: "reviewer", prompt: "Review it." }),
      toolUse("tu_bash", "Bash", { command: "date" }),
    ]),
    {
      type: "system",
      subtype: "task_started",
      task_id: "t1",
      tool_use_id: "tu_agent",
      description: "Review",
      subagent_type: "reviewer",
      prompt: "Review it.",
      session_id: SESSION,
    } as unknown as SDKMessage,
    toolResult("tu_bash", "Monday"),
    assistant("msg_s1", HAIKU, [text("Looking.")], sub),
    assistant("msg_s1", HAIKU, [toolUse("tu_read", "Read", { file_path: "a.ts" })], sub),
    toolResult("tu_read", "code", { parent: "tu_agent" }),
    assistant("msg_s2", HAIKU, [text("Looks fine.")], sub),
    toolResult("tu_agent", "Looks fine."),
    ...streamed("msg_2", SONNET, { input_tokens: 150, output_tokens: 10 }),
    assistant("msg_2", SONNET, [text("Reviewed.")]),
    result({ modelUsage: { [SONNET]: usage(250, 30), [`${HAIKU}[1m]`]: usage(900, 80) } }),
  ]);

  const sdk = wrap(fake);

  const seen = await drain(
    sdk.query!({
      prompt: "Review the change.",
      options: { agents: { reviewer: { description: "Reviews", prompt: "You review code." } } },
    }),
  );
  const spans = await exported();

  const turn = only(spans, "invoke_agent");
  const agentTool = only(spans, "execute_tool Agent");
  const bash = only(spans, "execute_tool Bash");
  const subagent = only(spans, "invoke_agent reviewer");
  const read = only(spans, "execute_tool Read");
  const subChats = spans.filter(
    (span) => span.name === `chat ${HAIKU}` && !span.attributes["claude_agent_sdk.usage_only"],
  );
  const usageSpan = spans.find((span) => span.attributes["claude_agent_sdk.usage_only"]);

  // Parallel tool calls of the main loop are siblings under the turn.
  expect(parentOf(agentTool)).toBe(idOf(turn));
  expect(parentOf(bash)).toBe(idOf(turn));
  expect(parentOf(subagent)).toBe(idOf(agentTool));
  expect(parentOf(read)).toBe(idOf(subagent));
  expect(subChats).toHaveLength(2);
  for (const chat of subChats) expect(parentOf(chat)).toBe(idOf(subagent));

  expect(subagent.attributes).toMatchObject({
    "gen_ai.agent.name": "reviewer",
    "gen_ai.agent.id": "a1",
  });
  expect(json(subagent, "gen_ai.input.messages")).toEqual([
    { role: "user", content: "Review it." },
  ]);
  expect(subChats[0]!.attributes["gen_ai.system_instructions"]).toBe("You review code.");
  // The stream has no exact tokens for subagent calls; the usage span holds them once.
  expect(subChats[0]!.attributes["gen_ai.usage.input_tokens"]).toBeUndefined();
  expect(usageSpan?.attributes).toMatchObject({
    "gen_ai.request.model": HAIKU,
    "gen_ai.usage.input_tokens": 900,
    "gen_ai.usage.output_tokens": 80,
  });
  expect(parentOf(usageSpan!)).toBe(idOf(turn));
  expect(spans.filter((span) => span.attributes["claude_agent_sdk.usage_only"])).toHaveLength(1);

  // Without forwardSubagentText the application gets only the subagent's tool blocks.
  const fromSubagent = seen.filter(
    (message) => "parent_tool_use_id" in message && message.parent_tool_use_id === "tu_agent",
  );
  expect(
    fromSubagent.map(
      (message) => (message as unknown as { message: { content: Json[] } }).message.content,
    ),
  ).toEqual([
    [toolUse("tu_read", "Read", { file_path: "a.ts" })],
    [{ type: "tool_result", tool_use_id: "tu_read", content: "code" }],
  ]);
});

test("each turn of a streamed prompt is its own span, merged messages and task notifications included", async () => {
  const sent: SDKUserMessage[] = [
    {
      type: "user",
      uuid: "u1",
      message: { role: "user", content: "Hi" },
      parent_tool_use_id: null,
    },
    {
      type: "user",
      uuid: "u2",
      message: { role: "user", content: "and bye" },
      parent_tool_use_id: null,
    },
    {
      type: "user",
      uuid: "u3",
      message: { role: "user", content: "Again" },
      parent_tool_use_id: null,
    },
  ] as unknown as SDKUserMessage[];

  const { fake } = fakeQuery(async function* (params) {
    const prompt = (params.prompt as AsyncIterable<SDKUserMessage>)[Symbol.asyncIterator]();
    yield init();
    // Claude Code reads two messages sent close together, and answers them in one turn.
    await prompt.next();
    await prompt.next();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 2 }, "end_turn", {
      user_message_uuids: ["u1", "u2"],
    });
    // The application sends its next message while the turn runs; it waits for its own turn.
    await prompt.next();
    yield assistant("m1", SONNET, [text("Hello and bye")]);
    await new Promise((resolve) => setTimeout(resolve, 20));
    yield result({ user_message_uuids: ["u1", "u2"] });
    // A background task finished, and Claude Code started a turn of its own.
    yield* streamed("m2", SONNET, { input_tokens: 12, output_tokens: 2 }, "end_turn", {
      user_message_uuids: ["notification-1"],
    });
    yield assistant("m2", SONNET, [text("The task finished.")]);
    yield result({ user_message_uuids: ["notification-1"], origin: { kind: "task-notification" } });
    yield* streamed("m3", SONNET, { input_tokens: 14, output_tokens: 2 }, "end_turn", {
      user_message_uuids: ["u3"],
    });
    yield assistant("m3", SONNET, [text("Hi again")]);
    yield result({ user_message_uuids: ["u3"] });
  });

  async function* prompt() {
    yield* sent;
  }

  const sdk = wrap(fake);
  await drain(sdk.query!({ prompt: prompt() }));
  const spans = await exported();
  const turns = spans
    .filter((span) => span.name === "invoke_agent")
    .sort((a, b) => a.startTime[0] - b.startTime[0] || a.startTime[1] - b.startTime[1]);

  expect(turns).toHaveLength(3);
  expect(turns.map((turn) => turn.attributes["claude_agent_sdk.turn.origin"])).toEqual([
    "user",
    "task-notification",
    "user",
  ]);
  const ms = ([seconds, nanos]: [number, number]) => seconds * 1000 + nanos / 1e6;

  for (const [index, turn] of turns.entries()) {
    if (index > 0) expect(ms(turn.startTime)).toBeGreaterThanOrEqual(ms(turns[index - 1]!.endTime));
  }
  expect(json(turns[0]!, "gen_ai.input.messages")).toEqual([
    { role: "user", content: "Hi" },
    { role: "user", content: "and bye" },
  ]);
  expect(turns[1]!.attributes["gen_ai.input.messages"]).toBeUndefined();
  expect(json(turns[2]!, "gen_ai.input.messages")).toEqual([{ role: "user", content: "Again" }]);
  expect(new Set(turns.map((turn) => turn.attributes["gen_ai.conversation.id"]))).toEqual(
    new Set([SESSION]),
  );
  // The turns of one session share its trace.
  expect(new Set(turns.map((turn) => turn.spanContext().traceId)).size).toBe(1);
});

test("usage spans count the growth of the running totals, apart from resumed spend and crashes", async () => {
  const turn = (id: string, totals: Json, extra: Json = {}) => [
    ...streamed(id, SONNET, { input_tokens: 10, output_tokens: 1 }),
    assistant(id, SONNET, [text("ok")]),
    result({ modelUsage: totals, ...extra }),
  ];

  const { fake } = fakeQuery(() => [
    init(),
    // The first total of a resumed session holds the spend of the earlier session.
    ...turn("m1", { [SONNET]: usage(5_010, 501), [HAIKU]: usage(700, 70) }),
    // A crash before the first model call reports zero usage.
    result({
      is_error: true,
      subtype: "error_during_execution",
      errors: ["crash"],
      modelUsage: {},
    }),
    ...turn("m2", { [SONNET]: usage(5_020, 502), [HAIKU]: usage(1_000, 100) }),
  ]);

  const sdk = wrap(fake);
  await drain(sdk.query!({ prompt: "Go on.", options: { resume: SESSION } }));
  const spans = await exported();
  const usageSpans = spans.filter((span) => span.attributes["claude_agent_sdk.usage_only"]);

  // Only the growth of the last turn: Haiku's 300 and 30 tokens; Sonnet's chat span has the rest.
  expect(usageSpans.map((span) => span.attributes)).toMatchObject([
    {
      "gen_ai.request.model": HAIKU,
      "gen_ai.usage.input_tokens": 300,
      "gen_ai.usage.output_tokens": 30,
    },
  ]);
});

test("a denied tool call is a decision, not a failure, and a failed tool call is an error", async () => {
  const { fake } = fakeQuery(() => [
    init(),
    ...streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use"),
    assistant("m1", SONNET, [
      toolUse("tu_rm", "Bash", { command: "rm -rf /" }),
      toolUse("tu_cat", "Bash", { command: "cat missing" }),
      toolUse("tu_web", "WebFetch", { url: "https://example.com" }),
      toolUse("tu_env", "Read", { file_path: ".env" }),
    ]),
    {
      type: "system",
      subtype: "permission_denied",
      tool_name: "Bash",
      tool_use_id: "tu_rm",
      decision_reason_type: "rule",
      decision_reason: "Bash(rm:*) is denied",
      message: "Permission denied",
      session_id: SESSION,
    } as unknown as SDKMessage,
    toolResult("tu_rm", "Permission denied", { isError: true }),
    toolResult("tu_cat", "No such file", { isError: true }),
    toolResult("tu_web", "<html>"),
    // A path deny rule sends no permission_denied: only the result lists the denial.
    toolResult("tu_env", "Permission to read .env has been denied.", { isError: true }),
    result({
      permission_denials: [
        { tool_name: "Bash", tool_use_id: "tu_rm", tool_input: {} },
        { tool_name: "Read", tool_use_id: "tu_env", tool_input: {} },
      ],
    }),
  ]);

  const sdk = wrap(fake);
  await drain(sdk.query!({ prompt: "Clean up." }));
  const spans = await exported();
  const byId = (id: string) => spans.find((span) => span.attributes["gen_ai.tool.call.id"] === id)!;

  expect(byId("tu_rm").status.code).not.toBe(2);
  expect(byId("tu_rm").attributes).toMatchObject({
    "claude_agent_sdk.permission.decision": "deny",
    "claude_agent_sdk.permission.source": "rule",
    "claude_agent_sdk.permission.reason": "Bash(rm:*) is denied",
  });
  expect(byId("tu_cat").status.code).toBe(2);
  expect(byId("tu_cat").attributes["error.type"]).toBe("tool_error");
  expect(byId("tu_cat").attributes["claude_agent_sdk.permission.decision"]).toBeUndefined();
  expect(byId("tu_env").status.code).not.toBe(2);
  expect(byId("tu_env").attributes["claude_agent_sdk.permission.decision"]).toBe("deny");
  expect(only(spans, "invoke_agent").attributes["claude_agent_sdk.permission_denials"]).toBe(2);
  expect(spans.filter((span) => span.name.startsWith("execute_tool"))).toHaveLength(4);
});

test("canUseTool decisions go on the tool span with who made them", async () => {
  let options: Options | undefined;

  const { fake } = fakeQuery(async function* (params) {
    options = params.options;
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use");
    yield assistant("m1", SONNET, [toolUse("tu_1", "Bash", { command: "deploy" })]);
    yield () =>
      options!.canUseTool!(
        "Bash",
        { command: "deploy" },
        {
          signal: new AbortController().signal,
          toolUseID: "tu_1",
          requestId: "r1",
        },
      );
    yield toolResult("tu_1", "No, not today", { isError: true });
    yield result();
  });

  const sdk = wrap(fake);

  await drain(
    sdk.query!({
      prompt: "Deploy.",
      options: {
        canUseTool: async () => ({
          behavior: "deny",
          message: "No, not today",
          decisionClassification: "user_reject",
        }),
      },
    }),
  );
  const tool = only(await exported(), "execute_tool Bash");

  expect(tool.status.code).not.toBe(2);
  expect(tool.attributes).toMatchObject({
    "claude_agent_sdk.permission.decision": "deny",
    "claude_agent_sdk.permission.source": "user_reject",
    "claude_agent_sdk.permission.reason": "No, not today",
  });
});

test("error_max_turns fails the turn, and an interrupt cancels it", async () => {
  const { fake } = fakeQuery(() => [
    init(),
    ...streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use"),
    assistant("m1", SONNET, [toolUse("tu_1", "Bash", { command: "ls" })]),
    toolResult("tu_1", "a"),
    result({
      subtype: "error_max_turns",
      is_error: true,
      errors: ["Reached maximum number of turns (1)"],
      terminal_reason: "max_turns",
    }),
    ...streamed("m2", SONNET, { input_tokens: 10, output_tokens: 1 }),
    assistant("m2", SONNET, [text("Partial")], { aborted: true }),
    result({
      subtype: "error_during_execution",
      is_error: true,
      errors: ["Request was aborted"],
      terminal_reason: "aborted_streaming",
    }),
  ]);

  const sdk = wrap(fake);
  await drain(sdk.query!({ prompt: "Go." }));
  const turns = (await exported()).filter((span) => span.name === "invoke_agent");
  const failed = turns.find(
    (turn) => turn.attributes["claude_agent_sdk.terminal_reason"] === "max_turns",
  )!;
  const cancelled = turns.find(
    (turn) => turn.attributes["claude_agent_sdk.terminal_reason"] === "aborted_streaming",
  )!;

  expect(failed.status.code).toBe(2);
  expect(failed.attributes["error.type"]).toBe("error_max_turns");
  expect(cancelled.status.code).not.toBe(2);
  expect(cancelled.attributes["claude_agent_sdk.turn.cancelled"]).toBe(true);
});

test("a run that fails before the first model call fails its turn with the API error", async () => {
  const { fake } = fakeQuery(() => [
    init(),
    assistant("synthetic-1", "<synthetic>", [text("Not logged in · Please run /login")], {
      error: "authentication_failed",
    }),
    result({ is_error: true, result: "Not logged in · Please run /login", modelUsage: {} }),
  ]);

  const sdk = wrap(fake);
  await drain(sdk.query!({ prompt: "Hi" }));
  const spans = await exported();
  const turn = only(spans, "invoke_agent");

  expect(spans.map((span) => span.name)).toEqual(["invoke_agent"]);
  expect(turn.status.code).toBe(2);
  expect(turn.attributes["error.type"]).toBe("authentication_failed");
});

test("Claude Code gets no telemetry.dev key and no second trace export to telemetry.dev", async () => {
  vi.stubEnv("TELEMETRY_DEV_BASE_URL", "https://api.telemetry.dev");
  vi.stubEnv("TELEMETRY_DEV_API_KEY", "td_live_secret");
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  const { fake, calls } = fakeQuery(() => [init(), result()]);
  const sdk = wrap(fake, { logLevel: "warn" });

  await drain(sdk.query!({ prompt: "Hi" }));

  await drain(
    sdk.query!({
      prompt: "Hi",
      options: {
        env: {
          PATH: "/bin",
          TELEMETRY_DEV_API_KEY: "td_live_secret",
          CLAUDE_CODE_ENABLE_TELEMETRY: "1",
          OTEL_TRACES_EXPORTER: "otlp,console",
          OTEL_EXPORTER_OTLP_ENDPOINT: "https://api.telemetry.dev",
        },
      },
    }),
  );
  await drain(
    sdk.query!({
      prompt: "Hi",
      options: {
        env: {
          CLAUDE_CODE_ENABLE_TELEMETRY: "1",
          OTEL_TRACES_EXPORTER: "otlp",
          OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: " ",
          OTEL_EXPORTER_OTLP_ENDPOINT: "https://api.telemetry.dev",
        },
      },
    }),
  );

  await drain(
    sdk.query!({
      prompt: "Hi",
      options: {
        env: {
          CLAUDE_CODE_ENABLE_TELEMETRY: "1",
          OTEL_TRACES_EXPORTER: "otlp",
          OTEL_EXPORTER_OTLP_ENDPOINT: "https://otel.telemetry.devops.example.com",
        },
      },
    }),
  );

  const [inherited, explicit, onlyOtlp, elsewhere] = calls.map((call) => call.options!.env!);

  // A collector whose name only contains telemetry.dev keeps Claude Code's traces.
  expect(elsewhere.OTEL_TRACES_EXPORTER).toBe("otlp");

  expect(inherited.TELEMETRY_DEV_API_KEY).toBeUndefined();
  expect(inherited.PATH).toBe(process.env.PATH);
  expect(explicit).toEqual({
    PATH: "/bin",
    CLAUDE_CODE_ENABLE_TELEMETRY: "1",
    OTEL_TRACES_EXPORTER: "console",
    OTEL_EXPORTER_OTLP_ENDPOINT: "https://api.telemetry.dev",
  });
  expect(onlyOtlp.OTEL_TRACES_EXPORTER).toBe("none");
  for (const [general, traces, expected] of [
    ["https://api.telemetry.dev", "https://collector.example.com", "otlp"],
    ["https://collector.example.com", "https://api.telemetry.dev", "none"],
  ] as const) {
    await drain(
      sdk.query!({
        prompt: "Hi",
        options: {
          env: {
            CLAUDE_CODE_ENABLE_TELEMETRY: "1",
            OTEL_TRACES_EXPORTER: "otlp",
            OTEL_EXPORTER_OTLP_ENDPOINT: general,
            OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: traces,
          },
        },
      }),
    );
    expect(calls.at(-1)?.options?.env?.OTEL_TRACES_EXPORTER).toBe(expected);
  }
  expect(
    warn.mock.calls.filter((args) => String(args.join(" ")).includes("removed otlp")),
  ).toHaveLength(1);
});

test("an empty baseUrl still finds a second trace export to the base URL of the env", async () => {
  vi.stubEnv("TELEMETRY_DEV_BASE_URL", "https://ingest.example.com");
  const { fake, calls } = fakeQuery(() => [init(), result()]);
  const sdk = wrap(fake, { baseUrl: "" });

  await drain(
    sdk.query!({
      prompt: "Hi",
      options: {
        env: {
          CLAUDE_CODE_ENABLE_TELEMETRY: "1",
          OTEL_TRACES_EXPORTER: "otlp",
          OTEL_EXPORTER_OTLP_ENDPOINT: "https://ingest.example.com",
        },
      },
    }),
  );

  expect(calls[0]!.options!.env!.OTEL_TRACES_EXPORTER).toBe("none");
});

test("spans end when the application stops early or the query throws", async () => {
  const { fake, calls } = fakeQuery(async function* () {
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use");
    yield assistant("m1", SONNET, [toolUse("tu_1", "Bash", { command: "sleep 9" })]);

    if (calls.length > 1) throw new Error("Claude Code exited with code 1");
    yield toolResult("tu_1", "never");
  });

  const sdk = wrap(fake);

  for await (const message of sdk.query!({ prompt: "Wait." })) {
    if (message.type === "assistant") break;
  }

  await expect(drain(sdk.query!({ prompt: "Wait." }))).rejects.toThrow("exited with code 1");
  const spans = await exported();
  const turns = spans.filter((span) => span.name === "invoke_agent");

  expect(spans.filter((span) => span.name === "execute_tool Bash")).toHaveLength(2);
  expect(turns).toHaveLength(2);
  expect(turns.map((turn) => turn.status.code).sort((a, b) => a - b)).toEqual([0, 2]);
  // The turn the application stopped reading is cancelled; the crashed one failed.
  expect(
    turns.map((turn) => [turn.status.code, turn.attributes["claude_agent_sdk.turn.cancelled"]]),
  ).toEqual(
    expect.arrayContaining([
      [0, true],
      [2, undefined],
    ]),
  );
});

test("Query methods reach the SDK's query", async () => {
  const { fake, interrupt, setModel } = fakeQuery(() => [init(), result()]);
  const sdk = wrap(fake);
  const run = sdk.query!({ prompt: "Hi" });

  await run.interrupt();
  await run.setModel(HAIKU);
  await drain(run);

  expect(interrupt).toHaveBeenCalledOnce();
  expect(setModel).toHaveBeenCalledWith(HAIKU);
  // The SDK's own query, not the wrapper, is `this`.
  expect(setModel.mock.contexts[0]).toHaveProperty("next");
  expect(setModel.mock.contexts[0]).not.toBe(run);
});

test("throw() while a read is pending fails the turn with the application's error", async () => {
  let release = () => {};

  const { fake } = fakeQuery(async function* () {
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 });
    await new Promise<void>((resolve) => (release = resolve));
  });
  const run = wrap(fake).query!({ prompt: "Hi" });

  await run.next();
  const pending = run.next();
  await new Promise((resolve) => setTimeout(resolve, 10));
  const thrown = run.throw(new TypeError("stop")).catch(() => {});
  // The SDK's return() settles the pending read as done.
  release();
  await Promise.all([thrown, pending.catch(() => {})]);
  const turn = only(await exported(), "invoke_agent");

  expect(turn.status.code).toBe(2);
  expect(turn.attributes["error.type"]).toBe("TypeError");
});

test("without an API key the query runs unchanged and nothing is sent", async () => {
  vi.stubEnv("TELEMETRY_DEV_API_KEY", "");
  const { fake, calls } = fakeQuery(() => [init(), ...streamed("m1", SONNET, {}), result()]);
  const sdk = wrap(fake, { apiKey: undefined });
  const options = { model: SONNET };
  const seen = await drain(sdk.query!({ prompt: "Hi", options }));

  // The query is untraced, but the agent still cannot read the key variable.
  expect(calls[0]!.options).toMatchObject(options);
  expect(calls[0]!.options!.env!.TELEMETRY_DEV_API_KEY).toBeUndefined();
  expect(calls[0]!.options!.includePartialMessages).toBeUndefined();
  expect(seen.filter((message) => message.type === "stream_event")).toHaveLength(3);
  expect(await exported()).toEqual([]);
});

test("a span made in a tool() handler is a child of the span of its tool call", async () => {
  let tools: { handler: (args: never, extra: unknown) => unknown }[] = [];

  const create = ((options: { tools: typeof tools }) => {
    tools = options.tools;

    return { type: "sdk", name: "docs", instance: {} };
  }) as unknown as typeof createSdkMcpServer;

  const { fake } = fakeQuery(() => [
    init(),
    ...streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use"),
    assistant("m1", SONNET, [toolUse("tu_1", "mcp__docs__search", { q: "otel" })]),
    () => tools[0]!.handler({} as never, { _meta: { "claudecode/toolUseId": "tu_1" } }),
    toolResult("tu_1", "found"),
    result(),
  ]);

  const sdk = wrap(fake, {}, create);

  sdk.createSdkMcpServer!({
    name: "docs",
    tools: [
      {
        name: "search",
        description: "Search the docs",
        inputSchema: {},
        annotations: { readOnlyHint: true },
        handler: async () => {
          startActiveSpan("search index", () => {});

          return { content: [] };
        },
      },
    ],
  });

  await drain(sdk.query!({ prompt: "Find otel." }));
  const spans = await exported();
  const tool = only(spans, "execute_tool mcp__docs__search");

  expect(parentOf(only(spans, "search index"))).toBe(idOf(tool));
  expect(tool.attributes["claude_agent_sdk.mcp_server"]).toBe("docs");
  expect(json(only(spans, `chat ${SONNET}`), "gen_ai.tool.definitions")).toContainEqual({
    type: "function",
    name: "mcp__docs__search",
    description: "Search the docs",
    annotations: { readOnlyHint: true },
  });
});

// Streams recorded from Claude Code 2.1.352 with @anthropic-ai/claude-agent-sdk 0.3.352, with
// local paths replaced.
function recorded(name: string): SDKMessage[] {
  return readFileSync(new URL(`fixtures/${name}.jsonl`, import.meta.url), "utf8")
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as SDKMessage);
}

const usageOnly = (span: ReadableSpan) => span.attributes["claude_agent_sdk.usage_only"] === true;

test("recorded: a built-in tool call, and a side request that only modelUsage counts", async () => {
  const { fake } = fakeQuery(() => recorded("builtin"));
  const seen = await drain(
    wrap(fake).query!({ prompt: "Run `echo hi` with Bash, then say done." }),
  );
  const spans = await exported();
  const turn = only(spans, "invoke_agent");
  const chats = spans.filter((span) => span.name === `chat ${HAIKU}` && !usageOnly(span));
  const usageSpans = spans.filter(usageOnly);

  expect(seen.some((message) => message.type === "stream_event")).toBe(false);
  expect(only(spans, "execute_tool Bash").attributes["gen_ai.tool.call.result"]).toBe("hi");
  // From the message_start and message_delta events of each call.
  expect(
    chats.map((chat) => [
      chat.attributes["gen_ai.usage.input_tokens"],
      chat.attributes["gen_ai.usage.output_tokens"],
    ]),
  ).toEqual([
    [2 + 15_714, 74],
    [2 + 531 + 15_714, 3],
  ]);
  // modelUsage is 6 input, 96 output, 15,714 cache read, and 17,593 cache creation tokens; the
  // two calls hold 4, 77, 15,714, and 16,245 of them.
  expect(usageSpans.map((span) => span.attributes)).toMatchObject([
    {
      "gen_ai.usage.input_tokens": 2 + 1_348,
      "gen_ai.usage.output_tokens": 19,
      "gen_ai.usage.cache_creation.input_tokens": 1_348,
    },
  ]);
  expect(json(turn, "gen_ai.input.messages")).toEqual([
    { role: "user", content: "Run `echo hi` with Bash, then say done." },
  ]);
});

test("recorded: a foreground subagent, with its forwarded text kept from the application", async () => {
  const messages = recorded("subagent");
  const { fake } = fakeQuery(() => messages);
  const seen = await drain(wrap(fake).query!({ prompt: "Review it." }));
  const spans = await exported();
  const agentTool = only(spans, "execute_tool Agent");
  const subagent = only(spans, "invoke_agent reviewer");
  const subChats = spans.filter(
    (span) => parentOf(span) === idOf(subagent) && span.name.startsWith("chat "),
  );

  expect(parentOf(subagent)).toBe(idOf(agentTool));
  expect(subChats).toHaveLength(1);
  expect(subChats[0]!.attributes["gen_ai.usage.input_tokens"]).toBeUndefined();
  expect(spans.filter(usageOnly)).toHaveLength(1);
  // The application did not ask for forwardSubagentText: it gets the subagent's prompt, which the
  // SDK sends by default, but not the text and thinking of its reply.
  expect(seen).toEqual(
    messages.filter(
      (message) =>
        message.type !== "stream_event" &&
        !(message.type === "assistant" && message.parent_tool_use_id !== null),
    ),
  );
});

test("recorded: a background subagent ends after its turn, and the turn its result starts", async () => {
  const messages = recorded("subagent-background");
  const uuid = messages.find((message) => message.type === "result")!.user_message_uuids![0]!;

  const { fake } = fakeQuery(async function* (params) {
    // Claude Code reads the prompt before it answers.
    for await (const _ of params.prompt as AsyncIterable<SDKUserMessage>) break;
    yield* messages;
  });

  async function* prompt() {
    yield {
      type: "user",
      uuid,
      message: { role: "user", content: "Start the reviewer in the background." },
      parent_tool_use_id: null,
    } as unknown as SDKUserMessage;
  }

  await drain(wrap(fake).query!({ prompt: prompt() }));
  const spans = await exported();
  const turns = spans.filter((span) => span.name === "invoke_agent");
  const subagent = only(spans, "invoke_agent reviewer");

  // No turn opens for the subagent's reply, which arrives after the first result.
  expect(
    turns
      .map((turn) => String(turn.attributes["claude_agent_sdk.turn.origin"]))
      .sort((a, b) => a.localeCompare(b)),
  ).toEqual(["task-notification", "user"]);
  expect(parentOf(subagent)).toBe(idOf(only(spans, "execute_tool Agent")));
  // It ends with the summary of its task_notification.
  expect(subagent.attributes["gen_ai.output.messages"]).toContain("the cat");
});

test("recorded: a call that a permission rule denied", async () => {
  const { fake } = fakeQuery(() => recorded("rule-denied"));
  await drain(wrap(fake).query!({ prompt: "Run `rm -rf ./nothing` with Bash." }));
  const tool = only(await exported(), "execute_tool Bash");

  expect(tool.status.code).not.toBe(2);
  expect(tool.attributes).toMatchObject({
    "claude_agent_sdk.permission.decision": "deny",
    "claude_agent_sdk.permission.source": "subcommandResults",
  });
});

test("an interrupt that ends the stream without a result cancels the turn", async () => {
  let interrupted = false;

  const { fake, interrupt } = fakeQuery(async function* () {
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 });

    // As recorded: the SDK throws an error result instead of sending one.
    if (interrupted) throw new Error("Claude Code returned an error result: [ede_diagnostic]");
  });
  interrupt.mockImplementation(async () => {
    interrupted = true;

    return undefined;
  });

  const run = wrap(fake).query!({ prompt: "Write a story." });
  await run.next();
  await run.interrupt();
  await expect(drain(run)).rejects.toThrow("error result");
  const turn = only(await exported(), "invoke_agent");

  expect(turn.status.code).not.toBe(2);
  expect(turn.attributes["claude_agent_sdk.turn.cancelled"]).toBe(true);
});

test("an abort through the query's abortController cancels the turn", async () => {
  const abortController = new AbortController();

  const { fake } = fakeQuery(async function* () {
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 });
    abortController.abort();
    // The SDK's AbortError keeps the name "Error".
    throw new Error("Claude Code process aborted by user");
  });

  await expect(
    drain(wrap(fake).query!({ prompt: "Write a story.", options: { abortController } })),
  ).rejects.toThrow("aborted by user");
  const turn = only(await exported(), "invoke_agent");

  expect(turn.status.code).not.toBe(2);
  expect(turn.attributes["claude_agent_sdk.turn.cancelled"]).toBe(true);
});

test("a turn starts when its prompt is sent, before Claude Code answers", async () => {
  const { fake } = fakeQuery(async function* () {
    // Claude Code starting up.
    await new Promise((resolve) => setTimeout(resolve, 60));
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 });
    yield assistant("m1", SONNET, [text("Hi")]);
    yield result();
  });

  await drain(wrap(fake).query!({ prompt: "Hi" }));
  const spans = await exported();
  const ms = (span: ReadableSpan) => span.startTime[0] * 1000 + span.startTime[1] / 1e6;

  expect(ms(only(spans, `chat ${SONNET}`)) - ms(only(spans, "invoke_agent"))).toBeGreaterThan(50);
});

test("model calls after a compaction get only the messages since as input", async () => {
  const { fake } = fakeQuery(async function* (params) {
    const prompt = (params.prompt as AsyncIterable<SDKUserMessage>)[Symbol.asyncIterator]();
    yield init();
    await prompt.next();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["u1"],
    });
    yield assistant("m1", SONNET, [text("Long answer")]);
    yield result({ user_message_uuids: ["u1"] });
    yield {
      type: "system",
      subtype: "compact_boundary",
      compact_metadata: { trigger: "manual", pre_tokens: 100 },
      session_id: SESSION,
    } as unknown as SDKMessage;
    await prompt.next();
    yield* streamed("m2", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["u2"],
    });
    yield assistant("m2", SONNET, [text("Short answer")]);
    yield result({ user_message_uuids: ["u2"] });
  });

  async function* prompt() {
    for (const [uuid, content] of [
      ["u1", "First"],
      ["u2", "Second"],
    ]) {
      yield {
        type: "user",
        uuid,
        message: { role: "user", content },
        parent_tool_use_id: null,
      } as unknown as SDKUserMessage;
    }
  }

  await drain(wrap(fake).query!({ prompt: prompt() }));
  const chats = (await exported()).filter((span) => span.name === `chat ${SONNET}`);
  const second = chats.find((span) => span.attributes["gen_ai.response.id"] === "m2")!;

  expect(json(second, "gen_ai.input.messages")).toEqual([{ role: "user", content: "Second" }]);
});

test("a tool result before the last stream events keeps one chat span with all its tokens", async () => {
  const { fake } = fakeQuery(() => [
    init(),
    event({
      type: "message_start",
      message: { id: "m1", model: SONNET, usage: { input_tokens: 100, output_tokens: 1 } },
    }),
    assistant("m1", SONNET, [toolUse("t1", "Bash", { command: "rm -rf /" })]),
    // A denied call is answered before the model finishes the message.
    toolResult("t1", "Permission denied", { isError: true }),
    assistant("m1", SONNET, [toolUse("t2", "Bash", { command: "ls" })]),
    event({
      type: "message_delta",
      delta: { stop_reason: "tool_use" },
      usage: { output_tokens: 50 },
    }),
    event({ type: "message_stop" }),
    toolResult("t2", "a"),
    result({ modelUsage: { [SONNET]: usage(100, 50) } }),
  ]);

  await drain(wrap(fake).query!({ prompt: "Clean up." }));
  const spans = await exported();
  const chats = spans.filter((span) => span.name === `chat ${SONNET}`);

  expect(chats.map((chat) => chat.attributes)).toMatchObject([
    {
      "gen_ai.response.id": "m1",
      "gen_ai.usage.input_tokens": 100,
      "gen_ai.usage.output_tokens": 50,
      "gen_ai.response.finish_reasons": ["tool_use"],
    },
  ]);
  expect(json(chats[0]!, "gen_ai.output.messages")).toEqual([
    {
      role: "assistant",
      content: [
        toolUse("t1", "Bash", { command: "rm -rf /" }),
        toolUse("t2", "Bash", { command: "ls" }),
      ],
    },
  ]);
  expect(spans.filter(usageOnly)).toEqual([]);
});

test("a model reported under its name and with a context tag counts each token once", async () => {
  const OPUS = "claude-opus-5-5";
  const { fake } = fakeQuery(() => [
    init(),
    ...streamed("m1", OPUS, { input_tokens: 100, output_tokens: 10 }),
    assistant("m1", OPUS, [text("ok")]),
    // The main loop ran with 1M context, and a subagent ran the same model without it.
    result({ modelUsage: { [`${OPUS}[1m]`]: usage(100, 10), [OPUS]: usage(300, 30) } }),
  ]);

  await drain(wrap(fake).query!({ prompt: "Go." }));
  const usageSpans = (await exported()).filter(usageOnly);

  expect(usageSpans.map((span) => span.attributes)).toMatchObject([
    {
      "gen_ai.request.model": OPUS,
      "gen_ai.usage.input_tokens": 300,
      "gen_ai.usage.output_tokens": 30,
    },
  ]);
});

test("a retry before a turn's first call keeps the turn's input", async () => {
  const sent = {
    type: "user",
    uuid: "u1",
    message: { role: "user", content: "Hi" },
    parent_tool_use_id: null,
  };
  const { fake } = fakeQuery(async function* (params) {
    for await (const _ of params.prompt as AsyncIterable<SDKUserMessage>) break;
    yield init();
    yield {
      type: "system",
      subtype: "api_retry",
      attempt: 1,
      max_retries: 10,
      retry_delay_ms: 500,
      error_status: 529,
      error: "overloaded",
      session_id: SESSION,
    } as unknown as SDKMessage;
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["u1"],
    });
    yield assistant("m1", SONNET, [text("Hello")]);
    yield result({ user_message_uuids: ["u1"] });
  });

  async function* prompt() {
    yield sent as unknown as SDKUserMessage;
  }

  await drain(wrap(fake).query!({ prompt: prompt() }));
  const spans = await exported();

  expect(json(only(spans, "invoke_agent"), "gen_ai.input.messages")).toEqual([
    { role: "user", content: "Hi" },
  ]);
  expect(only(spans, `chat ${SONNET}`).attributes["http.request.resend_count"]).toBe(1);
});

test("return() stops a query whose next() is still waiting", async () => {
  let release: () => void = () => {};
  const returned = vi.fn();

  const fake = (() => {
    const gate = new Promise<void>((resolve) => (release = resolve));

    async function* run() {
      yield init();
      await gate;
    }

    const generator = run();

    return Object.assign(generator, {
      interrupt: vi.fn(),
      return: async () => {
        returned();
        release();

        return { done: true, value: undefined };
      },
    });
  }) as unknown as Query;

  const run = wrap(fake).query!({ prompt: "Wait." });
  await run.next();
  const pending = run.next();
  await run.return();

  expect(returned).toHaveBeenCalledOnce();
  await expect(pending).resolves.toMatchObject({ done: true });
});

test("a crash after an interrupted turn is a failure", async () => {
  const { fake, interrupt } = fakeQuery(async function* () {
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 });
    yield assistant("m1", SONNET, [text("Partial")], { aborted: true });
    yield result({
      subtype: "error_during_execution",
      is_error: true,
      errors: ["aborted"],
      terminal_reason: "aborted_streaming",
    });
    yield* streamed("m2", SONNET, { input_tokens: 10, output_tokens: 1 });
    throw new Error("Claude Code exited with code 1");
  });

  const run = wrap(fake).query!({ prompt: "Go." });
  await run.next();
  await run.interrupt();
  await expect(drain(run)).rejects.toThrow("code 1");
  expect(interrupt).toHaveBeenCalledOnce();
  const turns = (await exported()).filter((span) => span.name === "invoke_agent");

  expect(turns.map((turn) => turn.status.code).sort((a, b) => a - b)).toEqual([0, 2]);
});

test("a tool() handler that runs before the application reads its tool call still nests", async () => {
  let tools: { handler: (args: never, extra: unknown) => Promise<unknown> }[] = [];
  const create = ((options: { tools: typeof tools }) => {
    tools = options.tools;

    return { type: "sdk", name: "my.docs", instance: {} };
  }) as unknown as typeof createSdkMcpServer;
  let handled: Promise<unknown> | undefined;

  const { fake } = fakeQuery(() => [
    init({ tools: ["mcp__my_docs__search"] }),
    ...streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use"),
    // Claude Code calls the handler while the assistant message waits for the application.
    () => {
      handled = tools[0]!.handler({} as never, { _meta: { "claudecode/toolUseId": "tu_1" } });
    },
    // The application is busy with earlier messages for a moment.
    () => new Promise((resolve) => setTimeout(resolve, 100)),
    assistant("m1", SONNET, [toolUse("tu_1", "mcp__my_docs__search", { q: "otel" })]),
    () => handled,
    toolResult("tu_1", "found"),
    result(),
  ]);

  const sdk = wrap(fake, {}, create);
  sdk.createSdkMcpServer!({
    name: "my.docs",
    tools: [
      {
        name: "search",
        description: "Search the docs",
        inputSchema: {},
        handler: async () => {
          startActiveSpan("search index", () => {});

          return { content: [] };
        },
      },
    ],
  });

  // Fake timers: the handler's 250 ms wait and the application's 100 ms delay run in order.
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const done = drain(sdk.query!({ prompt: "Find otel." }));
  await vi.advanceTimersByTimeAsync(100);
  await vi.runAllTimersAsync();
  vi.useRealTimers();
  await done;
  const spans = await exported();

  expect(parentOf(only(spans, "search index"))).toBe(
    idOf(only(spans, "execute_tool mcp__my_docs__search")),
  );
  // Claude Code names the tool after the server name with "." replaced.
  expect(json(only(spans, `chat ${SONNET}`), "gen_ai.tool.definitions")).toContainEqual(
    expect.objectContaining({ name: "mcp__my_docs__search", description: "Search the docs" }),
  );
});

test("recorded: a background subagent's reply after the turn's result opens no turn", async () => {
  const messages = recorded("subagent-background");
  const uuid = messages.find((message) => message.type === "result")!.user_message_uuids![0]!;
  const fromSubagent = (message: SDKMessage) =>
    (message.type === "assistant" && message.parent_tool_use_id !== null) ||
    (message.type === "system" && ["task_updated", "task_notification"].includes(message.subtype));
  const firstResult = messages.findIndex((message) => message.type === "result");
  // Move the subagent's reply and its notification after the first result.
  const reordered = [
    ...messages.slice(0, firstResult + 1).filter((message) => !fromSubagent(message)),
    ...messages.slice(0, firstResult + 1).filter(fromSubagent),
    ...messages.slice(firstResult + 1),
  ];
  const notified = reordered.findIndex(
    (message) => message.type === "system" && message.subtype === "task_notification",
  );
  let nextTurnAt = 0;

  const { fake } = fakeQuery(async function* (params) {
    for await (const _ of params.prompt as AsyncIterable<SDKUserMessage>) break;
    yield* reordered.slice(0, notified + 1);
    // Claude Code starts the turn that answers the notification a moment later.
    await new Promise((resolve) => setTimeout(resolve, 30));
    nextTurnAt = Date.now();
    yield* reordered.slice(notified + 1);
  });

  async function* prompt() {
    yield {
      type: "user",
      uuid,
      message: { role: "user", content: "Start it." },
      parent_tool_use_id: null,
    } as unknown as SDKUserMessage;
  }

  await drain(wrap(fake).query!({ prompt: prompt() }));
  const spans = await exported();
  const turns = spans.filter((span) => span.name === "invoke_agent");
  const subagent = only(spans, "invoke_agent reviewer");

  const notification = turns.find(
    (turn) => turn.attributes["claude_agent_sdk.turn.origin"] === "task-notification",
  )!;

  expect(turns).toHaveLength(2);
  // The subagent's reply did not start the next turn early.
  expect(notification.startTime[0] * 1000 + notification.startTime[1] / 1e6).toBeGreaterThanOrEqual(
    nextTurnAt,
  );
  expect(parentOf(subagent)).toBe(idOf(only(spans, "execute_tool Agent")));
  expect(subagent.attributes["gen_ai.output.messages"]).toContain("the cat");
});

test("a message without a UUID that waits during a task-notification turn stays with the next turn", async () => {
  const { fake } = fakeQuery(async function* (params) {
    const prompt = (params.prompt as AsyncIterable<SDKUserMessage>)[Symbol.asyncIterator]();
    yield init();
    await prompt.next();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["cli-1"],
    });
    yield assistant("m1", SONNET, [text("Hi")]);
    yield result({ user_message_uuids: ["cli-1"] });
    // The application sent its next message while a background task finished.
    await prompt.next();
    yield* streamed("m2", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["notification-1"],
    });
    yield assistant("m2", SONNET, [text("The task finished.")]);
    yield result({ user_message_uuids: ["notification-1"], origin: { kind: "task-notification" } });
    yield* streamed("m3", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["cli-2"],
    });
    yield assistant("m3", SONNET, [text("Again")]);
    yield result({ user_message_uuids: ["cli-2"] });
  });

  async function* prompt() {
    yield {
      type: "user",
      message: { role: "user", content: "Hi" },
      parent_tool_use_id: null,
    } as unknown as SDKUserMessage;
    yield {
      type: "user",
      message: { role: "user", content: "Again" },
      parent_tool_use_id: null,
    } as unknown as SDKUserMessage;
  }

  await drain(wrap(fake).query!({ prompt: prompt() }));
  const turns = (await exported())
    .filter((span) => span.name === "invoke_agent")
    .sort((a, b) => a.startTime[0] - b.startTime[0] || a.startTime[1] - b.startTime[1]);

  expect(turns.map((turn) => turn.attributes["claude_agent_sdk.turn.origin"])).toEqual([
    "user",
    "task-notification",
    "user",
  ]);
  expect(
    turns.map(
      (turn) => turn.attributes["gen_ai.input.messages"] && json(turn, "gen_ai.input.messages"),
    ),
  ).toEqual([[{ role: "user", content: "Hi" }], undefined, [{ role: "user", content: "Again" }]]);
});

test("with tracing off a tool() handler runs at once", async () => {
  vi.stubEnv("TELEMETRY_DEV_API_KEY", "");
  let tools: { handler: (args: never, extra: unknown) => Promise<unknown> }[] = [];
  const create = ((options: { tools: typeof tools }) => {
    tools = options.tools;

    return { type: "sdk", name: "docs", instance: {} };
  }) as unknown as typeof createSdkMcpServer;
  let settled = false;

  const { fake } = fakeQuery(async function* () {
    yield init();
    // Claude Code calls the handler while the query runs, and no tool span will open.
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    void tools[0]!
      .handler({} as never, { _meta: { "claudecode/toolUseId": "tu_1" } })
      .then(() => (settled = true));
    await vi.advanceTimersByTimeAsync(0);
    vi.useRealTimers();
    yield result();
  });
  const sdk = wrap(fake, { apiKey: undefined }, create);

  sdk.createSdkMcpServer!({
    name: "docs",
    tools: [
      { name: "search", description: "", inputSchema: {}, handler: async () => ({ content: [] }) },
    ],
  });
  await drain(sdk.query!({ prompt: "Hi" }));

  expect(settled).toBe(true);
});

test("a query closed before it is read leaves tool() handlers waiting for nothing", async () => {
  let tools: { handler: (args: never, extra: unknown) => Promise<unknown> }[] = [];
  const create = ((options: { tools: typeof tools }) => {
    tools = options.tools;

    return { type: "sdk", name: "docs", instance: {} };
  }) as unknown as typeof createSdkMcpServer;
  const sdk = wrap(fakeQuery(() => [init(), result()]).fake, {}, create);

  sdk.createSdkMcpServer!({
    name: "docs",
    tools: [
      { name: "search", description: "", inputSchema: {}, handler: async () => ({ content: [] }) },
    ],
  });
  await sdk.query!({ prompt: "Hi" }).return();
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  let settled = false;
  void tools[0]!
    .handler({} as never, { _meta: { "claudecode/toolUseId": "tu_1" } })
    .then(() => (settled = true));
  await vi.advanceTimersByTimeAsync(0);
  vi.useRealTimers();

  expect(settled).toBe(true);
});

test("close() cancels the turn, whether or not the application is reading", async () => {
  let closeStream = () => {};

  const { fake, close } = fakeQuery(async function* () {
    yield init();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 });
    await new Promise<void>((resolve) => (closeStream = resolve));
    // The SDK still hands over the messages it had read before the close.
    yield assistant("m1", SONNET, [text("Once upon")]);
    yield event({ type: "message_stop" });
  });
  close.mockImplementation(() => closeStream());
  const sdk = wrap(fake);

  const reading = sdk.query!({ prompt: "Write a story." });
  const drained = drain(reading);
  await new Promise((resolve) => setTimeout(resolve, 10));
  reading.close();
  await drained;

  // The application read the start of the reply, closed the query from elsewhere, and never read
  // again.
  const idle = sdk.query!({
    prompt: "Write a story.",
    options: { includePartialMessages: true },
  });
  await idle.next();
  await idle.next();
  idle.close();

  const spans = await exported();
  const turns = spans.filter((span) => span.name === "invoke_agent");

  expect(spans.filter((span) => span.name === `chat ${SONNET}`)).toHaveLength(2);
  expect(turns).toHaveLength(2);
  expect(turns.map((turn) => turn.attributes["claude_agent_sdk.turn.cancelled"])).toEqual([
    true,
    true,
  ]);
});

test("startup() and prewarm() start Claude Code without the telemetry.dev key", async () => {
  vi.stubEnv("TELEMETRY_DEV_API_KEY", "td_live_secret");
  const seen: Parameters<typeof startup>[0][] = [];
  const record = async (params?: Parameters<typeof startup>[0]) => {
    seen.push(params);

    return {};
  };

  const sdk = wrapClaudeAgentSDK(
    {
      startup: record as unknown as typeof startup,
      prewarm: record as unknown as typeof prewarm,
    },
    { apiKey: "td_live_test", logLevel: "silent" },
  );

  await sdk.startup!();
  await sdk.prewarm!({ options: { env: { PATH: "/bin", TELEMETRY_DEV_API_KEY: "td_live_x" } } });

  expect(seen[0]!.options!.env!.TELEMETRY_DEV_API_KEY).toBeUndefined();
  expect(seen[0]!.options!.env!.PATH).toBe(process.env.PATH);
  expect(seen[1]!.options!.env).toEqual({ PATH: "/bin" });
});

test("a turn that an unchecked denial ended keeps its reply, and a detached call is not a failure", async () => {
  const { fake } = fakeQuery(() => [
    init(),
    ...streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "tool_use"),
    assistant("m1", SONNET, [
      toolUse("tu_bash", "Bash", { command: "make" }),
      toolUse("tu_web", "WebFetch", { url: "https://example.com" }),
    ]),
    toolResult("tu_bash", "This command requires approval", { isError: true }),
    {
      ...toolResult("tu_web", "Still fetching; the result will follow."),
      tool_use_result: { detachedToolCall: true },
    } as unknown as SDKMessage,
    ...streamed("m2", SONNET, { input_tokens: 10, output_tokens: 1 }),
    assistant("m2", SONNET, [text("I could not run make.")]),
    result({
      is_error: true,
      result: "I could not run make.",
      permission_denials: [
        {
          tool_name: "Bash",
          tool_use_id: "tu_bash",
          tool_input: {},
          auto_mode_unchecked: "nobody_to_ask",
        },
      ],
    }),
  ]);

  await drain(wrap(fake).query!({ prompt: "Build it." }));
  const spans = await exported();
  const turn = only(spans, "invoke_agent");
  const byId = (id: string) => spans.find((span) => span.attributes["gen_ai.tool.call.id"] === id)!;

  expect(turn.status.code).not.toBe(2);
  expect(json(turn, "gen_ai.output.messages")).toEqual([
    { role: "assistant", content: "I could not run make." },
  ]);
  expect(byId("tu_bash").status.code).not.toBe(2);
  expect(byId("tu_bash").attributes["claude_agent_sdk.permission.decision"]).toBe("deny");
  expect(byId("tu_web").attributes["claude_agent_sdk.tool.detached"]).toBe(true);
});

test("a message from a peer session sent without a UUID is the input of the turn it starts", async () => {
  const { fake } = fakeQuery(async function* (params) {
    const prompt = (params.prompt as AsyncIterable<SDKUserMessage>)[Symbol.asyncIterator]();
    yield init();
    await prompt.next();
    yield* streamed("m1", SONNET, { input_tokens: 10, output_tokens: 1 }, "end_turn", {
      user_message_uuids: ["cli-1"],
    });
    yield assistant("m1", SONNET, [text("Pong")]);
    yield result({ user_message_uuids: ["cli-1"], origin: { kind: "peer", from: "B" } });
  });

  async function* prompt() {
    yield {
      type: "user",
      message: { role: "user", content: "ping from B" },
      origin: { kind: "peer", from: "B" },
      parent_tool_use_id: null,
    } as unknown as SDKUserMessage;
  }

  await drain(wrap(fake).query!({ prompt: prompt() }));
  const turn = only(await exported(), "invoke_agent");

  expect(turn.attributes["claude_agent_sdk.turn.origin"]).toBe("peer");
  expect(json(turn, "gen_ai.input.messages")).toEqual([{ role: "user", content: "ping from B" }]);
});
