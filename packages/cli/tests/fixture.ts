import { createHash, randomBytes } from "node:crypto";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";

import { createMcpHandler, McpServer } from "@modelcontextprotocol/server";
import { z } from "zod";

export const TOKEN = "fixture-access-token";

export const PROJECTS = [
  {
    id: "7d1c3f0e-2b4a-4c8e-9f61-0a5b2c3d4e5f",
    name: "support-bot",
    retention_days: 30,
    created_at: "2026-08-14T09:12:00.000Z",
  },
  {
    id: "c2a9e4b1-6f3d-4a7e-8b20-9d1e5f6a7b8c",
    // Any workspace member can name a project; this one writes the clipboard (OSC 52).
    name: "eval-runner\u001b]52;c;aGk=\u0007",
    retention_days: 90,
    created_at: "2026-09-02T13:09:32.549Z",
  },
];

const minutesAgo = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString();

export const TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736";
export const QUIET_TRACE_ID = "9a0b7c6d5e4f30211a2b3c4d5e6f7081";
export const PARALLEL_TRACE_ID = "3e8a1c5b7d9f40e2a6b4c8d0e2f4a6b8";
export const LONG_TRACE_ID = "5c2d7e9f1a3b4c6d8e0f2a4b6c8d0e1f";
export const QUIET_TRACE_URL = `https://telemetry.dev/o/org_1/p/proj_1/traces/${QUIET_TRACE_ID}`;

export const traces = () => ({
  traces: [
    // The newest trace succeeded, so a suggestion to inspect a failure has to look past it.
    {
      id: QUIET_TRACE_ID,
      name: "support.answer",
      status: "success",
      error_type: null,
      started_at: minutesAgo(1),
      duration_ms: 1870,
      environment: "production",
      service_name: "support-api",
      session_id: "conv_8f2a91",
      user_id: "user_4821",
      models: ["gpt-5"],
      span_count: 3,
      error_span_count: 0,
      input_tokens: 1934,
      output_tokens: 211,
      cost_usd: 0.00718,
    },
    {
      id: TRACE_ID,
      name: "support.answer",
      status: "error",
      error_type: "RateLimitError",
      started_at: minutesAgo(2),
      duration_ms: 4210,
      environment: "production",
      service_name: "support-api",
      session_id: "conv_8f2a91",
      user_id: "user_4821",
      models: ["gpt-5", "gpt-5-mini"],
      span_count: 7,
      error_span_count: 1,
      input_tokens: 2841,
      output_tokens: 373,
      cost_usd: 0.01234,
    },
    {
      id: "1f2e3d4c5b6a79880a9b8c7d6e5f4a3b",
      // Captured text can carry terminal escapes; the CLI must never pass them through.
      name: "triage \u001b]52;c;ZXZpbA==\u0007classify\u001b[2J ticket",
      status: "success",
      error_type: null,
      started_at: minutesAgo(64),
      duration_ms: 640,
      environment: "production",
      service_name: "triage-worker",
      session_id: null,
      user_id: null,
      models: ["claude-haiku-5-5"],
      span_count: 2,
      error_span_count: 0,
      input_tokens: 812,
      output_tokens: 44,
      cost_usd: 0.00051,
    },
  ],
  next_cursor: "eyJzdGFydGVkQXQiOiIyMDI2LTEwLTI4In0",
});

const span = (
  id: string,
  parent: string | null,
  name: string,
  offsetMs: number,
  durationMs: number,
  extra: Record<string, unknown> = {},
) => ({
  id,
  parent_span_id: parent,
  name,
  operation: null,
  kind: "internal",
  agent_name: null,
  tool_name: null,
  provider: null,
  model: null,
  status: "ok",
  error_type: null,
  error: null,
  finish_reason: null,
  started_at: new Date(Date.parse(minutesAgo(2)) + offsetMs).toISOString(),
  duration_ms: durationMs,
  input_tokens: null,
  output_tokens: null,
  cost_usd: null,
  ...extra,
});

export const traceDetail = () => ({
  trace: {
    id: TRACE_ID,
    name: "support.answer",
    status: "error",
    error_type: "RateLimitError",
    started_at: minutesAgo(2),
    duration_ms: 4210,
    environment: "production",
    service_name: "support-api",
    framework: "ai-sdk",
    session_id: "conv_8f2a91",
    user_id: "user_4821",
    input_tokens: 2841,
    output_tokens: 373,
    cost_usd: 0.01234,
  },
  span_count: 7,
  log_count: 2,
  spans: [
    span("a1", null, "invoke_agent support-bot", 0, 4210, {
      agent_name: "support-bot",
      operation: "invoke_agent",
    }),
    span("b2", "a1", "chat gpt-5-mini", 40, 610, {
      model: "gpt-5-mini",
      provider: "openai",
      input_tokens: 912,
      output_tokens: 38,
      cost_usd: 0.0011,
    }),
    span("c3", "a1", "execute_tool search_docs", 680, 820, { tool_name: "search_docs" }),
    span("d4", "c3", "GET /v1/search", 720, 690),
    span("e5", "a1", "chat gpt-5", 1540, 1180, {
      model: "gpt-5",
      provider: "openai",
      input_tokens: 1929,
      output_tokens: 335,
      cost_usd: 0.0112,
    }),
    span("f6", "a1", "chat gpt-5", 2760, 1420, {
      model: "gpt-5",
      provider: "openai",
      status: "error",
      error_type: "RateLimitError",
      error:
        "429 Too Many Requests: Rate limit reached for gpt-5 in organization org-acme on tokens per min (TPM).",
    }),
    // A parent outside this page still shows, as a root.
    span("g7", "zz-missing", "flush_telemetry", 4180, 25),
  ],
  logs: [
    {
      timestamp: minutesAgo(2),
      level: "warn",
      span_id: "e5",
      message: "Retrying chat completion after 429 (attempt 2 of 3)",
    },
    {
      timestamp: minutesAgo(2),
      level: "error",
      span_id: "f6",
      message: "Giving up: rate limit persisted after 3 attempts",
    },
  ],
  next_cursor: null,
});

/** A run that succeeded with each operation once: nothing to summarize above the tree. */
const quietTraceDetail = () => ({
  trace: {
    id: QUIET_TRACE_ID,
    url: serverState.traceUrl,
    name: "support.answer",
    status: "success",
    error_type: null,
    started_at: minutesAgo(1),
    duration_ms: 1870,
    environment: "production",
    service_name: "support-api",
    framework: "ai-sdk",
    session_id: "conv_8f2a91",
    user_id: "user_4821",
    input_tokens: 1934,
    output_tokens: 211,
    cost_usd: 0.00718,
  },
  span_count: 3,
  log_count: 0,
  spans: [
    span("q1", null, "invoke_agent support-bot", 0, 1870, {
      agent_name: "support-bot",
      operation: "invoke_agent",
    }),
    span("q2", "q1", "execute_tool lookup_order", 30, 240, { tool_name: "lookup_order" }),
    span("q3", "q1", "chat gpt-5", 290, 1560, {
      model: "gpt-5",
      provider: "openai",
      input_tokens: 1934,
      output_tokens: 211,
      cost_usd: 0.00718,
    }),
  ],
  logs: [],
  next_cursor: null,
});

/**
 * An agent that runs three 1 s searches at once, so they cover 1.1 s of a 3 s trace, then
 * fails two levels down, in the request a tool made. The failure is marked on the tool
 * and the agent too, as instrumentation does when an exception passes through them.
 */
const parallelTraceDetail = () => ({
  trace: {
    id: PARALLEL_TRACE_ID,
    name: "research.report",
    status: "error",
    error_type: "TimeoutError",
    started_at: minutesAgo(2),
    duration_ms: 3000,
    environment: "production",
    service_name: "research-api",
    framework: "ai-sdk",
    session_id: null,
    user_id: null,
    input_tokens: null,
    output_tokens: null,
    cost_usd: null,
  },
  span_count: 6,
  log_count: 0,
  spans: [
    span("r1", null, "invoke_agent researcher", 0, 3000, {
      agent_name: "researcher",
      operation: "invoke_agent",
      status: "error",
      error_type: "TimeoutError",
      error: "TimeoutError: tool fetch_page failed",
    }),
    span("s1", "r1", "execute_tool web_search", 100, 1000, { tool_name: "web_search" }),
    span("s2", "r1", "execute_tool web_search", 150, 1000, { tool_name: "web_search" }),
    span("s3", "r1", "execute_tool web_search", 200, 1000, { tool_name: "web_search" }),
    span("t1", "r1", "execute_tool fetch_page", 1300, 800, {
      tool_name: "fetch_page",
      status: "error",
      error_type: "TimeoutError",
      error: "TimeoutError: Request timed out after 700 ms",
    }),
    span("t2", "t1", "GET /page", 1350, 700, {
      status: "error",
      error_type: "TimeoutError",
      error: "Request timed out after 700 ms\n    at fetchPage (tools.ts:41:11)",
    }),
  ],
  logs: [],
  next_cursor: null,
});

/**
 * A page of `serverState.longTrace`: 60 rows, the spans and then the logs. telemetry.dev reads
 * 100 rows a page, but sends only the ones that fit in the result.
 */
const longTraceDetail = (cursor: unknown) => {
  const { spans, logs } = serverState.longTrace;
  const start = Number(cursor ?? 0);
  const end = Math.min(start + 60, spans + logs);
  const rows = Array.from({ length: end - start }, (_, index) => start + index);

  return {
    trace: { ...quietTraceDetail().trace, id: LONG_TRACE_ID },
    span_count: spans,
    log_count: logs,
    spans: rows.filter((row) => row < spans).map((row) => span(`l${row}`, null, "step", row, 1)),
    logs: rows
      .filter((row) => row >= spans)
      .map((row) => ({
        timestamp: minutesAgo(1),
        level: "info",
        span_id: null,
        message: `log ${row}`,
      })),
    next_cursor: end < spans + logs ? String(end) : null,
  };
};

const TRACE_DETAILS: Record<string, (cursor: unknown) => unknown> = {
  [TRACE_ID]: traceDetail,
  [QUIET_TRACE_ID]: quietTraceDetail,
  [PARALLEL_TRACE_ID]: parallelTraceDetail,
  [LONG_TRACE_ID]: longTraceDetail,
};

export const sessions = () => ({
  sessions: [
    {
      // Session ids come from the user's app and can hold spaces and quotes.
      id: "Ada's thread 42",
      last_active_at: minutesAgo(1),
      user_id: "user_4821",
      agent_name: "support-bot",
      models: ["gpt-5"],
      trace_count: 2,
      error_trace_count: 0,
      input_tokens: 3120,
      output_tokens: 402,
      cost_usd: 0.0114,
    },
    {
      id: "conv_8f2a91",
      last_active_at: minutesAgo(2),
      user_id: "user_4821",
      agent_name: "support-bot",
      models: ["gpt-5", "gpt-5-mini"],
      trace_count: 6,
      error_trace_count: 1,
      input_tokens: 11240,
      output_tokens: 1388,
      cost_usd: 0.0482,
    },
    {
      id: "conv_77c0de",
      last_active_at: minutesAgo(41),
      user_id: "user_0193",
      agent_name: "support-bot",
      models: ["gpt-5"],
      trace_count: 3,
      error_trace_count: 0,
      input_tokens: 4410,
      output_tokens: 602,
      cost_usd: 0.0165,
    },
  ],
  next_cursor: null,
});

export const logs = () => ({
  range_days: 7,
  counts: {
    debugCount: 1204,
    infoCount: 8810,
    warnCount: 96,
    errorCount: 18,
    totalCount: 10128,
    traceCount: 4410,
  },
  has_more: true,
  logs: [
    {
      timestamp: minutesAgo(2),
      level: "error",
      message: "Giving up: rate limit persisted after 3 attempts",
      service_name: "support-api",
      environment: "production",
      trace_id: TRACE_ID,
      span_id: "f6",
    },
    {
      timestamp: minutesAgo(2),
      level: "warn",
      message: "Retrying chat completion after 429 (attempt 2 of 3)",
      service_name: "support-api",
      environment: "production",
      trace_id: TRACE_ID,
      span_id: "e5",
    },
    {
      timestamp: minutesAgo(18),
      level: "info",
      message: "Indexed 42 new help-center articles",
      service_name: "triage-worker",
      environment: "production",
      trace_id: null,
      span_id: null,
    },
  ],
});

/** The findings of `kind`, as the server counts and lists them; `paged` returns the first of two pages. */
const ofKind = (kind: unknown, paged: boolean, window: unknown) => {
  const all = findings();

  const listed = all.findings.filter(
    (finding) =>
      (kind === undefined || finding.kind === kind) &&
      (serverState.possibleIssues || ["alert", "check"].includes(finding.kind)) &&
      (serverState.runFailures || finding.kind !== "run_failure") &&
      (!serverState.onlyPossibleIssues || !["alert", "check"].includes(finding.kind)),
  );

  const counted = (one: string, n: number) =>
    (kind === undefined || kind === one) &&
    (!serverState.onlyPossibleIssues || !["alert", "check"].includes(one))
      ? n
      : 0;

  return {
    window,
    counts: {
      alerts: counted("alert", all.counts.alerts),
      open_alerts: counted("alert", all.counts.open_alerts),
      checks: counted("check", all.counts.checks),
      ...(serverState.possibleIssues && {
        reported_failures: counted("reported_failure", all.counts.reported_failures),
        policy_breaks: counted("policy_break", all.counts.policy_breaks),
        ...(serverState.runFailures && {
          run_failures: counted("run_failure", all.counts.run_failures),
        }),
      }),
    },
    findings: paged ? listed.slice(0, 1) : listed,
    next_cursor: paged ? "page-2" : null,
  };
};

export const findings = () => ({
  counts: {
    alerts: 1,
    open_alerts: 1,
    checks: 1,
    reported_failures: 1,
    run_failures: 1,
    policy_breaks: 1,
  },
  findings: [
    {
      kind: "reported_failure",
      id: "a".repeat(64),
      at: minutesAgo(5),
      status: "not_a_problem",
      resolved_at: null,
      source: "reported_failure",
      title: "The person said the agent's work failed",
      summary: null,
      url: `https://telemetry.dev/o/org_1/p/proj_1/traces/${PARALLEL_TRACE_ID}`,
      trace_id: PARALLEL_TRACE_ID,
      span_id: null,
      next_message_url: `https://telemetry.dev/o/org_1/p/proj_1/traces/${QUIET_TRACE_ID}`,
      occurrences: null,
      breaks: null,
    },
    {
      kind: "run_failure",
      id: "c".repeat(64),
      at: minutesAgo(6),
      status: "open",
      resolved_at: null,
      source: "run_failure",
      title: "Backend timeout",
      summary: "The billing_lookup tool timed out at turn 2.",
      url: `https://telemetry.dev/o/org_1/p/proj_1/traces/${QUIET_TRACE_ID}?span=r1`,
      trace_id: QUIET_TRACE_ID,
      span_id: "r1",
      next_message_url: null,
      occurrences: serverState.runFailureOccurrences,
      breaks: null,
    },
    {
      kind: "policy_break",
      id: "b".repeat(64),
      at: minutesAgo(8),
      status: "open",
      resolved_at: null,
      source: "policy_break",
      title: "The agent made a call its instructions rule out",
      summary: null,
      url: `https://telemetry.dev/o/org_1/p/proj_1/traces/${QUIET_TRACE_ID}?span=b1`,
      trace_id: QUIET_TRACE_ID,
      span_id: "b1",
      next_message_url: null,
      occurrences: null,
      breaks: [{ call: "cancel_order", rule_source: "instructions" }],
    },
    {
      kind: "check",
      id: "5d0f7a1c-2b3e-4f50-8a6b-7c8d9e0f1a2b",
      at: minutesAgo(12),
      status: "failed",
      resolved_at: null,
      source: "Claims vs tool results",
      title: "Claims vs tool results",
      summary: "The reply says the refund went through; no tool call made one.",
      url: `https://telemetry.dev/o/org_1/p/proj_1/traces/${TRACE_ID}?span=f6`,
      trace_id: TRACE_ID,
      span_id: "f6",
    },
    {
      kind: "alert",
      id: "8e1a2b3c-4d5e-4f60-9a7b-8c9d0e1f2a3b",
      at: minutesAgo(40),
      status: "open",
      resolved_at: null,
      source: "tool_failure_cluster",
      title: "lookup_order fails more often",
      summary: "lookup_order failed on 40% of calls.\u001b]52;c;ZXZpbA==\u0007\u001b[2J",
      url: "https://telemetry.dev/o/org_1/p/proj_1/alerts/8e1a2b3c-4d5e-4f60-9a7b-8c9d0e1f2a3b",
      trace_id: null,
      span_id: null,
    },
  ],
  next_cursor: null,
});

const totals = (scale: number) => ({
  totalRequests: Math.round(12480 * scale),
  errorCount: Math.round(132 * scale * 1.3),
  errorRate: 1.06 * 1.3,
  p95DurationMs: 2400 * scale,
  avgDurationMs: 910,
  totalInputTokens: Math.round(7_100_000 * scale),
  totalOutputTokens: Math.round(1_100_000 * scale),
  totalCostUsd: 41.2 * scale,
  activeUsers: Math.round(312 * scale),
});

export const usage = () => ({
  range_days: 7,
  since: minutesAgo(7 * 24 * 60),
  data_incomplete: false,
  current: { ...totals(1), errorCount: 132, errorRate: 1.06 },
  previous: totals(0.86),
  group_by: "model",
  breakdown: [
    {
      category: "gpt-5",
      errorCount: 98,
      errorRate: 1.2,
      p95DurationMs: 2810,
      totalCostUsd: 33.9,
      totalTokens: 5_900_000,
      totalRequests: 8120,
    },
    {
      category: "gpt-5-mini",
      errorCount: 21,
      errorRate: 0.6,
      p95DurationMs: 940,
      totalCostUsd: 4.1,
      totalTokens: 1_700_000,
      totalRequests: 3410,
    },
    {
      category: "claude-haiku-5-5",
      errorCount: 0,
      errorRate: 0,
      p95DurationMs: 610,
      totalCostUsd: 3.2,
      totalTokens: 600_000,
      totalRequests: 950,
    },
  ],
  breakdown_limit: 6,
});

export const PAYLOADS: Record<string, string> = {
  input: JSON.stringify([
    { role: "system", content: "You are the Acme support assistant." },
    { role: "user", content: "My invoice shows two charges for October. Can you refund one?" },
  ]),
  output:
    "I found both charges. I've refunded the duplicate; it will reach your card in 5-10 days.",
  // Longer than the 50 pages the CLI reads, in characters outside the Basic Multilingual Plane.
  error: "🙂".repeat(2_100),
};

const loose = z.looseObject({});

const result = (value: unknown) => ({
  content: [{ type: "text" as const, text: JSON.stringify(value) }],
});

/** A tool error as telemetry.dev returns it: text for the agent, a code in `_meta`. */
class ToolFailure {
  constructor(
    readonly text: string,
    /** Without it, the result carries no `_meta`, as an error of the MCP SDK itself. */
    readonly code: string | undefined,
    readonly retryable = false,
  ) {}
}

const SERVER_ERROR = "telemetry.dev could not complete this request. Try again shortly.";

const DURATION = /^([1-9]\d{0,4})([mhd])$/;
// telemetry.dev's pattern; it also refuses offsets past ±15:59.
const INSTANT = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/;
const UNIT_MS = { m: 60_000, h: 3_600_000, d: 86_400_000 } as const;

/**
 * The window a list covers, as telemetry.dev resolves it: durations against this clock,
 * `defaultMs` back from `until` without `since` (the whole retention when null), and the start
 * moved up to retention.
 */
const resolveWindow = (args: Record<string, unknown>, defaultMs: number | null) => {
  const now = Date.now();
  const at = (value: unknown) => {
    if (value === undefined) return undefined;

    if (typeof value !== "string") return Number.NaN;

    const duration = DURATION.exec(value);

    if (duration) return now - Number(duration[1]) * UNIT_MS[duration[2] as "m" | "h" | "d"];

    return INSTANT.test(value) ? Date.parse(value) : Number.NaN;
  };
  const since = at(args.since);
  const until = at(args.until) ?? now;
  const windowed = args.since !== undefined || args.until !== undefined;

  // telemetry.dev's messages.
  for (const name of ["since", "until"] as const) {
    if (Number.isNaN(name === "since" ? since : until)) {
      return new ToolFailure(
        `${name} must be an RFC 3339 time with Z or an offset, such as 2026-10-30T14:00:00Z or 2026-10-30T16:00:00+02:00, or a duration before now, such as 30m, 2h, or 7d. Got ${JSON.stringify(args[name])}.`,
        "invalid_arguments",
      );
    }
  }

  const range = args.range_hours !== undefined ? "range_hours" : "range_days";

  if (windowed && args[range] !== undefined) {
    return new ToolFailure(
      `${range} cannot be combined with since or until. Use since and until, or ${range} alone.`,
      "invalid_arguments",
    );
  }

  const retentionDays =
    PROJECTS.find((project) => project.id === args.project_id)?.retention_days ?? 30;
  const retained = now - retentionDays * UNIT_MS.d;
  const iso = (ms: number) => new Date(ms).toISOString();
  const end = Math.min(until, now);

  if (end <= retained) {
    return new ToolFailure(
      `until ${iso(until)} is not after the start of this project's ${retentionDays}-day retention, ${iso(retained)}, so no data is left in the window. Use a later until.`,
      "invalid_arguments",
    );
  }

  const start = since ?? (defaultMs === null ? retained : end - defaultMs);

  if (start > now) {
    return new ToolFailure(
      `since ${iso(start)} is in the future. Use an earlier time, or a duration before now such as 2h.`,
      "invalid_arguments",
    );
  }

  if (start >= end) {
    return new ToolFailure(
      `since ${iso(start)} must be earlier than until ${iso(end)}.`,
      "invalid_arguments",
    );
  }

  return {
    since: new Date(Math.max(start, retained)).toISOString(),
    until: new Date(end).toISOString(),
    // As telemetry.dev sets it: also true when the default window is the whole retention.
    capped_by_retention: start <= retained,
  };
};

const server = () => {
  const mcp = new McpServer({ name: "telemetry.dev fixture", version: "1.0.0" });
  const tool = (name: string, handler: (args: Record<string, unknown>) => unknown) =>
    mcp.registerTool(name, { inputSchema: loose }, async (args: Record<string, unknown>) => {
      await beforeTool.wait;
      calls.push({ tool: name, args });
      const value = serverState.removedFromWorkspace
        ? new ToolFailure("Not a member of this workspace", "access_denied")
        : handler(args);

      if (!(value instanceof ToolFailure)) return result(value);

      return {
        isError: true,
        content: [{ type: "text" as const, text: value.text }],
        ...(serverState.errorCodes && value.code !== undefined
          ? { _meta: { "dev.telemetry/error": { code: value.code, retryable: value.retryable } } }
          : {}),
      };
    });

  tool("list_projects", () =>
    serverState.failProjects
      ? new ToolFailure(SERVER_ERROR, "server_error", true)
      : { organization_id: "org_fixture", projects: PROJECTS },
  );
  tool("search_traces", (args) => {
    if (!PROJECTS.some((project) => project.id === args.project_id)) {
      return new ToolFailure("Project not found", "project_not_found");
    }

    if (args.cursor !== undefined && args.cursor !== traces().next_cursor) {
      return new ToolFailure(
        "cursor is not a next_cursor value from search_traces. Omit it to start over.",
        "invalid_cursor",
      );
    }

    if (!serverState.windows) return traces();

    const excess = ["agent", "tool"].filter((name) => !serverState.agentAndTool && name in args);

    // telemetry.dev's MCP SDK refuses an argument it doesn't know, with this text and no code.
    if (excess.length > 0) {
      return new ToolFailure(
        `Input validation error: Invalid arguments for tool search_traces: ${excess[0]}: Expected no excess property`,
        undefined,
      );
    }

    const window = resolveWindow(args, null);
    const found = serverState.empty ? { traces: [], next_cursor: null } : traces();

    return window instanceof ToolFailure ? window : { ...found, window };
  });
  tool("search_sessions", (args) => {
    if (!serverState.windows) return sessions();

    const window = resolveWindow(args, Number(args.range_hours ?? 24) * UNIT_MS.h);

    return window instanceof ToolFailure
      ? window
      : {
          ...(serverState.empty ? { ...sessions(), sessions: [], next_cursor: null } : sessions()),
          window,
        };
  });
  tool("get_trace", (args) =>
    Object.hasOwn(TRACE_DETAILS, String(args.trace_id))
      ? TRACE_DETAILS[String(args.trace_id)]!(args.cursor)
      : new ToolFailure("Trace not found or outside retention", "trace_not_found"),
  );
  tool("list_logs", (args) => {
    if (!serverState.windows) return logs();

    const window = resolveWindow(args, Number(args.range_days ?? 7) * UNIT_MS.d);

    if (window instanceof ToolFailure) return window;

    // A cursor holds its offset and the arguments it was made for, all but limit.
    const { limit = 20, cursor, ...query } = args;
    const key = JSON.stringify(query);
    let offset = 0;

    if (cursor !== undefined) {
      const decoded = (() => {
        try {
          return JSON.parse(Buffer.from(cursor as string, "base64url").toString()) as unknown;
        } catch {
          return undefined;
        }
      })() as { offset?: unknown; key?: unknown } | undefined;

      if (decoded?.key !== key || typeof decoded.offset !== "number") {
        return new ToolFailure(
          "cursor is not a next_cursor value from list_logs with these arguments. Omit it to start over.",
          "invalid_cursor",
        );
      }

      offset = decoded.offset;
    }

    const all = logs();
    const level = typeof args.level === "string" ? args.level : "all";
    const matching = all.logs.filter((log) => level === "all" || log.level === level);
    const end = offset + Number(limit);
    const more = end < matching.length;

    return {
      ...all,
      range_days:
        args.since === undefined && args.until === undefined ? Number(args.range_days ?? 7) : null,
      window,
      has_more: more,
      next_cursor: more
        ? Buffer.from(JSON.stringify({ offset: end, key })).toString("base64url")
        : null,
      logs: matching.slice(offset, end),
    };
  });
  if (serverState.findings) {
    tool("list_findings", (args) => {
      const window = resolveWindow(args, 7 * UNIT_MS.d);

      if (window instanceof ToolFailure) return window;

      return serverState.empty
        ? {
            window,
            counts: { alerts: 0, open_alerts: 0, checks: 0 },
            findings: [],
            next_cursor: null,
          }
        : serverState.refuseKind ||
            (!serverState.possibleIssues &&
              args.kind !== undefined &&
              args.kind !== "alert" &&
              args.kind !== "check") ||
            (!serverState.runFailures && args.kind === "run_failure")
          ? new ToolFailure(
              serverState.possibleIssues
                ? 'Input validation error: Invalid arguments for tool list_findings: kind: Expected "alert" | "check" | "reported_failure" | "policy_break"'
                : 'Input validation error: Invalid arguments for tool list_findings: kind: Expected "alert" | "check"',
              undefined,
            )
          : ofKind(args.kind, args.limit === 1, window);
    });
  }

  tool("get_usage_summary", () => {
    const { current, breakdown } = serverState.usageUnread;

    return {
      ...usage(),
      data_incomplete: current || breakdown,
      current_unavailable: current,
      breakdown_unavailable: breakdown,
      ...(current && { current: { ...totals(0), errorRate: 0 } }),
      ...(breakdown && { breakdown: [] }),
    };
  });
  tool("get_span_payload", (args) => {
    // Offsets and counts are in code points, as the server counts them.
    const characters = Array.from(PAYLOADS[String(args.field)] ?? "");
    const offset = Number(args.offset ?? 0);
    // Small pages, so the CLI has to follow next_offset.
    const end = Math.min(characters.length, offset + 40);

    return {
      field: args.field,
      total_characters: characters.length,
      stored_text_truncated: false,
      offset,
      next_offset: end < characters.length ? end : null,
      text: characters.slice(offset, end).join(""),
    };
  });

  return mcp;
};

export const calls: { tool: string; args: Record<string, unknown> }[] = [];

/** How the fixture server misbehaves; tests reset it before each run. */
export const serverState = {
  /** list_projects fails as a server failure would. */
  failProjects: false,
  /** Every tool refuses, as for a user removed from the workspace. */
  removedFromWorkspace: false,
  /** Tool errors carry a code in `_meta`; false acts as a server from before codes. */
  errorCodes: true,
  /** The quiet trace's `url`; undefined acts as a server from before trace links. */
  traceUrl: QUIET_TRACE_URL as string | undefined,
  /**
   * Lists take since and until and answer with a window, and search_traces takes the
   * filters that came with them. False acts as a server from before them, which drops
   * those arguments and answers without them.
   */
  windows: true,
  /** search_traces takes agent and tool; false acts as a server with windows from before them. */
  agentAndTool: true,
  /** search_traces, search_sessions, and list_findings find nothing, as in a project nothing was sent to yet. */
  empty: false,
  /** The server has list_findings; false acts as a server from before findings. */
  findings: true,
  /** list_findings lists possible issues; false acts as a server from before them. */
  possibleIssues: true,
  /** list_findings lists run_failure; false acts as a server from before run failures. */
  runFailures: true,
  /** Occurrences reported on the fixture run_failure row. */
  runFailureOccurrences: 3,
  /** list_findings finds possible issues and no alert or failed check. */
  onlyPossibleIssues: false,
  /** list_findings refuses every call with the kind validation error, to test refusals of kinds that aren't possible ones. */
  refuseKind: false,
  /** How many spans and logs the long trace has. */
  longTrace: { spans: 0, logs: 0 },
  /** The parts of get_usage_summary that telemetry.dev couldn't read, so it sends zeros or no rows. */
  usageUnread: { current: false, breakdown: false },
};

/**
 * Runs before the token endpoint answers a refresh, to act as another CLI process or a
 * server that rotates tokens. "accept" or "refuse" overrides the usual check;
 * "unavailable" answers 503, as a server in an outage would.
 */
export const beforeRefresh: {
  run?: (refreshToken: string) => Promise<"accept" | "refuse" | "unavailable" | undefined>;
} = {};

/** Every tool waits for this first, so a command can outlast the CLI's update check. */
export const beforeTool: { wait?: Promise<unknown> } = {};

/** The npm registry's dist-tags for the CLI, which the fixture also serves. */
export const registry = {
  latest: undefined as string | undefined,
  /** Takes the request and never answers, as a stalled connection wouldn't. */
  hang: false,
  requests: 0,
  onRequest: undefined as (() => void) | undefined,
  onAnswer: undefined as (() => void) | undefined,
};

const handler = createMcpHandler(() => server(), { legacy: "stateless", responseMode: "json" });

export const REFRESH_TOKEN = "fixture-refresh-token";
export const EMAIL = "ada@acme.dev";

const unsignedJwt = (claims: object) =>
  `e30.${Buffer.from(JSON.stringify(claims)).toString("base64url")}.`;

/** Codes this authorization server issued, with the PKCE challenge each must answer. */
const codes = new Map<string, { challenge: string; redirectUri: string }>();

const json = (response: ServerResponse, status: number, value: unknown, headers = {}) =>
  response
    .writeHead(status, { "Content-Type": "application/json", ...headers })
    .end(JSON.stringify(value));

const readBody = async (request: IncomingMessage) => {
  const chunks: Buffer[] = [];

  for await (const chunk of request) chunks.push(chunk as Buffer);

  return Buffer.concat(chunks);
};

/**
 * A stand-in for telemetry.dev: the MCP server, which accepts one bearer token, and a
 * minimal OAuth 2.1 authorization server with registration, PKCE, refresh, and revocation.
 * GET /authorize approves at once, the way a person selecting Allow would.
 */
export const startFixture = async (port = 0) => {
  let origin = "";

  const http = createServer(async (request, response) => {
    const url = new URL(request.url ?? "/", origin);

    if (url.pathname === "/-/package/@telemetry-dev%2fcli/dist-tags") {
      registry.requests += 1;
      registry.onRequest?.();

      if (registry.hang) return;

      json(response, 200, { latest: registry.latest });

      return registry.onAnswer?.();
    }

    if (url.pathname === "/.well-known/oauth-protected-resource/mcp") {
      return json(response, 200, { resource: `${origin}/mcp`, authorization_servers: [origin] });
    }

    if (url.pathname === "/.well-known/oauth-authorization-server") {
      return json(response, 200, {
        issuer: origin,
        authorization_endpoint: `${origin}/authorize`,
        token_endpoint: `${origin}/token`,
        registration_endpoint: `${origin}/register`,
        revocation_endpoint: `${origin}/revoke`,
        response_types_supported: ["code"],
        grant_types_supported: ["authorization_code", "refresh_token"],
        code_challenge_methods_supported: ["S256"],
        token_endpoint_auth_methods_supported: ["none"],
        userinfo_endpoint: `${origin}/userinfo`,
        authorization_response_iss_parameter_supported: true,
      });
    }

    if (url.pathname === "/register") {
      const metadata = JSON.parse((await readBody(request)).toString()) as object;
      calls.push({ tool: "oauth:register", args: metadata as Record<string, unknown> });

      return json(response, 201, {
        ...metadata,
        client_id: "fixture-client",
        client_id_issued_at: 0,
      });
    }

    if (url.pathname === "/authorize") {
      const code = randomBytes(8).toString("hex");
      const redirectUri = url.searchParams.get("redirect_uri") ?? "";
      codes.set(code, { challenge: url.searchParams.get("code_challenge") ?? "", redirectUri });

      const back = new URL(redirectUri);
      back.searchParams.set("code", code);
      back.searchParams.set("state", url.searchParams.get("state") ?? "");
      back.searchParams.set("iss", origin);

      return response.writeHead(302, { Location: back.href }).end();
    }

    if (url.pathname === "/token") {
      const form = new URLSearchParams((await readBody(request)).toString());
      calls.push({ tool: `oauth:${form.get("grant_type")}`, args: Object.fromEntries(form) });

      const verdict =
        form.get("grant_type") === "refresh_token"
          ? await beforeRefresh.run?.(form.get("refresh_token") ?? "")
          : undefined;

      if (verdict === "unavailable") {
        return response.writeHead(503, { "Content-Type": "text/plain" }).end("Service Unavailable");
      }

      if (
        form.get("grant_type") === "refresh_token" &&
        (verdict === "refuse" ||
          (verdict !== "accept" && form.get("refresh_token") !== REFRESH_TOKEN))
      ) {
        return json(response, 400, { error: "invalid_grant" });
      }

      if (form.get("grant_type") === "authorization_code") {
        const issued = codes.get(form.get("code") ?? "");
        const answer = createHash("sha256")
          .update(form.get("code_verifier") ?? "")
          .digest("base64url");
        codes.delete(form.get("code") ?? "");

        if (
          !issued ||
          issued.challenge !== answer ||
          issued.redirectUri !== form.get("redirect_uri")
        ) {
          return json(response, 400, { error: "invalid_grant" });
        }
      }

      return json(response, 200, {
        access_token: TOKEN,
        token_type: "Bearer",
        expires_in: 3600,
        refresh_token: REFRESH_TOKEN,
        scope: "openid email offline_access telemetry:read telemetry:payloads",
        // Like telemetry.dev, the ID token names only the subject; the email is in userinfo.
        id_token: unsignedJwt({ sub: "user_1" }),
      });
    }

    if (url.pathname === "/userinfo") {
      return request.headers.authorization === `Bearer ${TOKEN}`
        ? json(response, 200, { sub: "user_1", email: EMAIL, email_verified: true })
        : json(response, 401, { error: "invalid_token" });
    }

    if (url.pathname === "/revoke") {
      calls.push({
        tool: "oauth:revoke",
        args: Object.fromEntries(new URLSearchParams((await readBody(request)).toString())),
      });

      return response.writeHead(200).end();
    }

    if (request.headers.authorization !== `Bearer ${TOKEN}`) {
      return json(
        response,
        401,
        { error: "invalid_token" },
        {
          "WWW-Authenticate": `Bearer resource_metadata="${origin}/.well-known/oauth-protected-resource/mcp"`,
        },
      );
    }

    const body = await readBody(request);

    const answer = await handler.fetch(
      new Request(`${origin}${request.url}`, {
        method: request.method,
        headers: request.headers as Record<string, string>,
        body: body.length > 0 ? body : null,
      }),
    );

    response.writeHead(answer.status, Object.fromEntries(answer.headers));
    response.end(Buffer.from(await answer.arrayBuffer()));
  });

  await new Promise<void>((resolve) => http.listen(port, "127.0.0.1", resolve));
  const address = http.address();
  origin = `http://127.0.0.1:${typeof address === "object" && address ? address.port : port}`;

  return {
    url: origin,
    close: () => new Promise<void>((resolve) => http.close(() => resolve())),
  };
};
