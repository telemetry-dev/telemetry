/**
 * Results of the telemetry.dev MCP tools, as the server documents them. `--json` prints
 * these as returned, so their fields are the CLI's machine-readable contract too.
 */

export type ProjectList = {
  organization_id: string;
  projects: { id: string; name: string; retention_days: number; created_at: string }[];
};

export type TraceSummary = {
  id: string;
  name: string;
  status: "success" | "error";
  error_type: string | null;
  started_at: string;
  duration_ms: number | null;
  environment: string | null;
  service_name: string | null;
  session_id: string | null;
  user_id: string | null;
  models: string[];
  span_count: number;
  error_span_count: number;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
};

/**
 * The time a list covers, as ISO instants the server resolved, with `since` moved up to
 * the project's retention when it reached further back. Servers from before
 * `--since` and `--until` leave it out.
 */
export type Window = { since: string; until: string; capped_by_retention: boolean };

export type TracePage = { traces: TraceSummary[]; next_cursor: string | null; window?: Window };

export type SessionSummary = {
  id: string;
  last_active_at: string;
  user_id: string | null;
  agent_name: string | null;
  models: string[];
  trace_count: number;
  error_trace_count: number;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
};

export type SessionPage = {
  sessions: SessionSummary[];
  next_cursor: string | null;
  window?: Window;
};

export type Span = {
  id: string;
  parent_span_id: string | null;
  name: string;
  operation: string | null;
  kind: string | null;
  agent_name: string | null;
  tool_name: string | null;
  provider: string | null;
  model: string | null;
  status: string;
  error_type: string | null;
  error: string | null;
  finish_reason: string | null;
  started_at: string;
  duration_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
};

export type TraceLog = {
  timestamp: string;
  level: string;
  span_id: string | null;
  message: string;
};

export type TraceDetailPage = {
  trace: Omit<TraceSummary, "models" | "span_count" | "error_span_count"> & {
    framework: string | null;
    /** The trace's dashboard page. Servers before this field omit it. */
    url?: string;
  };
  span_count: number;
  log_count: number;
  spans: Span[];
  logs: TraceLog[];
  next_cursor: string | null;
};

export type PayloadPage = {
  field: "input" | "output" | "error";
  total_characters: number;
  stored_text_truncated: boolean;
  offset: number;
  next_offset: number | null;
  text: string;
};

export type LogList = {
  /** Null when the request named `since` or `until`; `window` has the times instead. */
  range_days: number | null;
  window?: Window;
  /** Missing from servers from before log pages. */
  next_cursor?: string | null;
  counts: {
    debugCount: number;
    infoCount: number;
    warnCount: number;
    errorCount: number;
    totalCount: number;
    traceCount: number;
  };
  has_more: boolean;
  logs: {
    timestamp: string;
    level: string;
    message: string;
    service_name: string | null;
    environment: string | null;
    trace_id: string | null;
    span_id: string | null;
  }[];
};

export type UsageTotals = {
  totalRequests: number;
  errorCount: number;
  errorRate: number;
  p95DurationMs: number;
  avgDurationMs: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  totalCostUsd: number;
  activeUsers: number;
};

export type UsageSummary = {
  range_days: number;
  since: string;
  data_incomplete: boolean;
  /** `current` or `breakdown` wasn't read, so its zeros or empty list aren't data. Absent from older servers. */
  current_unavailable?: boolean;
  breakdown_unavailable?: boolean;
  current: UsageTotals;
  previous: UsageTotals | null;
  group_by: "model" | "provider" | "user" | "operation";
  breakdown: {
    category: string | null;
    errorCount: number;
    errorRate: number;
    p95DurationMs: number;
    totalCostUsd: number | null;
    totalTokens: number | null;
    totalRequests: number;
  }[];
  breakdown_limit: number;
};

export type Finding = {
  /**
   * An alert, a failed check, or a possible issue of the Issues page: a run whose user said in the
   * next message that the agent's work failed (`reported_failure`), a confirmed agent failure
   * grouped across one or more runs (`run_failure`), or a legacy run that made a call its
   * instructions or the user ruled out (`policy_break`). A model judges possible issues.
   */
  kind: "alert" | "check" | "reported_failure" | "run_failure" | "policy_break";
  id: string;
  /** When the alert opened, the check failed, the user said the next message, or the latest matching run started. */
  at: string;
  /**
   * A possible issue's status is a member's mark: `fixed` when it was right, `not_a_problem` when
   * not; a `run_failure` marked `fixed` is `open` again when a newer run fails the same way.
   */
  status: "open" | "resolved" | "failed" | "fixed" | "not_a_problem";
  resolved_at: string | null;
  /** The alert rule's kind, or the evaluator's name; the kind of a possible issue. */
  source: string;
  title: string;
  summary: string | null;
  /** The alert's page, or the trace at the span that was checked or the run's turn. */
  url: string;
  trace_id: string | null;
  span_id: string | null;
  /** The next message for a reported failure, or for a run failure with a follow-up. Absent from servers from before possible issues. */
  next_message_url?: string | null;
  /** Runs that hit a grouped `run_failure` in the window. Absent from servers from before run failures. */
  occurrences?: number | null;
  /** A policy break's ruled-out calls. Absent from servers from before possible issues. */
  breaks?: Record<string, string | null>[] | null;
};

export type FindingPage = {
  window: Window;
  counts: {
    alerts: number;
    open_alerts: number;
    checks: number;
    /** Absent from servers from before possible issues. */
    reported_failures?: number;
    policy_breaks?: number;
    /** Absent from servers from before run failures. */
    run_failures?: number;
  };
  /** Members' marks on possible issues over the recent review window. Absent from older servers. */
  possible_reviews?: { days: number; reviewed: number; right: number };
  /** False when the sign-in cannot read captured prompt or output text. Absent from older servers. */
  text_included?: boolean;
  findings: Finding[];
  next_cursor: string | null;
};
