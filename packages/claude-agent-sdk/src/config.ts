import { type ClientOverrides, init, shutdown, type TelemetryOptions } from "@telemetry-dev/sdk";

import { openToolSpans, sdkToolDefinitions } from "./stream.ts";

/** Options accepted by `wrapClaudeAgentSDK`; see `TelemetryOptions` of `@telemetry-dev/sdk`. */
export interface TelemetryDevClaudeAgentSDKOptions extends Omit<TelemetryOptions, "sdkName"> {
  /** `gen_ai.agent.name` of each turn's `invoke_agent` span. Defaults to the `agent` query option. */
  agentName?: string;
}

export type { ClientOverrides };

let enabled: boolean | undefined;

/**
 * Initializes the telemetry.dev SDK once per process for this integration; whichever wrapper runs
 * a query first wins. Returns whether the SDK exports, so that a disabled SDK leaves the queries
 * unchanged.
 */
export function ensureInit(
  options: TelemetryDevClaudeAgentSDKOptions = {},
  overrides?: ClientOverrides,
): boolean {
  if (enabled !== undefined) return enabled;
  const { agentName: _agentName, ...telemetry } = options;
  enabled = init({ ...telemetry, sdkName: "@telemetry-dev/claude-agent-sdk" }, overrides).enabled;

  return enabled;
}

/** Test seam for unit tests that need a fresh SDK singleton. */
export async function resetForTesting(): Promise<void> {
  enabled = undefined;
  openToolSpans.clear();
  sdkToolDefinitions.clear();
  await shutdown();
}
