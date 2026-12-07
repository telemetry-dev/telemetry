import {
  init,
  SCOPE_NAME,
  shutdown,
  type ClientOverrides,
  type TelemetryOptions,
} from "@telemetry-dev/sdk";

/** Options accepted by `telemetryDevHook()` and `wrapEveClient()`. */
export type TelemetryDevEveOptions = Omit<
  TelemetryOptions,
  "registerGlobal" | "sdkName" | "sessionRootOf"
>;

export type { ClientOverrides };

let initialized = false;

// eve's agent spans ("eve.agent": invoke_agent, agent.step, chat, execute_tool), the AI SDK's
// spans ("gen_ai") when an AI SDK telemetry integration is registered, eve's lifecycle
// instrumentation ("eve"), and this SDK's own client-wrapper spans. Everything else eve's provider
// carries (eve's "workflow" engine, "eve.channel" requests, Nitro) is not AI telemetry.
const AI_SCOPES = {
  eve: true,
  "eve.agent": true,
  gen_ai: true,
  [SCOPE_NAME]: true,
} satisfies Record<string, true>;

export const isAiScope = (scope: string): boolean => Object.hasOwn(AI_SCOPES, scope);

/**
 * Initializes the telemetry.dev SDK once per process for the hook and the client wrapper.
 * It never registers the global tracer provider: eve registers its own at startup and fails
 * to start when another one is already there.
 */
export function ensureInit(
  options: TelemetryDevEveOptions = {},
  overrides?: ClientOverrides,
): void {
  if (initialized) return;
  initialized = true;
  init({ ...options, sdkName: "@telemetry-dev/eve", registerGlobal: false }, overrides);
}

/** Test seam for unit tests that need a fresh SDK singleton. */
export async function resetForTesting(): Promise<void> {
  initialized = false;
  await shutdown();
}
