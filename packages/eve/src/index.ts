export { wrapEveClient, type WrapEveClientOptions } from "./client.ts";

export type { TelemetryDevEveOptions } from "./config.ts";

export { telemetryDevHook } from "./hook.ts";

export { telemetryDevOtelIntegration, type TelemetryDevOtelIntegrationOptions } from "./otel.ts";

export { setLogLevel } from "@telemetry-dev/sdk";
