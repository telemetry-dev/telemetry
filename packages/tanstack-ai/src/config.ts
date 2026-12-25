import type { Sampler } from "@opentelemetry/sdk-trace-base";
import { warnMissingApiKey } from "@telemetry-dev/otel";

export interface TelemetryDevOptions {
  /** telemetry.dev ingest key (`td_live_…`). Falls back to `TELEMETRY_DEV_API_KEY`. When absent the integration is a no-op that warns once per process. */
  apiKey?: string;
  /** Base URL. Falls back to `TELEMETRY_DEV_BASE_URL`, then `https://api.telemetry.dev`. */
  baseUrl?: string;
  /** Deployment environment label. Falls back to `TELEMETRY_DEV_ENVIRONMENT`, then `production`. */
  environment?: string;
  /** Service name attached to every trace. Falls back to `OTEL_SERVICE_NAME`, then `unknown_service`. */
  serviceName?: string;
  /** OTel sampling policy. Defaults to OTEL_TRACES_SAMPLER / OTEL_TRACES_SAMPLER_ARG. */
  sampler?: Sampler;
  /** Injected fetch implementation. Defaults to `globalThis.fetch`. */
  fetch?: typeof fetch;
  /** Serverless extender (e.g. Cloudflare `ctx.waitUntil`). When provided, `onFinish` does not await the POST. */
  waitUntil?: (p: Promise<unknown>) => void;
  /** Receives any error raised while emitting telemetry; a series of failed exports is reported once, and the next failure after an export reaches the ingest is reported again. The integration never throws into the SDK. */
  onError?: (cause: unknown) => void;
}

export interface ResolvedConfig {
  apiKey: string | undefined;
  baseUrl: string;
  environment: string;
  serviceName: string;
  sampler?: Sampler;
  fetchImpl: typeof fetch;
  waitUntil?: (p: Promise<unknown>) => void;
  onError?: (cause: unknown) => void;
}

const DEFAULT_BASE_URL = "https://api.telemetry.dev";

const MISSING_KEY_ADVICE =
  'Add the middleware only when telemetry is on, or call setLogLevel("error") from @telemetry-dev/tanstack-ai before you create it, and after any init(), to hide this message.';

export function resolveConfig(options: TelemetryDevOptions = {}): ResolvedConfig {
  const env = globalThis.process?.env ?? {};

  const baseUrl = (options.baseUrl ?? env.TELEMETRY_DEV_BASE_URL ?? DEFAULT_BASE_URL).replace(
    /\/+$/,
    "",
  );

  const apiKey = options.apiKey ?? env.TELEMETRY_DEV_API_KEY;

  // Every entry point is a no-op without a key.
  if (!apiKey) warnMissingApiKey(MISSING_KEY_ADVICE);

  return {
    apiKey,
    baseUrl,
    environment: options.environment ?? env.TELEMETRY_DEV_ENVIRONMENT ?? "production",
    serviceName: options.serviceName ?? env.OTEL_SERVICE_NAME ?? "unknown_service",
    sampler: options.sampler,
    fetchImpl: options.fetch ?? globalThis.fetch,
    waitUntil: options.waitUntil,
    onError: options.onError ? nonThrowing(options.onError) : undefined,
  };
}

// The callback is the user's code; a throw from it must never reach TanStack AI, which would fail
// the activity or chat the integration observes. Every report goes through this wrapper.
function nonThrowing(onError: (cause: unknown) => void): (cause: unknown) => void {
  return (cause) => {
    try {
      onError(cause);
    } catch {
      // Dropped on purpose: there is nowhere left to report a failing error callback.
    }
  };
}
