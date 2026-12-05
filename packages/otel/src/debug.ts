import type { LogLevel, SdkLogLevel } from "./config.ts";

const ORDER = { debug: 0, info: 1, warn: 2, error: 3, silent: 4 } satisfies Record<
  SdkLogLevel,
  number
>;

let currentLevel: SdkLogLevel = "warn";

export function setLogLevel(level: SdkLogLevel): void {
  currentLevel = level;
}

function emit(level: LogLevel, args: unknown[]): void {
  if (ORDER[level] < ORDER[currentLevel]) return;
  // eslint-disable-next-line no-console
  console[level]("[telemetry.dev]", ...args);
}

export const diag = {
  debug: (...args: unknown[]) => emit("debug", args),
  info: (...args: unknown[]) => emit("info", args),
  warn: (...args: unknown[]) => emit("warn", args),
  error: (...args: unknown[]) => emit("error", args),
};

let warnedMissingApiKey = false;

/**
 * Warns, once per process, that telemetry is off because no API key was found. init(), the
 * TelemetrySpanProcessor, and the exporter share the flag: a serverless handler can call init()
 * on each request. `enabled: false` turns telemetry off without the warning.
 */
export function warnMissingApiKey(
  advice = "Pass enabled: false to turn telemetry off without this message.",
): void {
  if (warnedMissingApiKey || ORDER.warn < ORDER[currentLevel]) return;
  warnedMissingApiKey = true;
  diag.warn(`telemetry is off: no API key. Set TELEMETRY_DEV_API_KEY or pass apiKey. ${advice}`);
}

/**
 * Fail-open guard: SDK internals report through onError + diagnostics, never into user code.
 * `line` replaces the error in the console, for an expected failure whose stack says nothing.
 */
export function reportError(
  onError: ((error: Error) => void) | undefined,
  cause: unknown,
  line?: string,
): void {
  let error: Error;

  try {
    error = cause instanceof Error ? cause : new Error(String(cause));
  } catch {
    error = new Error("A value that cannot be converted to a string was thrown");
  }

  try {
    onError?.(error);
  } catch {
    // onError itself must never propagate
  }

  diag.error(line ?? cause);
}
