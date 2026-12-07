import { TelemetrySpanProcessor, type TelemetrySpanProcessorOptions } from "@telemetry-dev/sdk";
import type { InstrumentationModelStartedInput } from "eve/instrumentation";
import {
  otelIntegration,
  type OtelIntegration,
  type OtelIntegrationOptions,
  type SpanExportPolicy,
} from "eve/instrumentation/otel";

import { isAiScope } from "./config.ts";

type RuntimeContext = ReturnType<NonNullable<OtelIntegrationOptions["runtimeContext"]>>;

export interface TelemetryDevOtelIntegrationOptions extends Omit<
  TelemetrySpanProcessorOptions,
  "spanExporter"
> {
  /** Eve export policies for this destination. They can only remove content. */
  exportPolicy?: OtelIntegrationOptions["exportPolicy"];
  /**
   * @deprecated Use `exportPolicy`. `false` removes prompts from what telemetry.dev receives;
   * `true` cannot add content that `otel({ tracePolicy })` leaves out.
   */
  recordInputs?: boolean;
  /**
   * @deprecated Use `exportPolicy`. `false` removes replies from what telemetry.dev receives;
   * `true` cannot add content that `otel({ tracePolicy })` leaves out.
   */
  recordOutputs?: boolean;
  /** @deprecated The 0.x default of `recordInputs`; `false` still removes prompts. */
  captureInput?: boolean;
  /** @deprecated The 0.x default of `recordOutputs`; `false` still removes replies. */
  captureOutput?: boolean;
  /**
   * Context added to the spans of each model call, as `ai.settings.context.*`. Its keys win over
   * the `user.id` this integration adds.
   */
  runtimeContext?: (input: InstrumentationModelStartedInput) => RuntimeContext;
}

function reportError(onError: ((error: Error) => void) | undefined, error: unknown): void {
  try {
    onError?.(error instanceof Error ? error : new Error(String(error)));
  } catch {
    // instrumentation callbacks must never fail an Eve turn.
  }
}

/**
 * telemetry.dev as a destination file under `agent/instrumentation/`. eve owns the tracer
 * provider, so this attaches a span processor instead of registering one. What content it
 * receives is set by `otel({ tracePolicy })` in `agent/instrumentation/otel.ts`.
 */
export function telemetryDevOtelIntegration(
  options: TelemetryDevOtelIntegrationOptions = {},
): OtelIntegration {
  const {
    exportPolicy,
    runtimeContext,
    recordInputs,
    recordOutputs,
    captureInput,
    captureOutput,
    ...processorOptions
  } = options;
  const dropInputs = (recordInputs ?? captureInput) === false;
  const dropOutputs = (recordOutputs ?? captureOutput) === false;

  // The 0.x content switches, kept as a redaction so an upgrade never starts sending content that
  // a project had turned off.
  const legacyRedaction: SpanExportPolicy[] =
    dropInputs || dropOutputs
      ? [{ span: () => ({ redact: true, inputs: dropInputs, outputs: dropOutputs }) }]
      : [];

  return otelIntegration({
    exportPolicy: [...[exportPolicy ?? []].flat(), ...legacyRedaction],
    runtimeContext(input) {
      // Scheduled runs and service callers have runtime or service principals; only a person is
      // a user, and the person who started the session stays the user when a service continues it.
      const { current, initiator } = input.session.auth;
      const user = [current, initiator].find((auth) => auth?.principalType === "user");

      const context: Record<string, NonNullable<RuntimeContext>[string]> = user
        ? { "user.id": user.principalId }
        : {};

      try {
        Object.assign(context, runtimeContext?.(input));
      } catch (error) {
        reportError(processorOptions.onError, error);
      }

      return Object.keys(context).length > 0 ? context : undefined;
    },
    spanProcessors: [
      new TelemetrySpanProcessor({
        ...processorOptions,
        spanFilter:
          processorOptions.spanFilter ?? ((span) => isAiScope(span.instrumentationScope.name)),
      }),
    ],
  });
}
