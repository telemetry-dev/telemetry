import { type Attributes, type Span, SpanKind, SpanStatusCode } from "@opentelemetry/api";
import {
  createGenerationEmitter,
  type GenerationEmitter,
  type GenerationEmitterOverrides,
} from "@telemetry-dev/otel";

import { resolveConfig, type ResolvedConfig, type TelemetryDevOptions } from "./config.ts";
import { failureRecord, reportTelemetryError } from "./shared.ts";

export type Callable = (...args: never[]) => unknown;

interface CallSpan {
  span: Span;
  attrs: Attributes;
  startedAt: number;
}

/**
 * Wraps fn so that each call records a span, its duration, and the token counts among its result
 * attributes. The caller gets fn's own value or error, whatever telemetry does.
 */
export function wrapCall<F extends Callable>(
  fn: F,
  call: {
    spanName: string;
    failureText: string;
    startAttributes: (args: readonly unknown[]) => Attributes;
    resultAttributes: (result: unknown, args: readonly unknown[]) => Attributes;
  },
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F {
  const recorder = callRecorder(call.failureText, options, overrides);

  if (!recorder) return fn;
  const { emitter, attempt, start, end } = recorder;

  return ((...args: Parameters<F>) => {
    const started = start(call.spanName, () => call.startAttributes(args));

    if (!started) return fn(...args) as ReturnType<F>;
    const { span, attrs } = started;

    const succeed = (result: unknown) => {
      let resultAttrs: Attributes = {};
      attempt(() => {
        resultAttrs = call.resultAttributes(result, args);
        span.setAttributes(resultAttrs);
      });
      const inputTokens = resultAttrs["gen_ai.usage.input_tokens"];
      const outputTokens = resultAttrs["gen_ai.usage.output_tokens"];

      if (typeof inputTokens === "number")
        attempt(() => emitter.recordTokens("input", inputTokens, attrs));

      if (typeof outputTokens === "number")
        attempt(() => emitter.recordTokens("output", outputTokens, attrs));

      end(started);
    };

    let value: ReturnType<F>;

    try {
      value = fn(...args) as ReturnType<F>;
    } catch (error) {
      end(started, { error });
      throw error;
    }

    if (typeof dataProperty(value, "then") === "function") {
      return Promise.resolve(value).then(
        (result) => {
          succeed(result);

          return result;
        },
        (error) => {
          end(started, { error });
          throw error;
        },
      ) as ReturnType<F>;
    }

    succeed(value);

    return value;
  }) as F;
}

/** Records the calls of one wrapped function. Undefined when the function must stay unwrapped. */
export function callRecorder(
  failureText: string,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
) {
  let config: ResolvedConfig;
  let emitter: GenerationEmitter;
  let onError = dataProperty(options, "onError") as TelemetryDevOptions["onError"];

  try {
    config = resolveConfig(options);

    if (!config.apiKey) return undefined;
    onError = config.onError;
    emitter = createGenerationEmitter({ ...config, sdkName: "@telemetry-dev/ai-sdk" }, overrides);
  } catch (error) {
    reportTelemetryError(onError, error);

    return undefined;
  }

  const attempt = (step: () => void) => {
    try {
      step();
    } catch (cause) {
      reportTelemetryError(onError, cause);
    }
  };

  /** Undefined when the span cannot start: the call then runs without telemetry. */
  const start = (name: string, attributes: () => Attributes): CallSpan | undefined => {
    try {
      const startedAt = performance.now();
      const attrs = attributes();
      const span = emitter.tracer.startSpan(name, { kind: SpanKind.CLIENT, attributes: attrs });

      return { span, attrs, startedAt };
    } catch (error) {
      reportTelemetryError(onError, error);

      return undefined;
    }
  };

  /** `failure` holds the error in an object because a call can fail with undefined. */
  const end = ({ span, attrs, startedAt }: CallSpan, failure?: { error: unknown }) => {
    if (failure) {
      attempt(() => {
        const { errorType, message, exception } = failureRecord(config, failure.error, failureText);
        attempt(() => span.setAttribute("error.type", errorType));
        attempt(() => span.setStatus({ code: SpanStatusCode.ERROR, message }));
        attempt(() => span.recordException(exception));
      });
    }

    attempt(() => span.end());
    attempt(() => emitter.recordDuration((performance.now() - startedAt) / 1000, attrs));
    attempt(() => {
      void emitter.flush([span]).catch((cause) => reportTelemetryError(onError, cause));
    });
  };

  return { config, emitter, attempt, start, end };
}

/** Reads a property without running a getter of the app's or the provider's object. */
export function dataProperty(value: unknown, key: PropertyKey): unknown {
  if ((typeof value !== "object" && typeof value !== "function") || value === null)
    return undefined;

  try {
    let current: object | null = value;

    while (current) {
      const descriptor = Object.getOwnPropertyDescriptor(current, key);

      if (descriptor) return "value" in descriptor ? descriptor.value : undefined;
      current = Object.getPrototypeOf(current);
    }
  } catch {
    return undefined;
  }

  return undefined;
}
