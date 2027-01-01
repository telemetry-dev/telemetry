import {
  type Attributes,
  type Context,
  context as otelContext,
  ROOT_CONTEXT,
  type Span,
  SpanKind,
  SpanStatusCode,
  trace,
} from "@opentelemetry/api";
import type {
  AbortInfo,
  AfterToolCallInfo,
  ChatMiddleware,
  ChatMiddlewareConfig,
  ChatMiddlewareContext,
  ErrorInfo,
  FinishInfo,
  TokenUsage,
  ToolCallHookContext,
  ToolPhaseCompleteInfo,
  UsageInfo,
} from "@tanstack/ai";
import {
  createGenerationEmitter,
  type GenerationEmitterOverrides,
  jsonAttr,
  omitUndefined,
  withSessionParent,
} from "@telemetry-dev/otel";

import { resolveConfig, type TelemetryDevOptions } from "./config.ts";
import { errorDetails } from "./errors.ts";
import { inputTokens, usageAttributes } from "./usage.ts";

const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object";

function readId(value: unknown): string | null {
  if (typeof value === "string") {
    return value.length > 0 ? value : null;
  }

  if (typeof value === "number" || typeof value === "bigint") {
    return value.toString();
  }

  return null;
}

function firstNumber(...candidates: unknown[]): number | undefined {
  return candidates.find((candidate): candidate is number => Number.isFinite(candidate));
}

const SEVERITY_INFO = 9;
const SEVERITY_ERROR = 17;

// Provider-native spellings of the output-token cap, mirrored from TanStack AI's
// `utilities/sampling-keys.ts` (not exported from the package root).
const MAX_TOKENS_KEYS = [
  "max_output_tokens",
  "max_tokens",
  "max_completion_tokens",
  "maxOutputTokens",
  "maxCompletionTokens",
  "maxTokens",
] as const;

// Sampling options live in opaque provider-native `modelOptions`; pick the first numeric value
// among the known spellings (including Ollama's nested `options`) for the gen_ai.request.* attrs.
function samplingAttributes(modelOptions: Record<string, unknown> | undefined): Attributes {
  const sampling = modelOptions ?? {};
  const nested = isObject(sampling["options"]) ? sampling["options"] : undefined;

  return omitUndefined({
    "gen_ai.request.temperature": firstNumber(sampling["temperature"], nested?.["temperature"]),
    "gen_ai.request.top_p": firstNumber(sampling["top_p"], sampling["topP"], nested?.["top_p"]),
    "gen_ai.request.max_tokens": firstNumber(
      ...MAX_TOKENS_KEYS.map((key) => sampling[key]),
      nested?.["num_predict"],
    ),
  });
}

interface IterationState {
  span: Span;
  otelCtx: Context;
  startedAt: Date;
  structured: boolean;
  usage: TokenUsage | null;
  finishReason: string | null;
  responseModel: string | null;
  outputText: string | null;
}

interface RunState {
  rootSpan: Span;
  rootCtx: Context;
  provider: string;
  requestModel: string;
  responseModel: string | null;
  userId: string | null;
  sessionId: string;
  restMetadata: Record<string, unknown>;
  rootInput: string | undefined;
  rootSampling: Attributes;
  rootCaptured: boolean;
  iteration: IterationState | null;
  // Raw JSON from the legacy `chat({ outputSchema })` finalization iteration; preferred over
  // onFinish's `info.content` for the root output (finalization never updates accumulatedContent).
  structuredOutput: string | null;
  openTools: Map<string, Span>;
  childSpans: Span[];
  hasToolSpan: boolean;
  iterationMetrics: Array<{
    durationSec: number;
    inputTokens: number | null;
    outputTokens: number | null;
  }>;
  toolMetrics: Array<{ durationSec: number }>;
}

/** The sum of a token count over the run's iterations, or undefined when no iteration has one. */
function tokenTotal(state: RunState, key: "inputTokens" | "outputTokens"): number | undefined {
  const counts = state.iterationMetrics.map((m) => m[key]).filter((count) => count !== null);

  return counts.length > 0 ? counts.reduce((sum, count) => sum + count, 0) : undefined;
}

/**
 * Build a TanStack AI chat middleware that streams `chat()` runs to telemetry.dev as
 * OpenTelemetry GenAI (`gen_ai.*`) spans + metrics: one root span per `chat()` call (the roots
 * of one session share a trace, see withSessionParent), one CLIENT
 * span per agent-loop iteration, and one span per tool execution. Per-run state is keyed by the
 * middleware context in a WeakMap, so a single `telemetryDev()` instance is safe to share across
 * concurrent and overlapping `chat()` calls (e.g. registered once at module scope).
 */
export function chatTelemetryDev(
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): ChatMiddleware {
  const config = resolveConfig(options);

  // Gate on our own config: with no key, the middleware is inert and never throws.
  if (!config.apiKey) {
    return { name: "telemetry-dev" };
  }

  const onError = config.onError;

  const emitter = createGenerationEmitter(
    {
      ...config,
      sdkName: "@telemetry-dev/tanstack-ai",
      onError: onError
        ? (error) => onError(error instanceof Error ? error : new Error(error))
        : undefined,
    },
    overrides,
  );

  const states = new WeakMap<ChatMiddlewareContext, RunState>();

  const closeIteration = (state: RunState): void => {
    const iteration = state.iteration;

    if (!iteration) return;
    const endedAt = new Date();
    const usage = iteration.usage;
    iteration.span.setAttributes(
      omitUndefined({
        "gen_ai.response.model": iteration.responseModel ?? undefined,
        "gen_ai.response.finish_reasons": iteration.finishReason
          ? [iteration.finishReason]
          : undefined,
        ...usageAttributes(state.provider, usage),
        "gen_ai.output.type": iteration.structured ? "json" : "text",
        "gen_ai.output.messages": jsonAttr(iteration.outputText ?? undefined),
      }),
    );
    iteration.span.end(endedAt);
    state.childSpans.push(iteration.span);
    state.iterationMetrics.push({
      durationSec: Math.max(endedAt.getTime() - iteration.startedAt.getTime(), 0) / 1000,
      inputTokens: inputTokens(state.provider, usage) ?? null,
      outputTokens: usage?.completionTokens ?? null,
    });

    if (iteration.structured && iteration.outputText !== null) {
      state.structuredOutput = iteration.outputText;
    }

    state.iteration = null;
  };

  // Root attributes shared by all three terminal hooks. Rolled-up usage is deliberately NOT set
  // as root gen_ai.usage.* attributes: the ingest sums usage across every span of a trace, so a
  // root rollup would double-count tokens/cost. The rollup lands on the generation.summary event.
  const setRootBaseAttributes = (state: RunState): void => {
    state.rootSpan.setAttributes(
      omitUndefined({
        "gen_ai.operation.name": state.hasToolSpan ? "invoke_agent" : "chat",
        "gen_ai.provider.name": state.provider,
        "gen_ai.request.model": state.requestModel,
        "gen_ai.response.model": state.responseModel ?? undefined,
        "gen_ai.conversation.id": state.sessionId,
        "gen_ai.input.messages": state.rootInput,
        "user.id": state.userId ?? undefined,
        ...state.rootSampling,
      }),
    );

    for (const [key, value] of Object.entries(state.restMetadata)) {
      const attr = jsonAttr(value);

      if (attr !== undefined) {
        state.rootSpan.setAttribute(`td.metadata.${key}`, attr);
      }
    }
  };

  const recordRunMetrics = (state: RunState): void => {
    const metricBase: Attributes = omitUndefined({
      "gen_ai.provider.name": state.provider,
      "gen_ai.request.model": state.requestModel,
      "gen_ai.response.model": state.responseModel ?? undefined,
    });

    for (const m of state.iterationMetrics) {
      const attrs: Attributes = { ...metricBase, "gen_ai.operation.name": "chat" };
      emitter.recordDuration(m.durationSec, attrs);

      if (m.inputTokens !== null) emitter.recordTokens("input", m.inputTokens, attrs);

      if (m.outputTokens !== null) emitter.recordTokens("output", m.outputTokens, attrs);
    }

    for (const t of state.toolMetrics) {
      emitter.recordDuration(t.durationSec, {
        ...metricBase,
        "gen_ai.operation.name": "execute_tool",
      });
    }
  };

  const endRun = (state: RunState, hasError: boolean, message: string): Promise<void> => {
    state.rootSpan.addEvent(
      "generation.summary",
      omitUndefined({
        "log.severity_number": hasError ? SEVERITY_ERROR : SEVERITY_INFO,
        "log.message": message,
        "gen_ai.usage.input_tokens": tokenTotal(state, "inputTokens"),
        "gen_ai.usage.output_tokens": tokenTotal(state, "outputTokens"),
      }),
    );
    state.rootSpan.end();
    recordRunMetrics(state);

    return emitter.flush([state.rootSpan, ...state.childSpans]);
  };

  // Mark every still-open iteration/tool span failed and end it, so the terminal error/abort
  // hooks never leave dangling spans out of the flushed batch.
  const failOpenSpans = (state: RunState, errType: string, message: string): void => {
    for (const span of state.openTools.values()) {
      span.setStatus({ code: SpanStatusCode.ERROR, message });
      span.setAttribute("error.type", errType);
      span.end();
      state.childSpans.push(span);
    }

    state.openTools.clear();

    if (state.iteration) {
      state.iteration.span.setStatus({ code: SpanStatusCode.ERROR, message });
      state.iteration.span.setAttribute("error.type", errType);
      closeIteration(state);
    }
  };

  return {
    name: "telemetry-dev",

    onStart(ctx) {
      try {
        const rawMetadata = ctx.options?.["metadata"];
        const metadata: Record<string, unknown> = isObject(rawMetadata) ? rawMetadata : {};
        const { userId, sessionId: metadataSessionId, ...restMetadata } = metadata;
        const sessionId = readId(metadataSessionId) ?? ctx.threadId;

        // Session-parented: see withSessionParent.
        const rootSpan = emitter.tracer.startSpan(
          "chat",
          { startTime: new Date(), kind: SpanKind.INTERNAL },
          withSessionParent(otelContext.active(), sessionId, config.apiKey),
        );

        states.set(ctx, {
          rootSpan,
          rootCtx: trace.setSpan(ROOT_CONTEXT, rootSpan),
          provider: ctx.provider,
          requestModel: ctx.model,
          responseModel: null,
          userId: readId(userId),
          sessionId,
          restMetadata,
          rootInput: undefined,
          rootSampling: {},
          rootCaptured: false,
          iteration: null,
          structuredOutput: null,
          openTools: new Map(),
          childSpans: [],
          hasToolSpan: false,
          iterationMetrics: [],
          toolMetrics: [],
        });
      } catch (err) {
        onError?.(err);
      }
    },

    onConfig(ctx, chatConfig: ChatMiddlewareConfig) {
      // Both remaining phases are model-call boundaries: `beforeModel` per agent-loop iteration
      // and `structuredOutput` before the legacy finalization call the engine issues for
      // `chat({ outputSchema })` on adapters without native combined support. The latter needs
      // its own span — otherwise its onUsage would overwrite the last iteration's usage.
      if (ctx.phase !== "beforeModel" && ctx.phase !== "structuredOutput") return undefined;

      try {
        const state = states.get(ctx);

        if (!state) return undefined;

        // The previous iteration's span stays open through tool execution and onUsage so tool
        // spans nest under it and usage lands on it. Close it just before the next model call.
        closeIteration(state);

        const inputMessages: Array<{ role: string; content: unknown }> = [];

        for (const prompt of chatConfig.systemPrompts) {
          inputMessages.push({
            role: "system",
            content: typeof prompt === "string" ? prompt : prompt.content,
          });
        }

        for (const message of chatConfig.messages) {
          inputMessages.push({ role: message.role, content: message.content });
        }

        const inputJson = jsonAttr(inputMessages);

        const sampling = samplingAttributes(chatConfig.modelOptions ?? ctx.modelOptions);

        if (!state.rootCaptured) {
          state.rootCaptured = true;
          state.rootInput = inputJson;
          state.rootSampling = sampling;
        }

        const startedAt = new Date();

        const span = emitter.tracer.startSpan(
          "chat",
          {
            startTime: startedAt,
            kind: SpanKind.CLIENT,
            attributes: omitUndefined({
              "gen_ai.operation.name": "chat",
              "gen_ai.provider.name": ctx.provider,
              "gen_ai.request.model": ctx.model,
              "gen_ai.conversation.id": state.sessionId,
              "gen_ai.input.messages": inputJson,
              ...sampling,
            }),
          },
          state.rootCtx,
        );

        state.iteration = {
          span,
          otelCtx: trace.setSpan(state.rootCtx, span),
          startedAt,
          usage: null,
          finishReason: null,
          responseModel: null,
          outputText: null,
          structured: ctx.phase === "structuredOutput",
        };
      } catch (err) {
        onError?.(err);
      }

      return undefined;
    },

    onChunk(ctx, chunk) {
      const event = chunk as {
        type: string;
        name?: string;
        value?: unknown;
        finishReason?: string;
        model?: string;
        usage?: TokenUsage;
      };

      if (event.type !== "RUN_FINISHED" && event.type !== "CUSTOM") return undefined;

      try {
        const state = states.get(ctx);
        const iteration = state?.iteration;

        if (!state || !iteration) return undefined;

        if (event.type === "CUSTOM") {
          // The finalization stream reports its JSON via this event; `ctx.accumulatedContent`
          // still holds the agent loop's text, so this is the structured span's only output.
          if (iteration.structured && event.name === "structured-output.complete") {
            const raw = (event.value as { raw?: unknown } | null | undefined)?.raw;

            if (typeof raw === "string") iteration.outputText = raw;
          }

          return undefined;
        }

        iteration.finishReason = event.finishReason ?? null;

        if (event.model) {
          iteration.responseModel = event.model;
          state.responseModel = event.model;
        }

        if (event.usage) iteration.usage = event.usage;

        if (!iteration.structured) {
          iteration.outputText = ctx.accumulatedContent.length > 0 ? ctx.accumulatedContent : null;
        }
      } catch (err) {
        onError?.(err);
      }

      return undefined;
    },

    onUsage(ctx, usage: UsageInfo) {
      const state = states.get(ctx);

      if (state?.iteration) state.iteration.usage = usage;
    },

    onBeforeToolCall(ctx, hookCtx: ToolCallHookContext) {
      try {
        const state = states.get(ctx);

        if (!state) return undefined;

        const span = emitter.tracer.startSpan(
          "execute_tool",
          {
            startTime: new Date(),
            kind: SpanKind.INTERNAL,
            attributes: omitUndefined({
              "gen_ai.operation.name": "execute_tool",
              "gen_ai.tool.name": hookCtx.toolName,
              "gen_ai.tool.call.id": hookCtx.toolCallId,
              "gen_ai.conversation.id": state.sessionId,
              "gen_ai.tool.call.arguments": jsonAttr(hookCtx.args ?? null),
            }),
          },
          state.iteration?.otelCtx ?? state.rootCtx,
        );

        state.openTools.set(hookCtx.toolCallId, span);
        state.hasToolSpan = true;
      } catch (err) {
        onError?.(err);
      }

      return undefined;
    },

    onAfterToolCall(ctx, info: AfterToolCallInfo) {
      try {
        const state = states.get(ctx);
        const span = state?.openTools.get(info.toolCallId);

        if (!state || !span) return;
        state.openTools.delete(info.toolCallId);

        if (info.ok) {
          const result = jsonAttr(info.result ?? null);

          if (result !== undefined) {
            span.setAttribute("gen_ai.tool.call.result", result);
          }
        } else {
          const { type: errType, message } = errorDetails(info.error, "tool_error");
          span.setStatus({ code: SpanStatusCode.ERROR });
          span.setAttribute("error.type", errType);
          span.addEvent("exception", {
            "exception.type": errType,
            "exception.message": message,
            "log.severity_number": SEVERITY_ERROR,
          });
        }

        span.end();
        state.childSpans.push(span);
        state.toolMetrics.push({ durationSec: Math.max(info.duration, 0) / 1000 });
      } catch (err) {
        onError?.(err);
      }
    },

    async onToolPhaseComplete(ctx, info: ToolPhaseCompleteInfo) {
      // Ordinary tool phases finalize through the terminal hooks; only the wait path needs us.
      if (info.needsApproval.length === 0 && info.needsClientExecution.length === 0) return;

      try {
        const state = states.get(ctx);

        if (!state) return;
        states.delete(ctx);

        // The engine parks in toolPhase "wait" (user approval / client-side tool execution) and
        // never fires onFinish/onError/onAbort for this invocation — the resumed call is a new
        // chat() with a fresh ctx. Treat this as a terminal hook: close everything and flush,
        // otherwise the whole run's spans leak unexported.
        for (const span of state.openTools.values()) {
          span.end();
          state.childSpans.push(span);
        }

        state.openTools.clear();
        const finishReason = state.iteration?.finishReason ?? "tool_calls";
        closeIteration(state);

        // The model requested tools even when none executed server-side (approval-gated and
        // client tools never reach onBeforeToolCall), so this run is an agent invocation.
        state.hasToolSpan = true;
        setRootBaseAttributes(state);
        state.rootSpan.setAttributes(
          omitUndefined({
            "gen_ai.output.messages": jsonAttr(
              ctx.accumulatedContent.length > 0 ? ctx.accumulatedContent : undefined,
            ),
            "gen_ai.response.finish_reasons": [finishReason],
          }),
        );

        const waitingTools = [...info.needsApproval, ...info.needsClientExecution]
          .map((t) => t.toolName)
          .join(", ");

        await endRun(state, false, `Generation paused awaiting tools (${waitingTools})`);
      } catch (err) {
        onError?.(err);
      }
    },

    async onFinish(ctx, info: FinishInfo) {
      try {
        const state = states.get(ctx);

        if (!state) return;
        states.delete(ctx);

        // Close any tool spans that never received onAfterToolCall before the iteration span, so
        // the hierarchy ends depth-first and nothing dangles out of the flushed batch.
        for (const span of state.openTools.values()) {
          span.end();
          state.childSpans.push(span);
        }

        state.openTools.clear();
        closeIteration(state);

        setRootBaseAttributes(state);
        state.rootSpan.setAttributes(
          omitUndefined({
            "gen_ai.output.messages": jsonAttr(state.structuredOutput ?? info.content),
            "gen_ai.response.finish_reasons": info.finishReason ? [info.finishReason] : undefined,
          }),
        );

        const finishReason = info.finishReason ?? "unknown";
        const inputTotal = tokenTotal(state, "inputTokens");
        const outputTotal = tokenTotal(state, "outputTokens");
        const tokenParts: string[] = [];

        if (inputTotal !== undefined) tokenParts.push(`${inputTotal} in`);

        if (outputTotal !== undefined) tokenParts.push(`${outputTotal} out`);

        const tokenText = tokenParts.length > 0 ? `: ${tokenParts.join(" / ")} tokens` : "";
        await endRun(state, false, `Generation completed (${finishReason})${tokenText}`);
      } catch (err) {
        onError?.(err);
      }
    },

    async onError(ctx, info: ErrorInfo) {
      try {
        const state = states.get(ctx);

        if (!state) return;
        states.delete(ctx);

        const { type: errType, message } = errorDetails(info.error);
        failOpenSpans(state, errType, message);

        setRootBaseAttributes(state);
        state.rootSpan.setStatus({ code: SpanStatusCode.ERROR, message });
        state.rootSpan.setAttribute("error.type", errType);
        state.rootSpan.addEvent("exception", {
          "exception.type": errType,
          "exception.message": message,
          "log.severity_number": SEVERITY_ERROR,
        });
        await endRun(state, true, `Generation failed (${errType})`);
      } catch (err) {
        onError?.(err);
      }
    },

    async onAbort(ctx, info: AbortInfo) {
      try {
        const state = states.get(ctx);

        if (!state) return;
        states.delete(ctx);

        const message = info.reason ?? "cancelled";
        failOpenSpans(state, "cancelled", message);

        setRootBaseAttributes(state);
        state.rootSpan.setStatus({ code: SpanStatusCode.ERROR, message });
        state.rootSpan.setAttribute("error.type", "cancelled");
        state.rootSpan.setAttribute("gen_ai.response.finish_reasons", ["cancelled"]);
        await endRun(state, true, `Generation cancelled (${message})`);
      } catch (err) {
        onError?.(err);
      }
    },
  };
}
