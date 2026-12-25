import {
  type Attributes,
  type Context,
  context as otelContext,
  type Span,
  SpanKind,
  SpanStatusCode,
  trace,
} from "@opentelemetry/api";
import {
  createGenerationEmitter,
  errorTypeOf,
  type GenerationEmitter,
  type GenerationEmitterOverrides,
  jsonAttr,
  omitUndefined,
  withSessionParent,
} from "@telemetry-dev/otel";

import { resolveConfig, type ResolvedConfig, type TelemetryDevOptions } from "./config.ts";
import {
  contentAttr,
  providerLabel,
  reportTelemetryError,
  readId,
  SEVERITY_ERROR,
  SEVERITY_INFO,
  SEVERITY_WARN,
  type TelemetryDevEvent,
  type JsonValue,
  type ToolDefinition,
  toolDefinitionsAttr,
} from "./shared.ts";

type TelemetryDevHook = (event: TelemetryDevEvent) => void | PromiseLike<void>;

/**
 * The integration object returned by the root entry's `telemetryDev()`. Structurally satisfies
 * the ai@7 `Telemetry` interface without importing it (the type does not exist in ai@6).
 * `onStepFinish` is deliberately not implemented: ai@7 fans step-end out to both `onStepEnd` and
 * the deprecated `onStepFinish`, so implementing both would double every step span.
 */
export interface TelemetryDevIntegration {
  onStart?: TelemetryDevHook;
  onStepStart?: TelemetryDevHook;
  onLanguageModelCallStart?: TelemetryDevHook;
  onLanguageModelCallEnd?: TelemetryDevHook;
  onStepEnd?: TelemetryDevHook;
  onToolExecutionStart?: TelemetryDevHook;
  onToolExecutionEnd?: TelemetryDevHook;
  onObjectStepStart?: TelemetryDevHook;
  onObjectStepEnd?: TelemetryDevHook;
  onEmbedStart?: TelemetryDevHook;
  onEmbedEnd?: TelemetryDevHook;
  onRerankStart?: TelemetryDevHook;
  onRerankEnd?: TelemetryDevHook;
  experimental_onEvaluateStart?: TelemetryDevHook;
  experimental_onEvaluationModelCallStart?: TelemetryDevHook;
  experimental_onEvaluationModelCallEnd?: TelemetryDevHook;
  experimental_onEvaluateEnd?: TelemetryDevHook;
  // Context wrappers: run the provider model call / tool execute function inside this
  // integration's span context, so auto-instrumented provider requests parent to the step span
  // and nested AI SDK calls made inside tools parent to the tool span. Params are minimal
  // supertypes of ai@7's (contravariance keeps the object assignable to `Telemetry`).
  executeLanguageModelCall?: <T>(options: {
    callId: string;
    execute: () => PromiseLike<T>;
  }) => PromiseLike<T>;
  executeTool?: <T>(options: {
    callId: string;
    toolCallId: string;
    execute: () => PromiseLike<T>;
  }) => PromiseLike<T>;
  onEnd?: TelemetryDevHook;
  onAbort?: TelemetryDevHook;
  onError?: (cause: unknown) => void | PromiseLike<void>;
}

/**
 * Build the Vercel AI SDK telemetry integration for ai@7. Streams generateText / streamText /
 * Agent / generateObject / streamObject / embed / embedMany / rerank / evaluate runs to telemetry.dev as
 * OpenTelemetry GenAI (`gen_ai.*`) spans + metrics. State is keyed by the SDK's per-call
 * `callId`, so a single instance — including one registered globally via `registerTelemetry` —
 * is safe across overlapping concurrent generations. On ai@6, use the `./v6` entry instead.
 */
export function telemetryDev(
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): TelemetryDevIntegration {
  const config = resolveConfig(options);

  // Gate on our own config: with no key, every hook is a no-op (the SDK fires hooks regardless of
  // telemetry.isEnabled and swallows any thrown errors).
  if (!config.apiKey) {
    return {};
  }

  return createV7Hooks(
    config,
    createGenerationEmitter({ ...config, sdkName: "@telemetry-dev/ai-sdk" }, overrides),
  );
}

// Structural shapes of the ai@7 telemetry events the v7 hooks read, grounded in
// vercel/ai@7.0.111 (packages/ai/src/generate-text/*, generate-object/structured-output-events,
// embed/embed-events, rerank/rerank-events, evaluate/evaluate-events). Declared locally so the
// emitted types never import from `ai`.

interface V7Usage {
  inputTokens?: number;
  outputTokens?: number;
  inputTokenDetails?: { cacheReadTokens?: number; cacheWriteTokens?: number };
  outputTokenDetails?: { reasoningTokens?: number };
}

interface V7StartEvent {
  callId: string;
  operationId: string;
  provider: string;
  modelId: string;
  // Merged into every event by the ai@7 dispatcher from the call's `telemetry` options.
  functionId?: string;
  recordInputs?: boolean;
  recordOutputs?: boolean;
  // Text ops (StandardizedPrompt): the v6 `system`/`prompt` are folded into these.
  instructions?: JsonValue;
  // Object ops keep the split fields.
  system?: JsonValue;
  prompt?: JsonValue;
  messages?: JsonValue;
  // Already filtered by the SDK per `telemetry.includeRuntimeContext`; text ops only.
  runtimeContext?: Record<string, JsonValue>;
  temperature?: number;
  topP?: number;
  topK?: number;
  maxOutputTokens?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  stopSequences?: string[];
  seed?: number;
  toolChoice?: JsonValue;
  // Embed ops.
  value?: JsonValue;
  // Rerank ops.
  documents?: JsonValue;
  query?: string;
}

interface V7StepStartEvent {
  callId: string;
  provider: string;
  modelId: string;
  stepNumber: number;
  // The step's instructions: the call's, or a prepareStep override.
  instructions?: JsonValue;
  messages?: JsonValue;
  runtimeContext?: Record<string, JsonValue>;
}

// LanguageModelCallStartEvent: `tools` are the step's prepared tools (LanguageModelV4 function
// tools with a JSON Schema `inputSchema`, and provider tools with an `id`).
interface V7LanguageModelCallStartEvent {
  callId: string;
  tools?: ReadonlyArray<Record<string, JsonValue>>;
}

interface V7Performance {
  stepTimeMs?: number;
  responseTimeMs?: number;
  timeToFirstOutputMs?: number;
  toolExecutionMs?: Record<string, number>;
}

// StepResult: the onStepEnd event IS the step result.
interface V7StepEndEvent {
  callId: string;
  stepNumber: number;
  model: { provider: string; modelId: string };
  content?: ReadonlyArray<V7LanguageModelContentPart>;
  text?: string;
  finishReason?: string;
  response?: { id?: string; modelId?: string };
  usage: V7Usage;
  performance?: V7Performance;
  warnings?: Array<Record<string, JsonValue>>;
  runtimeContext?: Record<string, JsonValue>;
}

interface V7LanguageModelContentPart {
  type: string;
  approvalId?: string;
  approved?: boolean;
  isAutomatic?: boolean;
  toolCallId?: string;
  toolName?: string;
  toolCall?: V7LanguageModelContentPart;
  input?: unknown;
  output?: unknown;
  error?: unknown;
  invalid?: boolean;
  providerExecuted?: boolean;
  preliminary?: boolean;
  dynamic?: boolean;
}

interface V7LanguageModelCallEndEvent {
  callId: string;
  content: ReadonlyArray<V7LanguageModelContentPart>;
}

interface ProviderToolIdentity {
  toolCallId: string;
  toolName: string;
}

interface BlockedProviderToolCall extends ProviderToolIdentity {
  contentIndex: number | undefined;
  occurrenceIndex: number | undefined;
}

interface ProviderToolFailure {
  errorType: string;
  message: string;
}

type ProviderToolOutput =
  | { type: "tool-result"; result?: string }
  | { type: "tool-error"; failure: ProviderToolFailure };

interface ProviderToolCallState extends ProviderToolIdentity {
  parentCtx: Context;
  stepNumber: number | null;
  occurrenceIndex: number | undefined;
  confirmed: boolean;
  arguments?: string;
  invalidFailure?: ProviderToolFailure;
  output?: ProviderToolOutput;
  outputObservedAt?: Date;
}

interface V7ToolCall {
  toolCallId: string;
  toolName: string;
  input?: JsonValue;
}

interface V7ToolExecutionStartEvent {
  callId: string;
  toolCall: V7ToolCall;
}

interface V7ToolExecutionEndEvent {
  callId: string;
  toolCall: V7ToolCall;
  toolExecutionMs: number;
  toolOutput:
    | { type: "tool-result"; output?: JsonValue }
    | { type: "tool-error"; error?: JsonValue };
}

interface V7ObjectStepStartEvent {
  callId: string;
  provider?: string;
  modelId?: string;
  promptMessages?: JsonValue;
}

interface V7ObjectStepEndEvent {
  callId: string;
  finishReason?: string;
  response?: { id?: string; modelId?: string };
  usage: V7Usage;
  objectText?: string;
  msToFirstChunk?: number;
}

interface V7EmbedCallStartEvent {
  callId: string;
  embedCallId: string;
  provider?: string;
  modelId?: string;
}

interface V7EmbedCallEndEvent {
  callId: string;
  embedCallId: string;
  usage?: { tokens?: number };
}

// onEnd fires for every operation type; the fields populated depend on the stored op kind.
interface V7EndEvent {
  callId: string;
  // Text ops: usage is aggregated across steps.
  finishReason?: string;
  text?: string;
  usage?: V7Usage & { tokens?: number };
  // Object ops. `error` carries streamObject parse/schema-validation failures (generateObject
  // throws instead), possibly with a non-error finishReason like "stop".
  object?: JsonValue;
  error?: JsonValue;
  ranking?: JsonValue;
  response?: { modelId?: string };
  runtimeContext?: Record<string, JsonValue>;
}

interface V7EvaluateStartEvent {
  callId: string;
  provider: string;
  modelId: string;
  functionId?: string;
  recordInputs?: boolean;
  recordOutputs?: boolean;
  runtimeContext?: Record<string, JsonValue>;
  state?: JsonValue;
  questions?: JsonValue;
}

interface V7EvaluationModelCallEndEvent {
  callId: string;
  answers?: JsonValue;
  usage?: V7Usage;
  response?: { id?: string; modelId?: string; timestamp?: Date };
}

interface V7EvaluateEndEvent extends V7EvaluateStartEvent {
  answers?: JsonValue;
  usage?: V7Usage;
  response?: { id?: string; modelId?: string; timestamp?: Date };
}

// The ai@7 `callId` correlation key, when the event carries one (every v7 event does; no v6
// event has the field).
const callIdOf = (event: TelemetryDevEvent): string | undefined =>
  "callId" in event && event.callId?.constructor === String ? String(event.callId) : undefined;

type OpKind = "text" | "object" | "embed" | "rerank" | "evaluate";

/** A provider tool takes its provider's id, such as `anthropic.web_search_20250305`, as type. */
function preparedToolDefinitions(
  tools: ReadonlyArray<Record<string, JsonValue>> | undefined,
): ToolDefinition[] {
  return (tools ?? []).flatMap((tool) => {
    const name = tool.name;

    if (typeof name !== "string") return [];

    if (tool.type === "provider") {
      return [{ type: typeof tool.id === "string" ? tool.id : "provider", name }];
    }

    return [
      {
        type: "function",
        name,
        description: typeof tool.description === "string" ? tool.description : undefined,
        parameters: tool.inputSchema,
      },
    ];
  });
}

const opKindOf = (operationId: string): OpKind => {
  switch (operationId) {
    case "ai.generateObject":
    case "ai.streamObject":
      return "object";
    case "ai.embed":
    case "ai.embedMany":
      return "embed";
    case "ai.rerank":
      return "rerank";
    default:
      return "text";
  }
};

const ROOT_NAME_BY_KIND = {
  text: "chat",
  object: "chat",
  embed: "embeddings",
  rerank: "rerank",
  evaluate: "evaluate",
} satisfies Record<OpKind, string>;

interface StepState {
  span: Span;
  ctx: Context;
  startedAt: Date;
  instructions?: JsonValue;
  messages?: JsonValue;
  open: boolean;
}

interface StepMetric {
  operation: string;
  durationSec: number;
  inputTokens: number | null;
  outputTokens: number | null;
  provider: string;
  requestModel: string;
  responseModel: string | null;
}

interface CallState {
  opKind: OpKind;
  rootSpan: Span;
  rootCtx: Context;
  rootStartedAt: Date;
  provider: string;
  model: string;
  responseModel: string | null;
  userId: string | null;
  sessionId: string | null;
  restMetadata: Record<string, JsonValue> | undefined;
  recordInputs: boolean;
  recordOutputs: boolean;
  rootInput: JsonValue;
  samplingAttributes: Attributes;
  steps: Map<number, StepState>;
  currentStepNumber: number | null;
  toolStarts: Map<string, { toolCall: V7ToolCall; startedAt: Date }>;
  // Tool spans opened by the executeTool wrapper, keyed by toolCallId; consumed at
  // onToolExecutionEnd (or closed by closeOpenChildSpans on failure/abort).
  toolSpans: Map<string, { span: Span; startedAt: Date }>;
  childSpans: Span[];
  hasToolSpan: boolean;
  // Ordered observations: duplicate IDs are valid; results and approvals bind to the newest unmatched call.
  providerToolCalls: ProviderToolCallState[];
  providerToolInputs: Map<string, string | undefined>;
  stepMetrics: StepMetric[];
  toolMetrics: Array<{ durationSec: number }>;
  objectStep: { span: Span; startedAt: Date } | undefined;
  embedSpans: Map<string, { span: Span; startedAt: Date }>;
  rerankSpan: { span: Span; startedAt: Date } | undefined;
  evaluationSpan: { span: Span; startedAt: Date } | undefined;
}

/**
 * The ai@7 hook set: state is keyed by the per-call `callId`, so one instance safely observes
 * overlapping concurrent generations (each call gets its own trace, flushed independently at
 * onEnd/onError/onAbort). The emitted span/metric shape intentionally matches the v6 path so
 * ingest and the UI see a single format.
 */
function createV7Hooks(
  config: ResolvedConfig,
  emitter: GenerationEmitter,
): TelemetryDevIntegration {
  const onError = config.onError;
  const calls = new Map<string, CallState>();
  const maskedAttr = (key: string, value: unknown) => contentAttr(config, key, value);

  const conversationAttributes = (state: CallState): Attributes =>
    state.sessionId ? { "gen_ai.conversation.id": state.sessionId } : {};

  const stateOf = (event: TelemetryDevEvent): CallState | undefined => {
    const callId = callIdOf(event);

    return callId === undefined ? undefined : calls.get(callId);
  };

  const readRuntimeContext = (runtimeContext: Record<string, JsonValue> | undefined) => {
    const userId = readId(runtimeContext?.userId);
    const sessionId = readId(runtimeContext?.sessionId);
    let restMetadata: Record<string, JsonValue> | undefined;

    if (runtimeContext) {
      const rest: Record<string, JsonValue> = {};

      for (const [key, value] of Object.entries(runtimeContext)) {
        if (key !== "userId" && key !== "sessionId") {
          rest[key] = value;
        }
      }

      restMetadata = Object.keys(rest).length > 0 ? rest : undefined;
    }

    return { userId, sessionId, restMetadata };
  };

  const applyRuntimeContext = (
    state: CallState,
    runtimeContext: Record<string, JsonValue> | undefined,
  ) => {
    if (runtimeContext === undefined) return;
    const next = readRuntimeContext(runtimeContext);
    state.userId = next.userId;
    state.restMetadata = next.restMetadata;
  };

  const toolCallAttributes = (state: CallState, toolCall: V7ToolCall): Attributes =>
    omitUndefined({
      "gen_ai.operation.name": "execute_tool",
      "gen_ai.tool.name": toolCall.toolName,
      "gen_ai.tool.call.id": toolCall.toolCallId,
      ...conversationAttributes(state),
      "gen_ai.tool.call.arguments": state.recordInputs
        ? maskedAttr("gen_ai.tool.call.arguments", toolCall.input)
        : undefined,
    });

  // Base identity attributes for the root span; shared by the onEnd/onError/onAbort exits so a
  // failed or aborted call is attributed (provider/model/user/session/metadata) like a completed
  // one.
  const rootBaseAttributes = (state: CallState): Attributes => {
    const attributes = omitUndefined({
      "gen_ai.provider.name": state.provider,
      "gen_ai.request.model": state.model,
      "gen_ai.response.model": state.responseModel ?? undefined,
      ...conversationAttributes(state),
      "gen_ai.input.messages": state.recordInputs
        ? maskedAttr("gen_ai.input.messages", state.rootInput)
        : undefined,
      "user.id": state.userId ?? undefined,
      ...state.samplingAttributes,
    });

    if (state.restMetadata) {
      for (const [key, value] of Object.entries(state.restMetadata)) {
        const attr = value?.constructor === String ? String(value) : jsonAttr(value);

        if (attr !== undefined) {
          attributes[`td.metadata.${key}`] = attr;
        }
      }
    }

    return attributes;
  };

  const recordQueuedMetrics = (state: CallState) => {
    for (const s of state.stepMetrics) {
      const stepAttrs: Attributes = omitUndefined({
        "gen_ai.provider.name": s.provider,
        "gen_ai.request.model": s.requestModel,
        "gen_ai.response.model": s.responseModel ?? undefined,
        "gen_ai.operation.name": s.operation,
      });

      emitter.recordDuration(s.durationSec, stepAttrs);

      if (s.inputTokens !== null) emitter.recordTokens("input", s.inputTokens, stepAttrs);

      if (s.outputTokens !== null) emitter.recordTokens("output", s.outputTokens, stepAttrs);
    }

    const metricBase: Attributes = omitUndefined({
      "gen_ai.provider.name": state.provider,
      "gen_ai.request.model": state.model,
      "gen_ai.response.model": state.responseModel ?? undefined,
    });

    for (const t of state.toolMetrics) {
      emitter.recordDuration(t.durationSec, {
        ...metricBase,
        "gen_ai.operation.name": "execute_tool",
      });
    }
  };

  const markSpanFailed = (span: Span, errorType: string, message: string, endedAt: Date) => {
    span.setStatus({ code: SpanStatusCode.ERROR });
    span.setAttribute("error.type", errorType);
    span.addEvent("exception", {
      "exception.type": errorType,
      "exception.message": message,
      "log.severity_number": SEVERITY_ERROR,
    });
    span.end(endedAt);
  };

  const detailedErrorMessage = (value: unknown, fallback: string): string => {
    try {
      if (value instanceof Error && value.message.length > 0) return value.message;

      if (typeof value === "string" && value.length > 0) return value;

      if (
        value === null ||
        value === undefined ||
        typeof value === "number" ||
        typeof value === "boolean" ||
        typeof value === "bigint" ||
        typeof value === "symbol"
      ) {
        return String(value);
      }

      if (value !== null && typeof value === "object" && !Array.isArray(value)) {
        const message = (value as { message?: unknown }).message;

        if (typeof message === "string" && message.length > 0) return message;
      }
    } catch {
      return fallback;
    }

    return fallback;
  };

  const failureDetails = (
    value: unknown,
    recordOutputs: boolean,
    errorType = "tool_error",
    fallback = "Tool execution failed",
  ): ProviderToolFailure => {
    try {
      errorType = errorTypeOf(value, errorType);
    } catch {
      return { errorType, message: fallback };
    }

    return {
      errorType,
      message: recordOutputs
        ? (maskedAttr("exception.message", detailedErrorMessage(value, fallback)) ?? fallback)
        : fallback,
    };
  };

  const providerToolResultError = (part: V7LanguageModelContentPart): unknown => {
    if (part.type !== "tool-result") return undefined;

    const result = part.output as {
      type?: unknown;
      serverLabel?: unknown;
      name?: unknown;
      arguments?: unknown;
      error?: unknown;
    } | null;

    if (
      result?.type !== "call" ||
      typeof result.serverLabel !== "string" ||
      typeof result.name !== "string" ||
      typeof result.arguments !== "string" ||
      part.toolName !== `mcp.${result.name}` ||
      result.error == null ||
      result.error === false
    ) {
      return undefined;
    }

    return result.error;
  };

  const providerToolIdentity = (
    part: V7LanguageModelContentPart,
  ): ProviderToolIdentity | undefined =>
    part.toolCallId !== undefined && part.toolName !== undefined
      ? { toolCallId: part.toolCallId, toolName: part.toolName }
      : undefined;

  const sameProviderToolCall = (left: ProviderToolIdentity, right: ProviderToolIdentity) =>
    left.toolCallId === right.toolCallId && left.toolName === right.toolName;

  const providerToolIdentityKey = (identity: ProviderToolIdentity) =>
    JSON.stringify([identity.toolCallId, identity.toolName]);

  const unavailableProviderToolInput = Symbol();

  const rememberProviderToolInputs = (state: CallState, messages: unknown) => {
    if (!state.recordInputs || !Array.isArray(messages)) return;

    const messageCount = messages.length;
    let malformed = false;

    state.providerToolInputs.clear();

    for (let messageIndex = 0; messageIndex < messageCount; messageIndex++) {
      try {
        const value = messages[messageIndex];

        if (value === null || typeof value !== "object") continue;
        const message = value as { role?: unknown; content?: unknown };

        if (message.role !== "assistant" || !Array.isArray(message.content)) continue;
        const contentCount = message.content.length;

        for (let contentIndex = 0; contentIndex < contentCount; contentIndex++) {
          try {
            const content = message.content[contentIndex];

            if (content === null || typeof content !== "object") continue;
            const part = content as V7LanguageModelContentPart;
            const identity = providerToolIdentity(part);

            if (
              part.type === "tool-call" &&
              part.providerExecuted === true &&
              identity !== undefined
            ) {
              let input: unknown = unavailableProviderToolInput;

              try {
                input = part.input;
              } catch {
                input = unavailableProviderToolInput;
              }

              // Rebuild from the current history on every scan: a retained input object can be
              // mutated in place between steps, so a cached serialization goes stale.
              state.providerToolInputs.set(
                providerToolIdentityKey(identity),
                input === unavailableProviderToolInput
                  ? undefined
                  : maskedAttr("gen_ai.tool.call.arguments", input),
              );
            }
          } catch {
            malformed = true;
            continue;
          }
        }
      } catch {
        malformed = true;
        continue;
      }
    }

    if (malformed) state.providerToolInputs.clear();
  };

  const providerToolOutput = (
    state: CallState,
    part: V7LanguageModelContentPart,
  ): ProviderToolOutput => {
    const resultError = providerToolResultError(part);

    if (resultError !== undefined) {
      return {
        type: "tool-error",
        failure: failureDetails(resultError, state.recordOutputs),
      };
    }

    if (part.type === "tool-error") {
      return {
        type: "tool-error",
        failure: failureDetails(part.error, state.recordOutputs),
      };
    }

    return {
      type: "tool-result",
      result: state.recordOutputs ? maskedAttr("gen_ai.tool.call.result", part.output) : undefined,
    };
  };

  const latestProviderToolCall = (state: CallState, output: ProviderToolIdentity) => {
    let latest: ProviderToolCallState | undefined;

    for (let index = state.providerToolCalls.length - 1; index >= 0; index--) {
      const pending = state.providerToolCalls[index]!;

      if (!sameProviderToolCall(pending, output)) continue;

      latest ??= pending;

      if (pending.output === undefined) return pending;
    }

    return latest;
  };

  const removeLatestUnmatchedProviderToolCall = (
    state: CallState,
    toolCall: BlockedProviderToolCall,
    stepNumber: number,
  ) => {
    if (toolCall.occurrenceIndex === undefined) return;

    for (let index = state.providerToolCalls.length - 1; index >= 0; index--) {
      const pending = state.providerToolCalls[index]!;

      if (
        pending.stepNumber === stepNumber &&
        pending.occurrenceIndex === toolCall.occurrenceIndex &&
        pending.output === undefined &&
        sameProviderToolCall(pending, toolCall)
      ) {
        state.providerToolCalls.splice(index, 1);

        return;
      }
    }
  };

  const recordProviderToolSpan = (
    state: CallState,
    pending: ProviderToolCallState,
    endedAt: Date,
  ) => {
    const { toolCallId, toolName, parentCtx, output } = pending;

    const spanTime = pending.outputObservedAt ?? endedAt;

    const span = emitter.tracer.startSpan(
      "execute_tool",
      {
        startTime: spanTime,
        kind: SpanKind.INTERNAL,
        attributes: omitUndefined({
          "gen_ai.operation.name": "execute_tool",
          "gen_ai.tool.name": toolName,
          "gen_ai.tool.call.id": toolCallId,
          "gen_ai.tool.type": "extension",
          ...conversationAttributes(state),
          "gen_ai.tool.call.arguments": pending.arguments,
        }),
      },
      parentCtx,
    );

    if (output?.type === "tool-result") {
      if (output.result !== undefined) span.setAttribute("gen_ai.tool.call.result", output.result);

      span.end(spanTime);
    } else if (output?.type === "tool-error") {
      markSpanFailed(span, output.failure.errorType, output.failure.message, spanTime);
    } else if (pending.invalidFailure) {
      markSpanFailed(
        span,
        pending.invalidFailure.errorType,
        pending.invalidFailure.message,
        spanTime,
      );
    } else {
      span.addEvent("tool.result_unobserved", {
        "log.severity_number": SEVERITY_INFO,
        "log.message": "Provider tool result was not observed",
      });
      span.end(spanTime);
    }

    state.childSpans.push(span);
    state.hasToolSpan = true;
  };

  const providerToolCallsBlockedByApproval = (
    content: ReadonlyArray<V7LanguageModelContentPart>,
  ) => {
    const blockedToolCalls: BlockedProviderToolCall[] = [];
    const matchedApprovalContentIndexes = new Set<number>();
    const providerToolCallCounts = new Map<string, number>();

    const toolCallOccurrences: Array<
      ProviderToolIdentity & {
        contentIndex: number;
        occurrenceIndex: number;
        part: V7LanguageModelContentPart;
        completed: boolean;
      }
    > = [];

    const approvalResponses: Array<{
      approvalId: string;
      approved: boolean;
      toolCall: V7LanguageModelContentPart;
      identity: ProviderToolIdentity;
    }> = [];

    const consumedApprovalResponses = new Set<number>();

    for (const [contentIndex, part] of content.entries()) {
      const identity = providerToolIdentity(part);

      if (part.type === "tool-call" && part.providerExecuted === true && identity !== undefined) {
        const identityKey = providerToolIdentityKey(identity);
        const occurrenceIndex = providerToolCallCounts.get(identityKey) ?? 0;
        providerToolCallCounts.set(identityKey, occurrenceIndex + 1);
        toolCallOccurrences.push({
          ...identity,
          contentIndex,
          occurrenceIndex,
          part,
          completed: false,
        });

        continue;
      }

      if (
        (part.type === "tool-result" || part.type === "tool-error") &&
        part.providerExecuted === true &&
        part.preliminary !== true &&
        identity !== undefined
      ) {
        for (let index = toolCallOccurrences.length - 1; index >= 0; index--) {
          const occurrence = toolCallOccurrences[index]!;

          if (!occurrence.completed && sameProviderToolCall(occurrence, identity)) {
            occurrence.completed = true;
            break;
          }
        }

        continue;
      }

      const approvalToolCall = part.type === "tool-approval-response" ? part.toolCall : undefined;

      const approvalIdentity = approvalToolCall
        ? providerToolIdentity(approvalToolCall)
        : undefined;

      if (
        part.approvalId !== undefined &&
        part.approved !== undefined &&
        approvalToolCall !== undefined &&
        approvalIdentity !== undefined
      ) {
        approvalResponses.push({
          approvalId: part.approvalId,
          approved: part.approved,
          toolCall: approvalToolCall,
          identity: approvalIdentity,
        });
      }
    }

    for (const [approvalIndex, part] of content.entries()) {
      const toolCall = part.type === "tool-approval-request" ? part.toolCall : undefined;
      const identity = toolCall ? providerToolIdentity(toolCall) : undefined;

      if (toolCall?.providerExecuted !== true || identity === undefined) continue;

      let responseIndex = -1;

      if (part.isAutomatic === true && part.approvalId !== undefined) {
        responseIndex = approvalResponses.findIndex(
          (response, index) =>
            !consumedApprovalResponses.has(index) &&
            response.approvalId === part.approvalId &&
            response.toolCall === toolCall,
        );

        if (responseIndex === -1) {
          responseIndex = approvalResponses.findIndex(
            (response, index) =>
              !consumedApprovalResponses.has(index) &&
              response.approvalId === part.approvalId &&
              sameProviderToolCall(response.identity, identity),
          );
        }
      }

      const automaticallyApproved =
        responseIndex !== -1 && approvalResponses[responseIndex]!.approved;

      if (responseIndex !== -1) {
        consumedApprovalResponses.add(responseIndex);
      }

      let occurrence = toolCallOccurrences.find(
        (candidate) =>
          candidate.contentIndex < approvalIndex &&
          !matchedApprovalContentIndexes.has(candidate.contentIndex) &&
          candidate.part === toolCall,
      );

      occurrence ??= toolCallOccurrences.find(
        (candidate) =>
          candidate.contentIndex < approvalIndex &&
          (automaticallyApproved || !candidate.completed) &&
          !matchedApprovalContentIndexes.has(candidate.contentIndex) &&
          sameProviderToolCall(candidate, identity),
      );

      occurrence ??= toolCallOccurrences.find(
        (candidate) =>
          candidate.contentIndex < approvalIndex &&
          !matchedApprovalContentIndexes.has(candidate.contentIndex) &&
          sameProviderToolCall(candidate, identity),
      );

      if (occurrence) matchedApprovalContentIndexes.add(occurrence.contentIndex);

      if (automaticallyApproved) continue;

      blockedToolCalls.push({
        ...identity,
        contentIndex: occurrence?.contentIndex,
        occurrenceIndex: occurrence?.occurrenceIndex,
      });
    }

    return blockedToolCalls;
  };

  const recordProviderToolSpans = (
    state: CallState,
    content: ReadonlyArray<V7LanguageModelContentPart>,
    blockedToolCalls = providerToolCallsBlockedByApproval(content),
  ) => {
    const outputObservedAt = new Date();
    const providerToolCallCounts = new Map<string, number>();

    for (const [contentIndex, part] of content.entries()) {
      const identity = providerToolIdentity(part);

      if (part.type === "tool-call" && part.providerExecuted === true && identity !== undefined) {
        const identityKey = providerToolIdentityKey(identity);
        const occurrenceIndex = providerToolCallCounts.get(identityKey) ?? 0;
        providerToolCallCounts.set(identityKey, occurrenceIndex + 1);

        if (blockedToolCalls.some((blocked) => blocked.contentIndex === contentIndex)) continue;

        const parentCtx =
          (state.currentStepNumber != null
            ? state.steps.get(state.currentStepNumber)?.ctx
            : undefined) ?? state.rootCtx;

        state.providerToolCalls.push({
          ...identity,
          parentCtx,
          stepNumber: state.currentStepNumber,
          occurrenceIndex,
          confirmed: false,
          arguments: state.recordInputs
            ? maskedAttr("gen_ai.tool.call.arguments", part.input)
            : undefined,
          invalidFailure:
            part.invalid === true
              ? failureDetails(part.error, state.recordInputs && state.recordOutputs)
              : undefined,
        });

        continue;
      }

      if (
        (part.type !== "tool-error" && part.type !== "tool-result") ||
        part.providerExecuted !== true ||
        part.preliminary === true ||
        identity === undefined
      ) {
        continue;
      }

      const parentCtx =
        (state.currentStepNumber != null
          ? state.steps.get(state.currentStepNumber)?.ctx
          : undefined) ?? state.rootCtx;

      let pending = latestProviderToolCall(state, identity);

      if (!pending) {
        pending = {
          ...identity,
          parentCtx,
          stepNumber: state.currentStepNumber,
          occurrenceIndex: undefined,
          confirmed: false,
          // History stands in only for a missing input, never for one the mask omitted.
          arguments: !state.recordInputs
            ? undefined
            : part.input !== undefined
              ? maskedAttr("gen_ai.tool.call.arguments", part.input)
              : state.providerToolInputs.get(providerToolIdentityKey(identity)),
        };
        state.providerToolCalls.push(pending);
      }

      pending.output = providerToolOutput(state, part);
      pending.outputObservedAt = outputObservedAt;
    }
  };

  const closePendingProviderToolSpans = (
    state: CallState,
    endedAt: Date,
    confirmedOnly = false,
  ) => {
    const pendingToolCalls = state.providerToolCalls;

    state.providerToolCalls = [];

    for (const pending of pendingToolCalls) {
      if (confirmedOnly && !pending.confirmed && pending.output === undefined) continue;

      recordProviderToolSpan(state, pending, endedAt);
    }
  };

  // Ends every still-open child span of a call (steps, object step, embed/rerank model calls),
  // optionally marking them failed, and returns them for the final flush.
  const closeOpenChildSpans = (
    state: CallState,
    endedAt: Date,
    failure?: { errorType: string; message: string },
  ) => {
    const close = (span: Span) => {
      if (failure) {
        markSpanFailed(span, failure.errorType, failure.message, endedAt);
      } else {
        span.end(endedAt);
      }

      state.childSpans.push(span);
    };

    for (const step of state.steps.values()) {
      if (step.open) {
        close(step.span);
        step.open = false;
      }
    }

    if (state.objectStep) {
      close(state.objectStep.span);
      state.objectStep = undefined;
    }

    for (const embed of state.embedSpans.values()) {
      close(embed.span);
    }

    state.embedSpans.clear();

    if (state.rerankSpan) {
      close(state.rerankSpan.span);
      state.rerankSpan = undefined;
    }

    if (state.evaluationSpan) {
      close(state.evaluationSpan.span);
      state.evaluationSpan = undefined;
    }

    for (const [toolCallId, tool] of state.toolSpans) {
      const start = state.toolStarts.get(toolCallId);

      if (start) tool.span.setAttributes(toolCallAttributes(state, start.toolCall));
      close(tool.span);
      state.hasToolSpan = true;
    }

    state.toolSpans.clear();
  };

  const finishCall = async (state: CallState, callId: string) => {
    // Before the flush, which rejects when the export fails and onError throws.
    calls.delete(callId);
    recordQueuedMetrics(state);
    await emitter.flush([state.rootSpan, ...state.childSpans]);
  };

  const integration: TelemetryDevIntegration = {
    onStart(event) {
      try {
        // Ignore events without the v7 correlation id (e.g. this instance mistakenly wired into
        // an ai@6 runtime, whose events never carry callId).
        if (callIdOf(event) === undefined) return;
        // The public parameter is a loose supertype; the ai@7 dispatcher guarantees this shape.
        const e = event as V7StartEvent;
        const opKind = opKindOf(e.operationId);
        const startedAt = new Date();

        let rootInput: JsonValue;

        if (opKind === "text") {
          const input: Record<string, JsonValue> = {};

          if (e.instructions !== undefined) input.instructions = e.instructions;

          if (e.messages !== undefined) input.messages = e.messages;
          rootInput = Object.keys(input).length > 0 ? input : undefined;
        } else if (opKind === "object") {
          const input: Record<string, JsonValue> = {};

          if (e.system !== undefined) input.system = e.system;

          if (e.prompt !== undefined) input.prompt = e.prompt;

          if (e.messages !== undefined) input.messages = e.messages;
          rootInput = Object.keys(input).length > 0 ? input : undefined;
        } else if (opKind === "embed") {
          rootInput = e.value;
        } else {
          rootInput = { query: e.query, documents: e.documents };
        }

        // User context arrives pre-filtered by `telemetry.includeRuntimeContext` (default: all
        // keys dropped), so an empty/absent runtimeContext means no user/session/metadata.
        const runtime = readRuntimeContext(e.runtimeContext);

        const samplingAttributes = omitUndefined({
          "gen_ai.request.temperature": e.temperature,
          "gen_ai.request.top_p": e.topP,
          "gen_ai.request.top_k": e.topK,
          "gen_ai.request.max_tokens": e.maxOutputTokens,
          "gen_ai.request.presence_penalty": e.presencePenalty,
          "gen_ai.request.frequency_penalty": e.frequencyPenalty,
          "gen_ai.request.stop_sequences": e.stopSequences,
          "gen_ai.request.seed": e.seed,
          "gen_ai.request.choice.tool_choice": jsonAttr(e.toolChoice),
        });

        // Session-parented: see withSessionParent.
        const rootSpan = emitter.tracer.startSpan(
          e.functionId || ROOT_NAME_BY_KIND[opKind],
          { startTime: startedAt, kind: SpanKind.INTERNAL },
          withSessionParent(otelContext.active(), runtime.sessionId ?? undefined, config.apiKey),
        );

        const state: CallState = {
          opKind,
          rootSpan,
          rootCtx: trace.setSpan(otelContext.active(), rootSpan),
          rootStartedAt: startedAt,
          provider: providerLabel(e.provider),
          model: e.modelId,
          responseModel: null,
          userId: runtime.userId,
          sessionId: runtime.sessionId,
          restMetadata: runtime.restMetadata,
          recordInputs: e.recordInputs !== false,
          recordOutputs: e.recordOutputs !== false,
          rootInput,
          samplingAttributes,
          steps: new Map(),
          currentStepNumber: null,
          toolStarts: new Map(),
          toolSpans: new Map(),
          childSpans: [],
          hasToolSpan: false,
          providerToolCalls: [],
          providerToolInputs: new Map(),
          stepMetrics: [],
          toolMetrics: [],
          objectStep: undefined,
          embedSpans: new Map(),
          rerankSpan: undefined,
          evaluationSpan: undefined,
        };

        rememberProviderToolInputs(state, e.messages);
        calls.set(e.callId, state);
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onStepStart(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7StepStartEvent;
        applyRuntimeContext(state, e.runtimeContext);
        rememberProviderToolInputs(state, e.messages);
        // Open the step (model `chat`) span now so tool calls that finish within this step parent
        // to it. Attributes/finish state land at onStepEnd; the span ends there too.
        const startedAt = new Date();

        const span = emitter.tracer.startSpan(
          "chat",
          {
            startTime: startedAt,
            kind: SpanKind.CLIENT,
            attributes: omitUndefined({
              ...conversationAttributes(state),
              "gen_ai.operation.name": "chat",
              "gen_ai.provider.name": providerLabel(e.provider),
              "gen_ai.request.model": e.modelId,
            }),
          },
          state.rootCtx,
        );

        state.steps.set(e.stepNumber, {
          span,
          ctx: trace.setSpan(state.rootCtx, span),
          startedAt,
          instructions: e.instructions,
          messages: e.messages,
          open: true,
        });
        state.currentStepNumber = e.stepNumber;
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onLanguageModelCallStart(event) {
      try {
        const state = stateOf(event);

        if (!state || state.currentStepNumber === null) return;
        const e = event as V7LanguageModelCallStartEvent;
        const step = state.steps.get(state.currentStepNumber);
        const definitions = toolDefinitionsAttr(
          config,
          preparedToolDefinitions(e.tools),
          state.recordInputs,
        );

        if (step?.open && definitions !== undefined) {
          step.span.setAttribute("gen_ai.tool.definitions", definitions);
        }
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onLanguageModelCallEnd(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7LanguageModelCallEndEvent;
        recordProviderToolSpans(state, e.content);
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onStepEnd(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7StepEndEvent;
        applyRuntimeContext(state, e.runtimeContext);

        if (e.content) {
          const blockedToolCalls = providerToolCallsBlockedByApproval(e.content);

          for (const toolCall of blockedToolCalls) {
            removeLatestUnmatchedProviderToolCall(state, toolCall, e.stepNumber);
          }
        }

        for (const pending of state.providerToolCalls) {
          if (pending.stepNumber === e.stepNumber) pending.confirmed = true;
        }

        const endedAt = new Date();
        let step = state.steps.get(e.stepNumber);

        if (!step) {
          // No matching onStepStart: open the span anchored to the trace start so startTime never
          // exceeds endTime.
          const span = emitter.tracer.startSpan(
            "chat",
            {
              startTime: state.rootStartedAt,
              kind: SpanKind.CLIENT,
              attributes: conversationAttributes(state),
            },
            state.rootCtx,
          );

          step = {
            span,
            ctx: trace.setSpan(state.rootCtx, span),
            startedAt: state.rootStartedAt,
            open: true,
          };
          state.steps.set(e.stepNumber, step);
        }

        const startedAt =
          step.startedAt.getTime() <= endedAt.getTime() ? step.startedAt : state.rootStartedAt;

        const usage = e.usage;
        const inputTokens = usage.inputTokens ?? null;
        const outputTokens = usage.outputTokens ?? null;
        // ai@7 has no flat cachedInputTokens/reasoningTokens fallbacks: details only.
        const cacheReadTokens = usage.inputTokenDetails?.cacheReadTokens ?? null;
        const cacheCreationTokens = usage.inputTokenDetails?.cacheWriteTokens ?? null;
        const reasoningTokens = usage.outputTokenDetails?.reasoningTokens ?? null;
        const stepProvider = providerLabel(e.model.provider);
        state.responseModel = e.response?.modelId ?? state.responseModel;
        const timeToFirstOutputMs = e.performance?.timeToFirstOutputMs;

        step.span.setAttributes(
          omitUndefined({
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": stepProvider,
            "gen_ai.request.model": e.model.modelId,
            "gen_ai.response.model": e.response?.modelId ?? undefined,
            "gen_ai.response.id": e.response?.id ?? undefined,
            "gen_ai.usage.input_tokens": inputTokens ?? undefined,
            "gen_ai.usage.output_tokens": outputTokens ?? undefined,
            "gen_ai.usage.cache_read.input_tokens": cacheReadTokens ?? undefined,
            "gen_ai.usage.cache_creation.input_tokens": cacheCreationTokens ?? undefined,
            "gen_ai.usage.reasoning.output_tokens": reasoningTokens ?? undefined,
            "gen_ai.response.finish_reasons": e.finishReason ? [e.finishReason] : undefined,
            "gen_ai.output.type": "text",
            "gen_ai.system_instructions":
              state.recordInputs && step.instructions !== undefined
                ? maskedAttr("gen_ai.system_instructions", step.instructions)
                : undefined,
            "gen_ai.input.messages": state.recordInputs
              ? maskedAttr("gen_ai.input.messages", step.messages)
              : undefined,
            "gen_ai.output.messages": state.recordOutputs
              ? maskedAttr("gen_ai.output.messages", e.text)
              : undefined,
            // Seconds, per semconv; ingest converts back to ms.
            "gen_ai.client.operation.time_to_first_chunk":
              timeToFirstOutputMs != null ? timeToFirstOutputMs / 1000 : undefined,
          }),
        );

        if (e.finishReason === "error") {
          step.span.setStatus({ code: SpanStatusCode.ERROR });
        }

        for (const warning of e.warnings ?? []) {
          const detail =
            warning.message?.constructor === String
              ? String(warning.message)
              : warning.type?.constructor === String
                ? String(warning.type)
                : "warning";

          step.span.addEvent(
            "model.warning",
            omitUndefined({
              "log.severity_number": SEVERITY_WARN,
              "log.message":
                (state.recordInputs && state.recordOutputs
                  ? maskedAttr("log.message", `Model warning: ${detail}`)
                  : undefined) ?? "Model warning",
              "warning.type":
                warning.type?.constructor === String ? String(warning.type) : undefined,
            }),
          );
        }

        step.span.end(endedAt);
        step.open = false;
        state.childSpans.push(step.span);
        const responseTimeMs = e.performance?.responseTimeMs;
        state.stepMetrics.push({
          operation: "chat",
          // Model-call time when reported (semconv gen_ai.client.operation.duration), else the
          // wall-clock step time.
          durationSec:
            responseTimeMs != null
              ? responseTimeMs / 1000
              : Math.max(endedAt.getTime() - startedAt.getTime(), 0) / 1000,
          inputTokens,
          outputTokens,
          provider: stepProvider,
          requestModel: e.model.modelId,
          responseModel: e.response?.modelId ?? null,
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    // Runs the provider model call inside the current step (or root) span context, so
    // auto-instrumented provider requests parent to the model-call span instead of the ambient
    // OTel context.
    executeLanguageModelCall({ callId, execute }) {
      const state = calls.get(callId);

      if (!state) return execute();

      const ctx =
        (state.currentStepNumber != null
          ? state.steps.get(state.currentStepNumber)?.ctx
          : undefined) ?? state.rootCtx;

      return otelContext.with(ctx, execute);
    },

    onToolExecutionStart(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7ToolExecutionStartEvent;
        state.toolStarts.set(e.toolCall.toolCallId, {
          toolCall: e.toolCall,
          startedAt: new Date(),
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    // Runs the tool's execute function inside a live tool span context, so nested AI SDK calls
    // and auto-instrumented requests made by the tool parent to the tool span. The span is
    // finalized (attributes, status, end) at onToolExecutionEnd, or closed by
    // closeOpenChildSpans if the call fails/aborts first.
    executeTool({ callId, toolCallId, execute }) {
      let ctx: Context | undefined;
      const state = calls.get(callId);

      if (state) {
        try {
          const startedAt = state.toolStarts.get(toolCallId)?.startedAt ?? new Date();

          const parentCtx =
            (state.currentStepNumber != null
              ? state.steps.get(state.currentStepNumber)?.ctx
              : undefined) ?? state.rootCtx;

          const span = emitter.tracer.startSpan(
            "execute_tool",
            { startTime: startedAt, kind: SpanKind.INTERNAL },
            parentCtx,
          );

          state.toolSpans.set(toolCallId, { span, startedAt });
          ctx = trace.setSpan(parentCtx, span);
        } catch (err) {
          reportTelemetryError(onError, err);
        }
      }

      return ctx ? otelContext.with(ctx, execute) : execute();
    },

    onToolExecutionEnd(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7ToolExecutionEndEvent;
        const endedAt = new Date();
        const success = e.toolOutput.type === "tool-result";

        const attributes = omitUndefined({
          ...toolCallAttributes(state, e.toolCall),
          "gen_ai.tool.call.result":
            success && state.recordOutputs && "output" in e.toolOutput
              ? maskedAttr("gen_ai.tool.call.result", e.toolOutput.output)
              : undefined,
        });

        // Prefer the live span opened by the executeTool wrapper; without one (wrapper not
        // invoked by this ai version), create the span after the fact.
        let span = state.toolSpans.get(e.toolCall.toolCallId)?.span;
        state.toolSpans.delete(e.toolCall.toolCallId);

        if (span) {
          span.setAttributes(attributes);
        } else {
          const started =
            state.toolStarts.get(e.toolCall.toolCallId)?.startedAt ??
            new Date(endedAt.getTime() - e.toolExecutionMs);

          const startedAt = started.getTime() <= endedAt.getTime() ? started : state.rootStartedAt;

          // The event carries no stepNumber: the tool belongs to the currently open step.
          const parentCtx =
            (state.currentStepNumber != null
              ? state.steps.get(state.currentStepNumber)?.ctx
              : undefined) ?? state.rootCtx;

          span = emitter.tracer.startSpan(
            "execute_tool",
            { startTime: startedAt, kind: SpanKind.INTERNAL, attributes },
            parentCtx,
          );
        }

        state.toolStarts.delete(e.toolCall.toolCallId);

        if (e.toolOutput.type === "tool-error") {
          const failure = failureDetails(e.toolOutput.error, state.recordOutputs);

          span.setStatus({ code: SpanStatusCode.ERROR });
          span.setAttribute("error.type", failure.errorType);
          span.addEvent("exception", {
            "exception.type": failure.errorType,
            "exception.message": failure.message,
            "log.severity_number": SEVERITY_ERROR,
          });
        }

        span.end(endedAt);
        state.childSpans.push(span);
        state.hasToolSpan = true;
        state.toolMetrics.push({ durationSec: e.toolExecutionMs / 1000 });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    // Deprecated in ai@7 but the only per-model-call signal for generateObject/streamObject:
    // exactly one step (step 0) per object operation.
    onObjectStepStart(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7ObjectStepStartEvent;
        const startedAt = new Date();

        const span = emitter.tracer.startSpan(
          "chat",
          {
            startTime: startedAt,
            kind: SpanKind.CLIENT,
            attributes: omitUndefined({
              ...conversationAttributes(state),
              "gen_ai.operation.name": "chat",
              "gen_ai.provider.name": providerLabel(e.provider ?? state.provider),
              "gen_ai.request.model": e.modelId ?? state.model,
              "gen_ai.output.type": "json",
              "gen_ai.input.messages": state.recordInputs
                ? maskedAttr("gen_ai.input.messages", e.promptMessages)
                : undefined,
            }),
          },
          state.rootCtx,
        );

        state.objectStep = { span, startedAt };
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onObjectStepEnd(event) {
      try {
        const state = stateOf(event);

        if (!state?.objectStep) return;
        const e = event as V7ObjectStepEndEvent;
        const endedAt = new Date();
        const { span, startedAt } = state.objectStep;
        const usage = e.usage;
        const inputTokens = usage.inputTokens ?? null;
        const outputTokens = usage.outputTokens ?? null;
        state.responseModel = e.response?.modelId ?? state.responseModel;

        span.setAttributes(
          omitUndefined({
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": state.provider,
            "gen_ai.request.model": state.model,
            "gen_ai.response.model": e.response?.modelId ?? undefined,
            "gen_ai.response.id": e.response?.id ?? undefined,
            "gen_ai.usage.input_tokens": inputTokens ?? undefined,
            "gen_ai.usage.output_tokens": outputTokens ?? undefined,
            "gen_ai.usage.cache_read.input_tokens":
              usage.inputTokenDetails?.cacheReadTokens ?? undefined,
            "gen_ai.usage.cache_creation.input_tokens":
              usage.inputTokenDetails?.cacheWriteTokens ?? undefined,
            "gen_ai.usage.reasoning.output_tokens":
              usage.outputTokenDetails?.reasoningTokens ?? undefined,
            "gen_ai.response.finish_reasons": e.finishReason ? [e.finishReason] : undefined,
            "gen_ai.output.messages": state.recordOutputs
              ? maskedAttr("gen_ai.output.messages", e.objectText)
              : undefined,
            "gen_ai.client.operation.time_to_first_chunk":
              e.msToFirstChunk != null ? e.msToFirstChunk / 1000 : undefined,
          }),
        );

        if (e.finishReason === "error") {
          span.setStatus({ code: SpanStatusCode.ERROR });
        }

        span.end(endedAt);
        state.childSpans.push(span);
        state.objectStep = undefined;
        state.stepMetrics.push({
          operation: "chat",
          durationSec: Math.max(endedAt.getTime() - startedAt.getTime(), 0) / 1000,
          inputTokens,
          outputTokens,
          provider: state.provider,
          requestModel: state.model,
          responseModel: e.response?.modelId ?? null,
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    // Per doEmbed model call; embedMany may fire several (keyed by embedCallId).
    onEmbedStart(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7EmbedCallStartEvent;
        const startedAt = new Date();

        const span = emitter.tracer.startSpan(
          "embeddings",
          {
            startTime: startedAt,
            kind: SpanKind.CLIENT,
            attributes: omitUndefined({
              ...conversationAttributes(state),
              "gen_ai.operation.name": "embeddings",
              "gen_ai.provider.name": providerLabel(e.provider ?? state.provider),
              "gen_ai.request.model": e.modelId ?? state.model,
            }),
          },
          state.rootCtx,
        );

        state.embedSpans.set(e.embedCallId, { span, startedAt });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onEmbedEnd(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const e = event as V7EmbedCallEndEvent;
        const entry = state.embedSpans.get(e.embedCallId);

        if (!entry) return;
        const endedAt = new Date();
        const inputTokens = e.usage?.tokens ?? null;

        entry.span.setAttributes(
          omitUndefined({
            "gen_ai.operation.name": "embeddings",
            "gen_ai.provider.name": state.provider,
            "gen_ai.request.model": state.model,
            "gen_ai.usage.input_tokens": inputTokens ?? undefined,
          }),
        );
        entry.span.end(endedAt);
        state.childSpans.push(entry.span);
        state.embedSpans.delete(e.embedCallId);
        state.stepMetrics.push({
          operation: "embeddings",
          durationSec: Math.max(endedAt.getTime() - entry.startedAt.getTime(), 0) / 1000,
          inputTokens,
          outputTokens: null,
          provider: state.provider,
          requestModel: state.model,
          responseModel: null,
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onRerankStart(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const startedAt = new Date();
        const e = event as { provider?: string; modelId?: string };

        const span = emitter.tracer.startSpan(
          "rerank",
          {
            startTime: startedAt,
            kind: SpanKind.CLIENT,
            attributes: omitUndefined({
              ...conversationAttributes(state),
              "gen_ai.operation.name": "rerank",
              "gen_ai.provider.name": providerLabel(e.provider ?? state.provider),
              "gen_ai.request.model": e.modelId ?? state.model,
            }),
          },
          state.rootCtx,
        );

        state.rerankSpan = { span, startedAt };
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    onRerankEnd(event) {
      try {
        const state = stateOf(event);

        if (!state?.rerankSpan) return;
        const endedAt = new Date();
        const { span, startedAt } = state.rerankSpan;
        span.setAttributes(
          omitUndefined({
            "gen_ai.operation.name": "rerank",
            "gen_ai.provider.name": state.provider,
            "gen_ai.request.model": state.model,
          }),
        );
        span.end(endedAt);
        state.childSpans.push(span);
        state.rerankSpan = undefined;
        state.stepMetrics.push({
          operation: "rerank",
          durationSec: Math.max(endedAt.getTime() - startedAt.getTime(), 0) / 1000,
          inputTokens: null,
          outputTokens: null,
          provider: state.provider,
          requestModel: state.model,
          responseModel: null,
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    experimental_onEvaluateStart(event) {
      try {
        const e = event as V7EvaluateStartEvent;

        if (callIdOf(e) === undefined) return;
        const startedAt = new Date();
        const runtime = readRuntimeContext(e.runtimeContext);

        const rootSpan = emitter.tracer.startSpan(
          e.functionId || "evaluate",
          { startTime: startedAt, kind: SpanKind.INTERNAL },
          withSessionParent(otelContext.active(), runtime.sessionId ?? undefined, config.apiKey),
        );

        calls.set(e.callId, {
          opKind: "evaluate",
          rootSpan,
          rootCtx: trace.setSpan(otelContext.active(), rootSpan),
          rootStartedAt: startedAt,
          provider: providerLabel(e.provider),
          model: e.modelId,
          responseModel: null,
          userId: runtime.userId,
          sessionId: runtime.sessionId,
          restMetadata: runtime.restMetadata,
          recordInputs: e.recordInputs !== false,
          recordOutputs: e.recordOutputs !== false,
          rootInput: { state: e.state, questions: e.questions },
          samplingAttributes: {},
          steps: new Map(),
          currentStepNumber: null,
          toolStarts: new Map(),
          toolSpans: new Map(),
          childSpans: [],
          hasToolSpan: false,
          providerToolCalls: [],
          providerToolInputs: new Map(),
          stepMetrics: [],
          toolMetrics: [],
          objectStep: undefined,
          embedSpans: new Map(),
          rerankSpan: undefined,
          evaluationSpan: undefined,
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    experimental_onEvaluationModelCallStart(event) {
      try {
        const state = stateOf(event);

        if (!state) return;
        const startedAt = new Date();

        const span = emitter.tracer.startSpan(
          "evaluate",
          {
            startTime: startedAt,
            kind: SpanKind.CLIENT,
            attributes: omitUndefined({
              ...conversationAttributes(state),
              "gen_ai.operation.name": "evaluate",
              "gen_ai.provider.name": state.provider,
              "gen_ai.request.model": state.model,
              "gen_ai.input.messages": state.recordInputs
                ? maskedAttr("gen_ai.input.messages", state.rootInput)
                : undefined,
            }),
          },
          state.rootCtx,
        );

        state.evaluationSpan = { span, startedAt };
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    experimental_onEvaluationModelCallEnd(event) {
      try {
        const state = stateOf(event);

        if (!state?.evaluationSpan) return;
        const e = event as V7EvaluationModelCallEndEvent;
        const endedAt = new Date();
        const { span, startedAt } = state.evaluationSpan;
        const inputTokens = e.usage?.inputTokens ?? null;
        const outputTokens = e.usage?.outputTokens ?? null;
        state.responseModel = e.response?.modelId ?? state.responseModel;
        span.setAttributes(
          omitUndefined({
            "gen_ai.response.model": e.response?.modelId,
            "gen_ai.response.id": e.response?.id,
            "gen_ai.usage.input_tokens": inputTokens ?? undefined,
            "gen_ai.usage.output_tokens": outputTokens ?? undefined,
            "gen_ai.output.messages": state.recordOutputs
              ? maskedAttr("gen_ai.output.messages", e.answers)
              : undefined,
          }),
        );
        span.end(endedAt);
        state.childSpans.push(span);
        state.evaluationSpan = undefined;
        state.stepMetrics.push({
          operation: "evaluate",
          durationSec: Math.max(endedAt.getTime() - startedAt.getTime(), 0) / 1000,
          inputTokens,
          outputTokens,
          provider: state.provider,
          requestModel: state.model,
          responseModel: e.response?.modelId ?? null,
        });
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    async experimental_onEvaluateEnd(event) {
      try {
        const callId = callIdOf(event);
        const state = callId === undefined ? undefined : calls.get(callId);

        if (!state || callId === undefined) return;
        const e = event as V7EvaluateEndEvent;
        applyRuntimeContext(state, e.runtimeContext);
        state.responseModel = e.response?.modelId ?? state.responseModel;
        state.rootSpan.setAttributes(
          omitUndefined({
            "gen_ai.operation.name": "evaluate",
            ...rootBaseAttributes(state),
            "gen_ai.response.id": e.response?.id,
            "gen_ai.output.messages": state.recordOutputs
              ? maskedAttr("gen_ai.output.messages", e.answers)
              : undefined,
          }),
        );
        state.rootSpan.end(new Date());
        await finishCall(state, callId);
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    async onEnd(event) {
      try {
        const callId = callIdOf(event);
        const state = callId === undefined ? undefined : calls.get(callId);

        if (!state || callId === undefined) return;
        const e = event as V7EndEvent;
        applyRuntimeContext(state, e.runtimeContext);
        const endedAt = new Date();
        const root = state.rootSpan;
        closePendingProviderToolSpans(state, endedAt);

        if (state.opKind === "text") {
          const finishReason = e.finishReason ?? "unknown";
          const hasError = e.finishReason === "error";
          // Aggregated across steps by the SDK — use directly, do not re-sum.
          const inputTokens = e.usage?.inputTokens;
          const outputTokens = e.usage?.outputTokens;
          const tokenParts: string[] = [];

          if (inputTokens != null) tokenParts.push(`${inputTokens} in`);

          if (outputTokens != null) tokenParts.push(`${outputTokens} out`);
          const tokenText = tokenParts.length > 0 ? `: ${tokenParts.join(" / ")} tokens` : "";

          root.setAttributes(
            omitUndefined({
              "gen_ai.operation.name": state.hasToolSpan ? "invoke_agent" : "chat",
              ...rootBaseAttributes(state),
              "gen_ai.output.messages": state.recordOutputs
                ? maskedAttr("gen_ai.output.messages", e.text)
                : undefined,
              "gen_ai.response.finish_reasons": e.finishReason ? [e.finishReason] : undefined,
            }),
          );

          root.addEvent(
            "generation.summary",
            omitUndefined({
              "log.severity_number": hasError ? SEVERITY_ERROR : SEVERITY_INFO,
              "log.message": hasError
                ? `Generation failed (${finishReason})`
                : `Generation completed (${finishReason})${tokenText}`,
              "gen_ai.usage.input_tokens": inputTokens ?? undefined,
              "gen_ai.usage.output_tokens": outputTokens ?? undefined,
            }),
          );

          if (hasError) {
            root.setStatus({ code: SpanStatusCode.ERROR });
            root.setAttribute("error.type", finishReason);
            root.addEvent("exception", {
              "exception.type": finishReason,
              "exception.message": `Generation failed (${finishReason})`,
              "log.severity_number": SEVERITY_ERROR,
            });
          }
        } else if (state.opKind === "object") {
          root.setAttributes(
            omitUndefined({
              "gen_ai.operation.name": "chat",
              "gen_ai.output.type": "json",
              ...rootBaseAttributes(state),
              "gen_ai.output.messages": state.recordOutputs
                ? maskedAttr("gen_ai.output.messages", e.object)
                : undefined,
              "gen_ai.response.finish_reasons": e.finishReason ? [e.finishReason] : undefined,
            }),
          );

          // streamObject reports parse/schema-validation failures via `error` on the end event
          // (finishReason may still be "stop"); generateObject throws into onError instead.
          if (e.error !== undefined || e.finishReason === "error") {
            const { errorType, message } = failureDetails(
              e.error,
              state.recordOutputs && e.error !== undefined,
              "error",
              e.error !== undefined
                ? "Structured output parsing or validation failed"
                : `Generation failed (${e.finishReason})`,
            );

            root.setStatus({ code: SpanStatusCode.ERROR });
            root.setAttribute("error.type", errorType);
            root.addEvent("exception", {
              "exception.type": errorType,
              "exception.message": message,
              "log.severity_number": SEVERITY_ERROR,
            });
          }
        } else if (state.opKind === "embed") {
          root.setAttributes(
            omitUndefined({
              "gen_ai.operation.name": "embeddings",
              ...rootBaseAttributes(state),
              "gen_ai.usage.input_tokens": e.usage?.tokens ?? undefined,
            }),
          );
        } else {
          state.responseModel = e.response?.modelId ?? state.responseModel;
          root.setAttributes(
            omitUndefined({
              "gen_ai.operation.name": "rerank",
              ...rootBaseAttributes(state),
              "gen_ai.output.messages": state.recordOutputs
                ? maskedAttr("gen_ai.output.messages", e.ranking)
                : undefined,
            }),
          );
        }

        root.end(endedAt);
        await finishCall(state, callId);
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    // Thrown/unrecoverable failures: mark every open span and the root, flush what we have.
    async onError(event) {
      try {
        if (event === null || event === undefined || Object(event) !== event) return;
        const errorEvent = event as { callId?: string; error?: unknown };
        const callId = callIdOf(errorEvent);
        const state = callId === undefined ? undefined : calls.get(callId);

        if (!state || callId === undefined) return;
        const error = errorEvent.error;
        const endedAt = new Date();

        const { errorType, message } = failureDetails(
          error,
          state.recordOutputs,
          "error",
          "Generation failed",
        );

        closePendingProviderToolSpans(state, endedAt, true);
        closeOpenChildSpans(state, endedAt, { errorType, message });

        state.rootSpan.setAttributes(
          omitUndefined({
            // Preserve the operation kind: a failed embed/rerank must not be labeled chat.
            "gen_ai.operation.name": state.hasToolSpan
              ? "invoke_agent"
              : ROOT_NAME_BY_KIND[state.opKind],
            ...rootBaseAttributes(state),
          }),
        );
        markSpanFailed(state.rootSpan, errorType, message, endedAt);
        await finishCall(state, callId);
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },

    // User-initiated abort (streaming text only): not an error — root status stays UNSET.
    async onAbort(event) {
      try {
        const callId = callIdOf(event);
        const state = callId === undefined ? undefined : calls.get(callId);

        if (!state || callId === undefined) return;
        const endedAt = new Date();

        closePendingProviderToolSpans(state, endedAt, true);
        closeOpenChildSpans(state, endedAt);

        state.rootSpan.setAttributes(
          omitUndefined({
            "gen_ai.operation.name": state.hasToolSpan ? "invoke_agent" : "chat",
            ...rootBaseAttributes(state),
          }),
        );
        state.rootSpan.addEvent("generation.summary", {
          "log.severity_number": SEVERITY_INFO,
          "log.message": "Generation aborted",
        });
        state.rootSpan.end(endedAt);
        await finishCall(state, callId);
      } catch (err) {
        reportTelemetryError(onError, err);
      }
    },
  };

  return integration;
}
