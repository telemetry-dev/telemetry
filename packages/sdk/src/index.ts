export type {
  AgentFields,
  GenerationFields,
  SpanFields,
  SpanType,
  TokenUsage,
  ToolFields,
} from "./attrs.ts";

export {
  captureEnabled,
  captureMasked,
  type ClientOverrides,
  type DisabledReason,
  flush,
  type FlushResult,
  init,
  shutdown,
  type TelemetryClient,
} from "./client.ts";

export type {
  BatchOptions,
  ExportMode,
  LogLevel,
  MaskFn,
  SdkLogLevel,
  TelemetryOptions,
} from "./config.ts";

export {
  boundedCapture,
  boundedCaptureDetails,
  type BoundedCaptureDetails,
  type BoundedCaptureOptions,
  type BoundedCaptureResult,
  MAX_RECORD_BYTES,
  StreamCapture,
} from "./capture.ts";

export {
  IngestError,
  propagateAttributes,
  type PropagatedAttributes,
  sandboxAttributes,
  type SandboxRef,
  SCOPE_NAME,
  setLogLevel,
  TelemetrySpanProcessor,
  type TelemetrySpanProcessorOptions,
} from "@telemetry-dev/otel";

export { log, type LogOptions } from "./logs.ts";

export { observe, type ObserveOptions } from "./observe.ts";

export {
  type DatasetItem,
  ExperimentError,
  type ExperimentItem,
  type ExperimentResult,
  type ExperimentScore,
  runExperiment,
  type RunExperimentOptions,
  type Scorer,
  type ScorerResult,
} from "./experiments.ts";

export { score, ScoreError, type ScoreOptions } from "./scores.ts";

export {
  type ChatMessage,
  type ChatPrompt,
  type GetChatPromptOptions,
  getPrompt,
  type GetPromptOptions,
  type GetTextPromptOptions,
  type Prompt,
  promptAttributesFor,
  PromptError,
  type PromptMessage,
  type PromptModel,
  type PromptParameters,
  type PromptResponseFormat,
  type PromptTool,
  type PromptVariables,
  type TextPrompt,
  withPrompt,
} from "./prompts.ts";

export {
  activeContext,
  extractW3cContext,
  getTraceparent,
  injectW3cContext,
  type ParentRef,
  type SpanCapturePolicy,
  type SpanHandle,
  startActiveSpan,
  startSpan,
  type StartSpanOptions,
  updateActiveSpan,
  withContext,
} from "./span.ts";
