export {
  jsonAttr,
  omitUndefined,
  SCOPE_NAME,
  SCOPE_VERSION,
  TRUNCATION_MARKER,
  truncate,
} from "./attrs.ts";

export {
  CAPTURE_HEADER,
  CAPTURE_OMITTED_ATTRIBUTE,
  CAPTURE_PROBE_HEADER,
  type CapturePolicy,
  createCapturePolicy,
  toolDefinitionNames,
  toolList,
  withoutContent,
} from "./capture.ts";

export {
  type BatchOptions,
  batchExportTimeoutMillis,
  DEFAULT_BASE_URL,
  DEFAULT_BATCH,
  resolveBatch,
  type ExportMode,
  type LogLevel,
  resolveEnv,
  type SdkLogLevel,
} from "./config.ts";

export {
  activeContext,
  als,
  AlsContextManager,
  buildPropagatedAttributes,
  propagateAttributes,
  type PropagatedAttributes,
  PROPAGATED_KEY,
  propagatedFromContext,
  sandboxAttributes,
  type SandboxRef,
  withContext,
} from "./context.ts";

export { diag, reportError, setLogLevel, warnMissingApiKey } from "./debug.ts";

export { errorTypeOf } from "./errors.ts";

export {
  createGenerationEmitter,
  type GenerationEmitter,
  type GenerationEmitterOverrides,
} from "./generation.ts";

export {
  BATCHED_METRIC_INTERVAL_MS,
  createMetricsPipeline,
  DORMANT_INTERVAL_MS,
  DURATION_BUCKETS,
  OUTPUT_CHUNK_HISTOGRAM,
  type OutputChunkHistogram,
  type MetricsPipeline,
  TOKEN_BUCKETS,
} from "./metrics.ts";

export {
  createTelemetrySpanExporter,
  TelemetrySpanProcessor,
  type TelemetrySpanProcessorOptions,
} from "./otel.ts";

export { StampingSpanProcessor, type StampingProcessorOptions } from "./processor.ts";

export { ExportQueueBudget, MAX_RECORD_BYTES, StreamCapture } from "./queue.ts";

export {
  sessionIdOf,
  type SessionRootOf,
  sessionRootTracerProvider,
  sessionSampler,
  sessionSpanContext,
  sha256,
  withSessionParent,
} from "./session.ts";

export {
  createExportFailures,
  createLogExporter,
  createMetricExporter,
  createTraceExporter,
  type ExportFailures,
  IngestError,
  maybeGzip,
  otlpHeaders,
  type OtlpTarget,
  postOtlp,
  type Transport,
} from "./transport.ts";
