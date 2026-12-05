// Root entry: the ai@7 integration. On ai@6, import from "@telemetry-dev/ai-sdk/v6" instead.
export { telemetryDev, type TelemetryDevIntegration } from "./integration_v7.ts";

export {
  wrapGenerateImage,
  wrapGenerateSpeech,
  wrapGenerateVideo,
  wrapTranscribe,
  type MediaWrapperOverrides,
} from "./media.ts";

export {
  wrapCancelBatch,
  wrapGetBatchResults,
  wrapGetBatchStatus,
  wrapStartBatch,
} from "./batch.ts";

export type { TelemetryDevOptions } from "./config.ts";

export { setLogLevel } from "@telemetry-dev/otel";

export type { TelemetryDevEvent } from "./shared.ts";
