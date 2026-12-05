// The ai@6 integration entry ("@telemetry-dev/ai-sdk/v6"). On ai@7, import the package root.
export { telemetryDev, type TelemetryDevIntegration } from "./integration_v6.ts";

export {
  wrapGenerateImage,
  wrapGenerateSpeech,
  wrapGenerateVideo,
  wrapTranscribe,
  type MediaWrapperOverrides,
} from "./media.ts";

export type { TelemetryDevOptions } from "./config.ts";

export { setLogLevel } from "@telemetry-dev/otel";

export type { TelemetryDevEvent } from "./shared.ts";
