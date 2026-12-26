import type { Attributes } from "@opentelemetry/api";
import { type GenerationEmitterOverrides, omitUndefined } from "@telemetry-dev/otel";

import type { TelemetryDevOptions } from "./config.ts";
import { providerLabel } from "./shared.ts";
import { type Callable, dataProperty, wrapCall } from "./wrapper.ts";

export type MediaWrapperOverrides = GenerationEmitterOverrides;

const finite = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

const text = (value: unknown): string | undefined =>
  typeof value === "string" && value.length > 0 ? value : undefined;

type MediaKind = "image" | "speech" | "text" | "video";

function modelAttributes(args: readonly unknown[]): Attributes {
  const input = args[0];
  const modelValue = dataProperty(input, "model");

  const provider =
    text(dataProperty(modelValue, "provider")) ?? text(dataProperty(input, "provider"));

  const modelId =
    text(modelValue) ??
    text(dataProperty(modelValue, "modelId")) ??
    text(dataProperty(modelValue, "model")) ??
    text(dataProperty(input, "modelId"));

  return omitUndefined({
    "gen_ai.provider.name": provider ? providerLabel(provider) : undefined,
    "gen_ai.request.model": modelId,
  });
}

function resultAttributes(kind: MediaKind, args: readonly unknown[], result: unknown): Attributes {
  const input = args[0];
  const usage = dataProperty(result, "usage");
  const attrs: Attributes = {};

  if (kind === "image") {
    attrs["gen_ai.usage.input_tokens"] = finite(dataProperty(usage, "inputTokens"));
    attrs["gen_ai.usage.output_tokens"] = finite(dataProperty(usage, "outputTokens"));
    attrs["gen_ai.usage.image.output_tokens"] = finite(dataProperty(usage, "outputTokens"));
    attrs["gen_ai.usage.total_tokens"] = finite(dataProperty(usage, "totalTokens"));
    const images = dataProperty(result, "images");
    attrs["td.ai.output.image_count"] = Array.isArray(images)
      ? images.length
      : dataProperty(result, "image") == null
        ? undefined
        : 1;
  } else if (kind === "video") {
    const videos = dataProperty(result, "videos");
    attrs["td.ai.output.video_count"] = Array.isArray(videos)
      ? videos.length
      : dataProperty(result, "video") == null
        ? undefined
        : 1;
  } else if (kind === "speech") {
    attrs["td.ai.speech.input_character_count"] = text(dataProperty(input, "text"))?.length;
  } else {
    attrs["td.ai.transcription.duration_seconds"] =
      finite(dataProperty(result, "durationInSeconds")) ?? finite(dataProperty(result, "duration"));
  }

  return omitUndefined(attrs);
}

function wrapMedia<F extends Callable>(
  fn: F,
  kind: MediaKind,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F {
  return wrapCall(
    fn,
    {
      spanName: `generate_content ${kind}`,
      failureText: "Media generation failed",
      startAttributes: (args) => ({
        "gen_ai.operation.name": "generate_content",
        "gen_ai.output.type": kind,
        ...modelAttributes(args),
      }),
      resultAttributes: (result, args) => resultAttributes(kind, args, result),
    },
    options,
    overrides,
  );
}

export const wrapGenerateImage = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapMedia(fn, "image", options, overrides);

export const wrapGenerateSpeech = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapMedia(fn, "speech", options, overrides);

export const wrapTranscribe = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapMedia(fn, "text", options, overrides);

export const wrapGenerateVideo = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapMedia(fn, "video", options, overrides);
