# @telemetry-dev/google-genai

Google GenAI (Gemini) SDK instrumentation for telemetry.dev. Wraps the official `@google/genai` client and emits generation and embedding spans through `@telemetry-dev/sdk`.

Docs: https://telemetry.dev/docs/integrations/google-genai

## Install

```sh
pnpm add @telemetry-dev/sdk @telemetry-dev/google-genai @google/genai
```

Requires `@google/genai` 2, and `@telemetry-dev/sdk`, which needs Node.js 20.19.0 or later.

Initialize the core SDK first. `init()` reads your project API key from the `TELEMETRY_DEV_API_KEY` environment variable, so set it before you start the app:

```ts
import { init, flush, shutdown } from "@telemetry-dev/sdk";

init({ serviceName: "my-service" });

// app code...
await flush();
await shutdown();
```

Versions of `@telemetry-dev/sdk` before 0.2.0 sent data to `https://ingest.telemetry.dev` by
default. That hostname reaches the same service and stays supported: if a firewall allows only it,
set `TELEMETRY_DEV_BASE_URL` to it.

## Quickstart

```ts
import { GoogleGenAI } from "@google/genai";
import { wrapGoogleGenAI } from "@telemetry-dev/google-genai";

const ai = wrapGoogleGenAI(new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! }));

await ai.models.generateContent({
  model: "gemini-3.8-flash",
  contents: "Tell me a joke about OpenTelemetry",
  config: {
    systemInstruction: "Be concise",
  },
});
```

Call `wrapGoogleGenAI` on each `GoogleGenAI` client you want instrumented. Wrapping is idempotent.

## What gets captured

Span names are `chat ${model}` for content generation, `generate_content ${model}` for image/video operations, and `embeddings ${model}` for embeddings. Provider is `gcp.gemini` for the Gemini Developer API and `gcp.vertex_ai` when `client.vertexai === true`.

| Gemini request/response                                 | telemetry.dev field / attribute                                                                                                  |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `model`                                                 | `gen_ai.request.model`                                                                                                           |
| `contents`                                              | `gen_ai.input.messages`                                                                                                          |
| `config.systemInstruction`                              | `gen_ai.system_instructions`                                                                                                     |
| `config.temperature`, `topP`, `topK`, `seed`, penalties | same-named request attributes                                                                                                    |
| `config.maxOutputTokens`                                | `gen_ai.request.max_tokens`                                                                                                      |
| `config.stopSequences`                                  | `gen_ai.request.stop_sequences`                                                                                                  |
| JSON / schema output config                             | `gen_ai.output.type`                                                                                                             |
| `config.candidateCount`                                 | `gen_ai.request.choice.count`                                                                                                    |
| `config.tools`                                          | `gen_ai.tool.definitions`                                                                                                        |
| `config.toolConfig`                                     | `google_genai.request.tool_config`                                                                                               |
| `config.safetySettings`                                 | `google_genai.request.safety_settings`                                                                                           |
| `config.thinkingConfig`                                 | `google_genai.request.thinking_config`                                                                                           |
| `config.labels`                                         | `google_genai.request.labels`                                                                                                    |
| `config.cachedContent`                                  | `google_genai.request.cached_content`                                                                                            |
| `config.responseModalities`                             | `google_genai.request.response_modalities`                                                                                       |
| `modelVersion`, `responseId`                            | `gen_ai.response.model`, `gen_ai.response.id`                                                                                    |
| `candidates[].finishReason`                             | `gen_ai.response.finish_reasons`                                                                                                 |
| `candidates[].content`                                  | `gen_ai.output.messages`                                                                                                         |
| `usageMetadata.*` token fields and modality details     | `gen_ai.usage.*` (+ `google_genai.usage.tool_use_prompt_tokens`; text/image/audio modality attributes)                           |
| `promptFeedback.blockReason`                            | `google_genai.response.block_reason` (+ message attr)                                                                            |
| Safety / grounding metadata                             | `google_genai.response.safety_ratings`, `google_genai.response.grounding_metadata`, `google_genai.response.url_context_metadata` |
| AFC history present                                     | span `input` replaced with `automaticFunctionCallingHistory`, `google_genai.automatic_function_calling=true`                     |
| Embedding stats                                         | `google_genai.response.embedding_count`, `google_genai.response.embedding_dimensions`, `google_genai.usage.billable_characters`  |

`config.httpOptions` and `config.abortSignal` are never recorded. Embedding vectors are never captured as output.

Block, safety, grounding, and URL-context metadata are raw attributes, which the core's `captureOutput` check and mask never see. The block reason message is free text. Grounding metadata repeats the answer text segment by segment and can carry retrieved document text, source titles and URIs, and search queries; URL-context metadata lists the retrieved URLs. This metadata is recorded whole only when output is captured and no mask is configured. Otherwise `google_genai.response.block_reason_message` is omitted and the other attributes keep only their structure: the block reason; each safety rating's category, probability, severity, their scores, `blocked`, and overwritten threshold, with enum fields kept only when they look like an enum value (such as `HARM_CATEGORY_HARASSMENT`); each grounding chunk's source type (such as `{"web": {}}`), segment offsets, chunk indices, confidence scores, and the dynamic retrieval score; and each URL's retrieval status.

Unary `generateContent` input, system instructions, output, and AFC history, the `generateContentStream` request, `embedContent` input, and image and video request content are bounded to 16 MiB each. A value over the bound sets `telemetry.dev.capture.truncated`. Without a mask, the bounded part is kept. With a mask configured, that value is omitted because the mask cannot inspect the complete value. Request input and system instructions are omitted before the span starts, so a custom `sampler` sees the bounded values when no mask is configured. Unary output is omitted only when candidate content was cut; cut grounding, URL-context, or safety metadata sets the attribute but keeps complete content. Streaming AFC history built on a cut request is omitted the same way unless the SDK reports a complete history.

Tool definitions (`gen_ai.tool.definitions`) always hold each tool's type and name. Tool descriptions and parameter schemas are prompt content: they are recorded only with `captureInput` on, and pass through the mask. When the whole list is longer than `maxAttributeLength`, 0 included, it keeps only each tool's type and name, so that it stays JSON, and it is left out when those do not fit either (0 sets no limit for them).

## Streaming

`generateContentStream` emits one span per call. Chunks pass through unchanged. The integration aggregates text parts (merging consecutive text with the same `thought` flag), finish reasons, usage, and block/safety metadata across chunks, records `gen_ai.response.time_to_first_chunk` on the first chunk, and ends the span once when the stream completes, errors, or the consumer stops early. Streams that are never consumed do not finish their span.

Streamed output, and the automatic function calling history a stream builds past its request, are each kept up to 16 MiB, and all streams in flight share the `batch.maxStreamBytes` bound of the core (64 MiB by default). The configured `maxAttributeLength` does not shrink this bound; the core applies it to the exported attribute after the mask runs. A stream whose output is cut at the bound, that errors, or that the consumer stops early sets `telemetry.dev.capture.truncated`. A chunk that fails to map is reported to `onError`; only the first such failure of a stream is reported. A failure while a chunk's response ID, model version, candidate, role, parts, or finish reason is recorded also sets the attribute, and no later output is kept, also in a later automatic function calling turn; parts recorded before the failure are kept. A failure in a chunk's time to first chunk, response ID and model version for the span, or output-chunk timing loses only that value and does not set the attribute. A failure in usage loses only that chunk's usage and does not set the attribute. A failure in the candidates' safety ratings, grounding, or URL-context metadata can lose all of that metadata from that chunk, and a failure in prompt feedback can lose all of that chunk's prompt feedback (block reason, its message, and prompt safety ratings); the output stays whole. Such a failure sets the attribute when that metadata is recorded whole (output captured and no mask configured), and not when only its structure is kept. The automatic function calling history is the only record of the tool calls and their results, so a failure while it is recorded, from a chunk's `automaticFunctionCallingHistory` or from a function response the integration adds to the history it rebuilds, sets the attribute, also with a mask configured. The history is not output, so the output is kept whole and is not withheld by a mask; the rest of the history is exported, and a later `automaticFunctionCallingHistory` that maps replaces it. A stream whose fields fail to map when it ends exports no output and sets the attribute. With a mask configured, the incomplete reconstructed output is omitted because the mask cannot inspect the complete value. The same applies to an automatic function calling history the integration rebuilt from streamed turns when it holds a cut value, such as an earlier model turn cut at the bound; a complete `automaticFunctionCallingHistory` from the SDK replaces it and is exported.

## Chats

`client.chats.create(...).sendMessage` / `sendMessageStream` route through the wrapped `models.generateContent` methods, so chat sessions are traced automatically whether the chat is created before or after wrapping.

## Embeddings

`embedContent` emits `gen_ai.operation.name = "embeddings"` with request model/input, embedding count/dimensions, optional token usage, and billable character metadata. Vectors and inline media bytes are not captured.

## Images and video

`generateImages`, `editImage`, `upscaleImage`, and `generateVideos` emit generation spans with `gen_ai.operation.name = "generate_content"`. They capture the model, text prompt, an allowlist of non-binary config and input metadata, output count, and operation/response IDs and storage URIs where returned. Image and video bytes are never recorded.

`generateVideos` records submission as one span. Calls to `client.operations.get` for operations submitted through the same wrapped client emit separate polling spans, including final output metadata when available. This intentionally does not imply that one span remains open across polling loops or process restarts.

## Why no global instrumentation in TypeScript

In `@google/genai` v2, model methods are arrow-function **instance fields**, not prototype methods. Prototype patching cannot intercept them, so this package exposes per-client `wrapGoogleGenAI` only.

## Fail-open guarantee

Mapping and span lifecycle code is defensive. Wrapped calls preserve the original return values and thrown errors. If telemetry is not initialized, wrapped calls behave exactly like the unwrapped SDK with zero spans emitted. When the response of a successful `generateContent`, `embedContent`, image, or video call, or of a video operation polled through `client.operations.get` or `getVideosOperation`, fails to map, the failure is reported to `onError` and the span ends without output and with `telemetry.dev.capture.truncated`; it is not marked failed. A `generateContent` candidate whose content fails to map is left out of the output; the failure is reported and the attribute is set. When the usage of an automatic function calling turn fails to map, the failure is reported and the span's usage can leave that turn out. A call reports at most one failure. A `@telemetry-dev/sdk` core without `reportError` on its span handle does not pass the failure on; the attribute is still set.

## Automatic function calling (AFC)

When the SDK performs an internal AFC loop for callable tools, one wrapped `generateContent` call produces one span covering the whole loop. Span input is replaced with `automaticFunctionCallingHistory` when present.

## Not instrumented

`countTokens`, `computeTokens`, `live`, `caches`, `files`, `tunings`, and `batches` are not wrapped in this package.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/packages/google-genai/LICENSE).
