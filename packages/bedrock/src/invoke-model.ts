import type { InvokeModelCommand } from "@aws-sdk/client-bedrock-runtime";
import type { SpanFields } from "@telemetry-dev/sdk";

import {
  arrayValue,
  awsMetadataFields,
  bytesToString,
  isRecord,
  mergeFields,
  modeledStreamError,
  numberValue,
  omitUndefined,
  parseJson,
  PROVIDER,
  STREAM_CAPTURE_MAX_ITEMS,
  stringValue,
  StreamRetention,
  type JsonRecord,
  type JsonValue,
  type StreamState,
} from "./internal.ts";

export function isEmbeddingModel<T>(modelId: T): boolean {
  const model = stringValue(modelId)?.toLowerCase() ?? "";

  return (
    model.includes("titan-embed") || model.includes("cohere.embed") || model.includes("-embedding")
  );
}

export function invokeModelSpanName(input: JsonRecord): string {
  const model = stringValue(input.modelId) ?? "unknown";

  return `${isEmbeddingModel(model) ? "embeddings" : "chat"} ${model}`;
}

export function invokeModelRequestFields(input: JsonRecord): SpanFields {
  const model = stringValue(input.modelId);
  const body = parseBody(input.body, input.contentType);

  return omitUndefined({
    provider: PROVIDER,
    model,
    input: body,
    outputType: isEmbeddingModel(model) ? "embedding" : undefined,
    ...nativeSamplingFields(model, body),
  });
}

const RESPONSE_HEADERS = new WeakMap<object, JsonRecord>();

/**
 * Keeps the HTTP headers of the command's response for invokeModelResponseFields, because the AWS
 * SDK leaves them out of `$metadata`. A client can reuse the middleware of one command for later
 * ones, so the headers are kept by response.
 */
export function keepResponseHeaders(command: JsonValue): void {
  (command as unknown as InvokeModelCommand).middlewareStack.add(
    (next) => async (args) => {
      const result = await next(args);

      if (isRecord(result.output) && isRecord(result.response) && isRecord(result.response.headers))
        RESPONSE_HEADERS.set(result.output, result.response.headers);

      return result;
    },
    // A high priority puts it around the deserializer, which makes the output.
    {
      step: "deserialize",
      priority: "high",
      name: "telemetryDevResponseHeaders",
      override: true,
    },
  );
}

export function invokeModelResponseFields(input: JsonRecord, output: JsonValue): SpanFields {
  const model = stringValue(input.modelId);
  // A JSON body that fails to decode lost its output, so it fails here; a body whose content type
  // is not JSON is not captured.
  const body = isRecord(output) ? parseBody(output.body, output.contentType, true) : undefined;
  const metadata = isRecord(output) ? output.$metadata : undefined;
  const headers = isRecord(output) ? RESPONSE_HEADERS.get(output) : undefined;

  return mergeFields(awsMetadataFields(metadata), nativeResponseFields(model, body, headers));
}

export function parseBody<TBody, TContentType>(
  body: TBody,
  contentType: TContentType,
  strict = false,
): JsonValue {
  const type = stringValue(contentType) ?? "application/json";

  if (!type.includes("json")) return undefined;

  return parseJson(body, strict);
}

function nativeSamplingFields<T>(model: string | undefined, body: T): SpanFields {
  if (!isRecord(body)) return {};
  const lower = model?.toLowerCase() ?? "";

  if (lower.includes("amazon.titan")) {
    const cfg = isRecord(body.textGenerationConfig) ? body.textGenerationConfig : {};

    return omitUndefined({
      temperature: numberValue(cfg.temperature),
      topP: numberValue(cfg.topP),
      maxTokens: numberValue(cfg.maxTokenCount),
      stopSequences: arrayValue<string>(cfg.stopSequences),
    });
  }

  if (lower.includes("amazon.nova")) {
    const cfg = isRecord(body.inferenceConfig) ? body.inferenceConfig : {};

    return omitUndefined({
      temperature: numberValue(cfg.temperature),
      topP: numberValue(cfg.topP) ?? numberValue(cfg.top_p),
      topK: numberValue(cfg.topK) ?? numberValue(cfg.top_k),
      maxTokens: numberValue(cfg.maxTokens) ?? numberValue(cfg.max_new_tokens),
      stopSequences: arrayValue<string>(cfg.stopSequences),
    });
  }

  if (lower.includes("anthropic.claude")) {
    return omitUndefined({
      temperature: numberValue(body.temperature),
      topP: numberValue(body.top_p),
      topK: numberValue(body.top_k),
      maxTokens: numberValue(body.max_tokens),
      stopSequences: arrayValue<string>(body.stop_sequences),
    });
  }

  if (lower.includes("meta.llama")) {
    return omitUndefined({
      temperature: numberValue(body.temperature),
      topP: numberValue(body.top_p),
      maxTokens: numberValue(body.max_gen_len),
    });
  }

  return omitUndefined({
    temperature: numberValue(body.temperature),
    topP: numberValue(body.top_p) ?? numberValue(body.topP),
    maxTokens: numberValue(body.max_tokens) ?? numberValue(body.maxTokens),
  });
}

function nativeResponseFields(
  model: string | undefined,
  body: JsonValue,
  headers: JsonRecord | undefined,
): SpanFields {
  if (!isRecord(body)) return headerUsageFields(headers);
  const lower = model?.toLowerCase() ?? "";

  if (isEmbeddingModel(model)) {
    return withHeaderUsage(
      {
        output: body,
        outputType: "embedding",
        usage: omitUndefined({ inputTokens: numberValue(body.inputTextTokenCount) }),
      },
      headers,
    );
  }

  if (lower.includes("amazon.titan")) {
    const first = Array.isArray(body.results) && isRecord(body.results[0]) ? body.results[0] : {};

    return omitUndefined({
      output: body,
      finishReason: stringValue(first.completionReason),
      usage: omitUndefined({
        inputTokens: numberValue(body.inputTextTokenCount),
        outputTokens: numberValue(first.tokenCount),
      }),
    });
  }

  if (lower.includes("amazon.nova")) {
    const usage = isRecord(body.usage) ? body.usage : {};

    return omitUndefined({
      output: body,
      finishReason: stringValue(body.stopReason),
      usage: omitUndefined({
        inputTokens: numberValue(usage.inputTokens),
        outputTokens: numberValue(usage.outputTokens),
        totalTokens: numberValue(usage.totalTokens),
      }),
    });
  }

  if (lower.includes("anthropic.claude")) {
    const usage = isRecord(body.usage) ? body.usage : {};

    return withHeaderUsage(
      {
        output: body,
        finishReason: stringValue(body.stop_reason),
        ...claudeUsageFields(usage),
      },
      headers,
    );
  }

  if (lower.includes("meta.llama")) {
    return omitUndefined({
      output: body,
      finishReason: stringValue(body.stop_reason),
      usage: omitUndefined({
        inputTokens: numberValue(body.prompt_token_count),
        outputTokens: numberValue(body.generation_token_count),
      }),
    });
  }

  if (lower.includes("mistral")) {
    const first = Array.isArray(body.outputs) && isRecord(body.outputs[0]) ? body.outputs[0] : {};

    return withHeaderUsage({ output: body, finishReason: stringValue(first.stop_reason) }, headers);
  }

  if (lower.includes("cohere.command-r")) {
    return withHeaderUsage(
      { output: body, finishReason: stringValue(body.finish_reason) },
      headers,
    );
  }

  if (lower.includes("cohere.command")) {
    const first =
      Array.isArray(body.generations) && isRecord(body.generations[0]) ? body.generations[0] : {};

    return withHeaderUsage(
      { output: body, finishReason: stringValue(first.finish_reason) },
      headers,
    );
  }

  return withHeaderUsage({ output: body }, headers);
}

const CLAUDE_USAGE_KEYS = {
  inputTokens: "input_tokens",
  outputTokens: "output_tokens",
  cacheReadInputTokens: "cache_read_input_tokens",
  cacheCreationInputTokens: "cache_creation_input_tokens",
} as const;

function claudeUsageFields(record: JsonRecord): SpanFields {
  const usage: NonNullable<SpanFields["usage"]> = {};
  for (const [key, source] of Object.entries(CLAUDE_USAGE_KEYS)) {
    const value = numberValue(record[source]);
    if (value !== undefined) usage[key as keyof typeof CLAUDE_USAGE_KEYS] = value;
  }
  const iterations = record.iterations;
  if (!Array.isArray(iterations)) return { usage };

  // Executor iterations are already in top-level usage; only compaction is additive.
  const first = Math.max(0, iterations.length - STREAM_CAPTURE_MAX_ITEMS);
  for (let index = first; index < iterations.length; index += 1) {
    const entry = iterations[index];
    if (!isRecord(entry) || entry.type !== "compaction") continue;
    for (const [key, source] of Object.entries(CLAUDE_USAGE_KEYS)) {
      const value = numberValue(entry[source]);
      const target = key as keyof typeof CLAUDE_USAGE_KEYS;
      if (value !== undefined) usage[target] = (usage[target] ?? 0) + value;
    }
  }
  return {
    usage,
    ...(first > 0 ? { attributes: { "telemetry.dev.capture.truncated": true } } : {}),
  };
}

function withHeaderUsage(fields: SpanFields, headers: JsonRecord | undefined): SpanFields {
  if (fields.usage && Object.keys(fields.usage).length > 0) return fields;

  return mergeFields(fields, headerUsageFields(headers));
}

function headerUsageFields(headers: JsonRecord | undefined): SpanFields {
  const usage = omitUndefined({
    inputTokens: headerNumber(headers?.["x-amzn-bedrock-input-token-count"]),
    outputTokens: headerNumber(headers?.["x-amzn-bedrock-output-token-count"]),
  });

  return { usage: Object.keys(usage).length > 0 ? usage : undefined };
}

function headerNumber<T>(value: T): number | undefined {
  const text = stringValue(value);

  if (text !== undefined) {
    const parsed = Number.parseInt(text, 10);

    return Number.isFinite(parsed) ? parsed : undefined;
  }

  return numberValue(value);
}

export class InvokeModelStreamState implements StreamState {
  readonly retention = new StreamRetention();
  private readonly chunks: unknown[] = [];
  private text = "";
  // Streamed tool calls by content block index, so a stream with text keeps them too.
  private readonly toolCalls = new Map<number, StreamedToolCall>();
  private usage: SpanFields["usage"];
  private finalUsage: NonNullable<SpanFields["usage"]> = {};
  private startUsage: NonNullable<SpanFields["usage"]> = {};
  private compaction: SpanFields = {};
  private finishReason: string | undefined;
  private error: Error | undefined;
  private errorFields: SpanFields | undefined;
  outputRecorded = false;
  reportError?: (cause: unknown) => void;
  feed<T>(event: T): boolean {
    if (!isRecord(event)) return false;
    const streamError = modeledStreamError(event);

    if (streamError) {
      this.error = streamError.error;
      this.errorFields = streamError.fields;

      return false;
    }

    const chunk = isRecord(event.chunk) ? event.chunk : undefined;
    const text = bytesToString(chunk?.bytes, true);

    if (text === undefined) return false;
    let parsed: JsonValue;

    try {
      parsed = JSON.parse(text) as JsonValue;
    } catch (cause) {
      // A blank chunk carries no output.
      if (!text.trim()) return false;
      // The chunk's output is lost. Handled here, not thrown, so the chunk-timing fallback does
      // not parse it again; the cut retention keeps no later chunk.
      this.retention.truncated = true;
      this.reportError?.(cause);

      return true;
    }

    if (this.retention.accept(parsed)) {
      this.chunks.push(parsed);
      this.text += textFromProviderChunk(parsed);
      feedToolCall(this.toolCalls, parsed);
    }

    this.outputRecorded = true;

    if (isRecord(parsed)) {
      const delta = isRecord(parsed.delta) ? parsed.delta : undefined;
      const message = isRecord(parsed.message) ? parsed.message : undefined;
      const messageUsage = isRecord(message?.usage) ? message?.usage : undefined;
      const usage = isRecord(parsed.usage) ? parsed.usage : undefined;

      for (const [key, source] of Object.entries(CLAUDE_USAGE_KEYS)) {
        const value = numberValue(usage?.[source]);
        if (value !== undefined) this.finalUsage[key as keyof typeof CLAUDE_USAGE_KEYS] = value;
      }
      // message_start counts exclude compaction like message_delta counts; metrics may not.
      this.startUsage = omitUndefined({
        ...this.startUsage,
        inputTokens: numberValue(messageUsage?.input_tokens) ?? this.startUsage.inputTokens,
        outputTokens: numberValue(messageUsage?.output_tokens) ?? this.startUsage.outputTokens,
        cacheReadInputTokens:
          numberValue(messageUsage?.cache_read_input_tokens) ??
          this.startUsage.cacheReadInputTokens,
        cacheCreationInputTokens:
          numberValue(messageUsage?.cache_creation_input_tokens) ??
          this.startUsage.cacheCreationInputTokens,
      });
      // An interrupted stream keeps message_start's iterations until a cumulative delta replaces them.
      const iterations = Array.isArray(usage?.iterations)
        ? usage.iterations
        : messageUsage?.iterations;
      if (Array.isArray(iterations)) this.compaction = claudeUsageFields({ iterations });

      const metrics = isRecord(parsed["amazon-bedrock-invocationMetrics"])
        ? parsed["amazon-bedrock-invocationMetrics"]
        : undefined;

      const outputs =
        Array.isArray(parsed.outputs) && isRecord(parsed.outputs[0])
          ? parsed.outputs[0]
          : undefined;

      const generation =
        Array.isArray(parsed.generations) && isRecord(parsed.generations[0])
          ? parsed.generations[0]
          : undefined;

      const messageStop = isRecord(parsed.messageStop) ? parsed.messageStop : undefined;
      const meta = isRecord(parsed.meta) ? parsed.meta : undefined;
      const billed = isRecord(meta?.billed_units) ? meta.billed_units : undefined;

      this.finishReason =
        stringValue(delta?.stop_reason) ??
        stringValue(parsed.stop_reason) ??
        stringValue(parsed.finish_reason) ??
        stringValue(outputs?.stop_reason) ??
        stringValue(generation?.finish_reason) ??
        stringValue(parsed.completionReason) ??
        stringValue(messageStop?.stopReason) ??
        this.finishReason;
      this.usage = omitUndefined({
        ...this.usage,
        inputTokens:
          numberValue(usage?.input_tokens) ??
          numberValue(metrics?.inputTokenCount) ??
          numberValue(parsed.inputTextTokenCount) ??
          numberValue(parsed.prompt_token_count) ??
          numberValue(billed?.input_tokens) ??
          this.usage?.inputTokens,
        outputTokens:
          numberValue(usage?.output_tokens) ??
          numberValue(metrics?.outputTokenCount) ??
          numberValue(parsed.totalOutputTextTokenCount) ??
          numberValue(parsed.generation_token_count) ??
          numberValue(billed?.output_tokens) ??
          this.usage?.outputTokens,
        cacheReadInputTokens:
          numberValue(usage?.cache_read_input_tokens) ?? this.usage?.cacheReadInputTokens,
        cacheCreationInputTokens:
          numberValue(usage?.cache_creation_input_tokens) ?? this.usage?.cacheCreationInputTokens,
      });
    }

    return providerChunkHasOutput(parsed);
  }

  finish(): SpanFields {
    const usage = { ...this.startUsage, ...this.usage, ...this.finalUsage };
    for (const key of Object.keys(CLAUDE_USAGE_KEYS) as (keyof typeof CLAUDE_USAGE_KEYS)[]) {
      const value = this.compaction.usage?.[key];
      const baseKey = key === "outputTokens" ? "outputTokens" : "inputTokens";
      // Invocation metrics have no documented compaction exclusion; never add to that base.
      if (
        value !== undefined &&
        (this.finalUsage[baseKey] !== undefined || this.usage?.[baseKey] === undefined)
      ) {
        usage[key] = (usage[key] ?? 0) + value;
      }
    }
    return mergeFields(
      omitUndefined({
        output:
          this.text || this.toolCalls.size > 0
            ? [
                {
                  role: "assistant",
                  parts: [
                    ...(this.text ? [{ type: "text", content: this.text }] : []),
                    ...[...this.toolCalls.values()].map((call) =>
                      omitUndefined({
                        type: "tool_call",
                        id: call.id,
                        name: call.name,
                        arguments: call.input ? (parseJson(call.input) ?? call.input) : {},
                      }),
                    ),
                  ],
                  finish_reason: this.finishReason,
                },
              ]
            : this.chunks,
        finishReason: this.finishReason,
        usage,
        attributes: this.compaction.attributes,
        error: this.error,
      }),
      this.errorFields,
    );
  }
}

interface StreamedToolCall {
  id: string | undefined;
  name: string | undefined;
  input: string;
}

/**
 * Adds a chunk's part of a tool call: Anthropic Claude `content_block_start` with a `tool_use`
 * block and `input_json_delta`, or Amazon Nova `contentBlockStart.start.toolUse` and
 * `contentBlockDelta.delta.toolUse.input`. The arguments arrive as JSON text in pieces.
 */
function feedToolCall<T>(calls: Map<number, StreamedToolCall>, value: T): void {
  if (!isRecord(value)) return;
  const claudeBlock = isRecord(value.content_block) ? value.content_block : undefined;
  const claudeDelta = isRecord(value.delta) ? value.delta : undefined;
  const novaStart = isRecord(value.contentBlockStart) ? value.contentBlockStart : undefined;
  const novaDelta = isRecord(value.contentBlockDelta) ? value.contentBlockDelta : undefined;
  const index =
    numberValue(value.index) ??
    numberValue(novaStart?.contentBlockIndex) ??
    numberValue(novaDelta?.contentBlockIndex);

  if (index === undefined) return;

  if (value.type === "content_block_start" && claudeBlock?.type === "tool_use") {
    calls.set(index, {
      id: stringValue(claudeBlock.id),
      name: stringValue(claudeBlock.name),
      input: "",
    });

    return;
  }

  const novaToolStart = isRecord(novaStart?.start) ? novaStart.start.toolUse : undefined;

  if (isRecord(novaToolStart)) {
    calls.set(index, {
      id: stringValue(novaToolStart.toolUseId),
      name: stringValue(novaToolStart.name),
      input: "",
    });

    return;
  }

  const call = calls.get(index);

  if (!call) return;
  const novaToolDelta = isRecord(novaDelta?.delta) ? novaDelta.delta.toolUse : undefined;

  const piece =
    value.type === "content_block_delta" && claudeDelta?.type === "input_json_delta"
      ? stringValue(claudeDelta.partial_json)
      : isRecord(novaToolDelta)
        ? stringValue(novaToolDelta.input)
        : undefined;

  if (piece) call.input += piece;
}

function textFromProviderChunk<T>(value: T): string {
  if (!isRecord(value)) return "";
  const delta = isRecord(value.delta) ? value.delta : undefined;

  const contentBlockDelta = isRecord(value.contentBlockDelta)
    ? value.contentBlockDelta
    : isRecord(value.content_block_delta)
      ? value.content_block_delta
      : undefined;

  const nestedDelta = isRecord(contentBlockDelta?.delta) ? contentBlockDelta?.delta : undefined;

  const generation =
    Array.isArray(value.generations) && isRecord(value.generations[0])
      ? value.generations[0]
      : undefined;

  return (
    stringValue(value.outputText) ??
    stringValue(value.generation) ??
    stringValue(value.completion) ??
    stringValue(value.text) ??
    stringValue(delta?.text) ??
    stringValue(nestedDelta?.text) ??
    (Array.isArray(value.outputs) && isRecord(value.outputs[0])
      ? stringValue(value.outputs[0].text)
      : undefined) ??
    stringValue(generation?.text) ??
    ""
  );
}

function providerChunkHasOutput<T>(value: T): boolean {
  if (!isRecord(value)) return false;
  const delta = isRecord(value.delta) ? value.delta : undefined;
  const novaDelta = isRecord(value.contentBlockDelta) ? value.contentBlockDelta.delta : undefined;
  const novaTool = isRecord(novaDelta) ? novaDelta.toolUse : undefined;

  return (
    textFromProviderChunk(value).length > 0 ||
    (isRecord(novaTool) && stringValue(novaTool.input) !== undefined) ||
    (typeof delta?.thinking === "string" && delta.thinking.length > 0) ||
    (typeof delta?.partial_json === "string" && delta.partial_json.length > 0)
  );
}
