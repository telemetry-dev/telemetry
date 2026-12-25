import { captureEnabled, type SpanFields } from "@telemetry-dev/sdk";

import {
  arrayValue,
  awsMetadataFields,
  isRecord,
  mergeFields,
  modeledStreamError,
  numberValue,
  omitUndefined,
  parseJson,
  promptAttributes,
  PROVIDER,
  stringValue,
  StreamRetention,
  type JsonRecord,
  type JsonValue,
  type StreamState,
} from "./internal.ts";

export type MessagePart = object;

export interface NormalizedMessage {
  role: string | undefined;
  parts: MessagePart[];
  finish_reason?: string;
}

export function converseRequestFields(input: JsonRecord): SpanFields {
  const inference = isRecord(input.inferenceConfig) ? input.inferenceConfig : {};
  const guardrail = isRecord(input.guardrailConfig) ? input.guardrailConfig : undefined;
  const attributes = { ...toolDefinitions(input.toolConfig), ...promptAttributes(input.messages) };

  return omitUndefined({
    provider: PROVIDER,
    model: stringValue(input.modelId),
    input: normalizeMessages(input.messages),
    systemInstructions: normalizeSystem(input.system),
    attributes: Object.keys(attributes).length > 0 ? attributes : undefined,
    temperature: numberValue(inference.temperature),
    topP: numberValue(inference.topP),
    maxTokens: numberValue(inference.maxTokens),
    stopSequences: arrayValue<string>(inference.stopSequences),
    metadata: guardrail
      ? omitUndefined({
          guardrail_id: stringValue(guardrail.guardrailIdentifier),
          guardrail_version: stringValue(guardrail.guardrailVersion),
        })
      : undefined,
  });
}

/**
 * The tools of `toolConfig` as `gen_ai.tool.definitions`: each tool's name, and with input
 * capture on its description and the JSON Schema of its input. A system tool is listed as
 * `system_tool`. The core SDK also strips descriptions and schemas with capture off; this check
 * keeps them out with a core older than that rule.
 */
function toolDefinitions(toolConfig: JsonValue | undefined): SpanFields["attributes"] {
  const tools = isRecord(toolConfig) ? toolConfig.tools : undefined;

  if (!Array.isArray(tools)) return undefined;
  const content = captureEnabled("input");

  const definitions = tools.flatMap((tool) => {
    if (!isRecord(tool)) return [];
    const system = isRecord(tool.systemTool) ? stringValue(tool.systemTool.name) : undefined;

    if (system !== undefined) return [{ type: "system_tool", name: system }];
    const spec = isRecord(tool.toolSpec) ? tool.toolSpec : undefined;
    const name = stringValue(spec?.name);

    if (name === undefined) return [];

    if (!content) return [{ type: "function", name }];
    const schema = isRecord(spec?.inputSchema) ? spec.inputSchema.json : undefined;

    // JSON.stringify leaves out the fields a tool does not set.
    return [
      { type: "function", name, description: stringValue(spec?.description), parameters: schema },
    ];
  });

  return definitions.length > 0 ? { "gen_ai.tool.definitions": toolsJson(definitions) } : undefined;
}

export function converseResponseFields<T>(output: T): SpanFields {
  const result: JsonRecord = isRecord(output) ? output : {};
  const usage = usageFromConverse(result.usage);
  const metrics = isRecord(result.metrics) ? result.metrics : undefined;
  const trace = isRecord(result.trace) ? result.trace : undefined;
  const promptRouter = isRecord(trace?.promptRouter) ? trace?.promptRouter : undefined;
  const guardrail = isRecord(trace?.guardrail) ? trace?.guardrail : undefined;
  const stopReason = stringValue(result.stopReason);
  const message = isRecord(result.output) ? result.output.message : undefined;

  return mergeFields(awsMetadataFields(result.$metadata), {
    output: normalizeOutputMessage(message, stopReason),
    usage,
    finishReason: stopReason,
    responseModel: stringValue(promptRouter?.invokedModelId),
    metadata: omitUndefined({
      server_latency_ms: numberValue(metrics?.latencyMs),
      guardrail_action: stringValue(result.guardrailAction) ?? stringValue(guardrail?.action),
      guardrail_action_reason: stringValue(guardrail?.actionReason),
    }),
  });
}

export function usageFromConverse<T>(value: T): SpanFields["usage"] | undefined {
  if (!isRecord(value)) return undefined;

  return omitUndefined({
    inputTokens: numberValue(value.inputTokens),
    outputTokens: numberValue(value.outputTokens),
    totalTokens: numberValue(value.totalTokens),
    cacheReadInputTokens: numberValue(value.cacheReadInputTokens),
    cacheCreationInputTokens: numberValue(value.cacheWriteInputTokens),
  });
}

export function normalizeMessages<T>(value: T): NormalizedMessage[] | undefined {
  const messages = arrayValue<JsonRecord>(value);

  if (!messages) return undefined;

  return messages.map((message) => ({
    role: stringValue(message.role),
    parts: normalizeContentList(message.content),
  }));
}

export function normalizeOutputMessage<T>(
  value: T,
  finishReason?: string,
): NormalizedMessage[] | undefined {
  if (!isRecord(value)) return undefined;

  const message = omitUndefined({
    role: stringValue(value.role),
    parts: normalizeContentList(value.content),
    finish_reason: finishReason,
  });

  return [message];
}

export function normalizeSystem<T>(value: T): MessagePart[] | undefined {
  const blocks = arrayValue<JsonRecord>(value);

  if (!blocks) return undefined;
  const parts = blocks.flatMap((block) => normalizeContentBlock(block));

  return parts.length > 0 ? parts : undefined;
}

function normalizeContentList<T>(value: T): MessagePart[] {
  const blocks = arrayValue<JsonRecord>(value);

  if (!blocks) return [];

  return blocks.flatMap((block) => normalizeContentBlock(block));
}

/** `ApplyGuardrail` content as sent, but with each image as a part without its bytes. */
export function guardrailContent<T>(value: T): object[] | undefined {
  return arrayValue<JsonRecord>(value)?.flatMap((block) =>
    isRecord(block.image) ? normalizeContentBlock(block) : [block],
  );
}

function normalizeContentBlock(block: JsonRecord): MessagePart[] {
  if (typeof block.text === "string")
    return [
      omitUndefined({
        type: "text",
        content: block.text,
        citations: arrayValue<unknown>(block.citations),
      }),
    ];

  const toolUse = isRecord(block.toolUse) ? block.toolUse : undefined;

  if (toolUse) {
    return [
      omitUndefined({
        type: "tool_call",
        id: stringValue(toolUse.toolUseId),
        name: stringValue(toolUse.name),
        arguments: toolUse.input,
      }),
    ];
  }

  const toolResult = isRecord(block.toolResult) ? block.toolResult : undefined;

  if (toolResult) {
    return [
      omitUndefined({
        type: "tool_call_response",
        id: stringValue(toolResult.toolUseId),
        response: simplifyToolResult(toolResult.content),
      }),
    ];
  }

  const reasoning = isRecord(block.reasoningContent) ? block.reasoningContent : undefined;

  if (reasoning) {
    const reasoningText = isRecord(reasoning.reasoningText) ? reasoning.reasoningText : undefined;

    return [
      {
        type: "reasoning",
        content:
          stringValue(reasoningText?.text) ?? (reasoning.redactedContent ? "[redacted]" : ""),
      },
    ];
  }

  for (const modality of ["image", "document", "video", "audio"] as const) {
    const media = isRecord(block[modality]) ? block[modality] : undefined;

    if (!media) continue;
    const format = stringValue(media.format);
    const source = isRecord(media.source) ? media.source : undefined;

    if (source?.bytes !== undefined) {
      return [
        omitUndefined({
          type: "blob",
          modality,
          mime_type: format ? `${modality}/${format}` : undefined,
        }),
      ];
    }

    const s3 = isRecord(source?.s3Location) ? source?.s3Location : undefined;
    const uri = stringValue(source?.uri) ?? stringValue(s3?.uri) ?? s3Uri(s3);

    if (uri) return [omitUndefined({ type: "uri", uri, modality, mime_type: format })];
  }

  const citationsContent = isRecord(block.citationsContent) ? block.citationsContent : undefined;

  if (citationsContent) {
    const contentBlocks = arrayValue<JsonRecord>(citationsContent.content) ?? [];
    const citations = arrayValue<JsonValue>(citationsContent.citations);

    return contentBlocks.flatMap((contentBlock) => {
      if (!citations) return normalizeContentBlock(contentBlock);

      return normalizeContentBlock({ ...contentBlock, citations });
    });
  }

  const guardContent = isRecord(block.guardContent) ? block.guardContent : undefined;

  if (guardContent) {
    const content = isRecord(guardContent.text) ? guardContent.text.text : guardContent.text;

    if (typeof content === "string") return [{ type: "text", content }];

    if (isRecord(guardContent.image)) return normalizeContentBlock({ image: guardContent.image });
  }

  try {
    return [{ type: "text", content: JSON.stringify(block) }];
  } catch {
    return [{ type: "text", content: "[unsupported content block]" }];
  }
}

function simplifyToolResult<T>(content: T): JsonValue {
  const blocks = arrayValue<JsonRecord>(content);

  if (!blocks) return isJsonValue(content) ? content : undefined;
  const text = blocks[0]?.text;

  if (blocks.length === 1 && typeof text === "string") return text;

  return blocks.flatMap((block) => normalizeContentBlock(block)) as JsonValue[];
}

function s3Uri(value: JsonRecord | undefined): string | undefined {
  const bucket = stringValue(value?.bucket);
  const key = stringValue(value?.key);

  return bucket && key ? `s3://${bucket}/${key}` : undefined;
}

interface StreamBlock {
  kind: "text" | "tool" | "reasoning" | "content";
  text?: string;
  toolUseId?: string;
  name?: string;
  input?: string;
  content?: JsonRecord;
  citations?: unknown[];
}

export class ConverseStreamState implements StreamState {
  readonly retention = new StreamRetention();
  private role = "assistant";
  private readonly blocks = new Map<number, StreamBlock>();
  private stopReason: string | undefined;
  private usage: SpanFields["usage"];
  private metadata: JsonRecord = {};
  private responseModel: string | undefined;
  private error: Error | undefined;
  private errorFields: SpanFields | undefined;
  outputRecorded = false;

  feed<T>(event: T): void {
    if (!isRecord(event)) return;
    const streamError = modeledStreamError(event);

    if (streamError) {
      this.error = streamError.error;
      this.errorFields = streamError.fields;

      return;
    }

    const messageStart = isRecord(event.messageStart) ? event.messageStart : undefined;

    if (messageStart) this.role = stringValue(messageStart.role) ?? this.role;

    const blockStart = isRecord(event.contentBlockStart) ? event.contentBlockStart : undefined;

    if (blockStart && this.retention.accept(blockStart.start ?? {})) {
      const index = numberValue(blockStart.contentBlockIndex) ?? this.blocks.size;
      const start = isRecord(blockStart.start) ? blockStart.start : undefined;
      const toolUse = isRecord(start?.toolUse) ? start?.toolUse : undefined;
      const toolResult = isRecord(start?.toolResult) ? start?.toolResult : undefined;
      const image = isRecord(start?.image) ? start?.image : undefined;
      this.blocks.set(
        index,
        toolUse
          ? {
              kind: "tool",
              toolUseId: stringValue(toolUse.toolUseId),
              name: stringValue(toolUse.name),
              input: "",
            }
          : toolResult
            ? {
                kind: "content",
                content: {
                  toolResult: omitUndefined({
                    toolUseId: stringValue(toolResult.toolUseId),
                    status: stringValue(toolResult.status),
                    content: [],
                  }),
                },
              }
            : image
              ? { kind: "content", content: { image } }
              : { kind: "text", text: "" },
      );
    }

    const deltaEvent = isRecord(event.contentBlockDelta) ? event.contentBlockDelta : undefined;

    const delta = isRecord(deltaEvent?.delta) ? deltaEvent.delta : {};

    if (deltaEvent && this.retention.accept(delta)) {
      const index = numberValue(deltaEvent.contentBlockIndex) ?? 0;
      const block = this.blocks.get(index) ?? { kind: "text", text: "" };
      const text = stringValue(delta.text);

      if (text !== undefined) {
        block.kind = "text";
        block.text = `${block.text ?? ""}${text}`;
      }

      const toolUse = isRecord(delta.toolUse) ? delta.toolUse : undefined;
      const input = stringValue(toolUse?.input);

      if (toolUse && input !== undefined) {
        block.kind = "tool";
        block.input = `${block.input ?? ""}${input}`;
      }

      const reasoning = isRecord(delta.reasoningContent) ? delta.reasoningContent : undefined;

      if (reasoning) {
        block.kind = "reasoning";
        block.text = `${block.text ?? ""}${stringValue(reasoning.text) ?? (reasoning.redactedContent ? "[redacted]" : "")}`;
      }

      const image = isRecord(delta.image) ? delta.image : undefined;

      if (image) {
        const content = isRecord(block.content) ? block.content : {};
        const current: JsonRecord = isRecord(content.image) ? content.image : {};
        block.kind = "content";
        block.content = { image: { ...current, ...image } };
      }

      const toolResult = arrayValue<JsonRecord>(delta.toolResult);

      if (toolResult) {
        const content = isRecord(block.content) ? block.content : {};
        const current: JsonRecord = isRecord(content.toolResult) ? content.toolResult : {};
        const currentContent = arrayValue<JsonValue>(current.content) ?? [];
        block.kind = "content";
        block.content = {
          toolResult: {
            ...current,
            content: [...currentContent, ...toolResult],
          },
        };
      }

      if (isRecord(delta.citation)) {
        block.citations = [...(block.citations ?? []), delta.citation];
      }

      this.blocks.set(index, block);
    }

    this.outputRecorded = true;
    const stop = isRecord(event.messageStop) ? event.messageStop : undefined;

    if (stop) this.stopReason = stringValue(stop.stopReason) ?? this.stopReason;

    const metadata = isRecord(event.metadata) ? event.metadata : undefined;

    if (metadata) {
      this.usage = usageFromConverse(metadata.usage) ?? this.usage;
      const metrics = isRecord(metadata.metrics) ? metadata.metrics : undefined;
      const trace = isRecord(metadata.trace) ? metadata.trace : undefined;
      const promptRouter = isRecord(trace?.promptRouter) ? trace?.promptRouter : undefined;
      const guardrail = isRecord(trace?.guardrail) ? trace?.guardrail : undefined;
      this.responseModel = stringValue(promptRouter?.invokedModelId) ?? this.responseModel;
      this.metadata = {
        ...this.metadata,
        ...omitUndefined({
          server_latency_ms: numberValue(metrics?.latencyMs),
          guardrail_action: stringValue(guardrail?.action),
          guardrail_action_reason: stringValue(guardrail?.actionReason),
        }),
      };
    }
  }

  finish(partial: boolean): SpanFields {
    const parts = [...this.blocks.entries()]
      .sort(([left], [right]) => left - right)
      .map(([, block]) => blockToPart(block));

    return mergeFields(
      omitUndefined({
        output:
          parts.length > 0
            ? [
                omitUndefined({
                  role: this.role,
                  parts,
                  finish_reason: partial ? undefined : this.stopReason,
                }),
              ]
            : undefined,
        finishReason: partial ? undefined : this.stopReason,
        usage: this.usage,
        responseModel: this.responseModel,
        metadata: Object.keys(this.metadata).length > 0 ? this.metadata : undefined,
        error: this.error,
      }),
      this.errorFields,
    );
  }
}

function isJsonValue<T>(value: T): value is T & JsonValue {
  return (
    value == null ||
    String(value) === value ||
    Number(value) === value ||
    Boolean(value) === value ||
    Array.isArray(value) ||
    isRecord(value)
  );
}

function blockToPart(block: StreamBlock) {
  if (block.kind === "tool") {
    return omitUndefined({
      type: "tool_call",
      id: block.toolUseId,
      name: block.name,
      arguments: block.input ? (parseJson(block.input) ?? block.input) : {},
    });
  }

  if (block.kind === "reasoning") return { type: "reasoning", content: block.text ?? "" };

  if (block.kind === "content" && block.content)
    return normalizeContentBlock(block.content)[0] ?? {};

  return omitUndefined({
    type: "text",
    content: block.text ?? "",
    citations: block.citations && block.citations.length > 0 ? block.citations : undefined,
  });
}

/**
 * The definitions as JSON, or only their types and names when a schema cannot be serialized,
 * such as one holding a BigInt or a cycle: the wrapper maps the request outside any catch.
 */
function toolsJson(definitions: Array<{ type: string; name?: string }>): string {
  try {
    return JSON.stringify(definitions);
  } catch {
    return JSON.stringify(definitions.map(({ type, name }) => ({ type, name })));
  }
}
