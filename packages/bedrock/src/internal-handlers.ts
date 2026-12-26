import type { JsonRecord, OpHandler, StreamState } from "./internal.ts";
import {
  AgentStreamState,
  FlowStreamState,
  RagStreamState,
  agentRequestFields,
  flowName,
  flowRequestFields,
  inlineAgentRequestFields,
  ragName,
  ragRequestFields,
  ragResponseFields,
  rerankName,
  rerankRequestFields,
  rerankResponseFields,
  retrieveRequestFields,
  retrieveResponseFields,
} from "./agent-handlers.ts";
import { ConverseStreamState, converseRequestFields, converseResponseFields } from "./converse.ts";
import {
  invokeModelRequestFields,
  invokeModelResponseFields,
  invokeModelSpanName,
  InvokeModelStreamState,
  isEmbeddingModel,
} from "./invoke-model.ts";
import {
  awsMetadataFields,
  mergeFields,
  omitUndefined,
  PROVIDER,
  stringValue,
  streamResponseFields,
  wrapAsyncIterable,
  endSpan,
  endSpanWithBoundedOutput,
  type BedrockInstrumentationOptions,
} from "./internal.ts";

export const RUNTIME_HANDLERS = {
  ConverseCommand: {
    spanName: (input) => `chat ${stringValue(input.modelId) ?? "unknown"}`,
    spanType: () => "generation",
    requestFields: converseRequestFields,
    onResult(result, span) {
      endSpan(span, converseResponseFields(result));

      return result;
    },
  },
  ConverseStreamCommand: {
    spanName: (input) => `chat ${stringValue(input.modelId) ?? "unknown"}`,
    spanType: () => "generation",
    requestFields: converseRequestFields,
    onResult: streamResult("stream", () => new ConverseStreamState(), { trackOutputChunks: true }),
  },
  InvokeModelCommand: {
    spanName: invokeModelSpanName,
    spanType: (input) => (isEmbeddingModel(input.modelId) ? "embedding" : "generation"),
    requestFields: invokeModelRequestFields,
    onResult(result, span, _t0, input) {
      endSpan(span, invokeModelResponseFields(input, result));

      return result;
    },
  },
  InvokeModelWithResponseStreamCommand: {
    spanName: invokeModelSpanName,
    spanType: (input) => (isEmbeddingModel(input.modelId) ? "embedding" : "generation"),
    requestFields: invokeModelRequestFields,
    onResult: streamResult("body", () => new InvokeModelStreamState(), { trackOutputChunks: true }),
  },
  ApplyGuardrailCommand: {
    spanName: (input) => `apply_guardrail ${stringValue(input.guardrailIdentifier) ?? "unknown"}`,
    spanType: () => "span",
    requestFields: (input) => ({
      provider: PROVIDER,
      input: omitUndefined({
        source: input.source,
        content: input.content,
        guardrailIdentifier: input.guardrailIdentifier,
        guardrailVersion: input.guardrailVersion,
      }),
    }),
    onResult(result, span) {
      const response = result as JsonRecord;
      endSpan(
        span,
        mergeFields(awsMetadataFields(response.$metadata), {
          output: omitUndefined({ outputs: response.outputs, assessments: response.assessments }),
          metadata: omitUndefined({
            guardrail_action: stringValue(response.action),
            guardrail_action_reason: stringValue(response.actionReason),
          }),
        }),
      );

      return result;
    },
  },
} satisfies Record<string, OpHandler>;

export const AGENT_HANDLERS = {
  InvokeAgentCommand: {
    spanName: (input) => `invoke_agent ${stringValue(input.agentId) ?? "unknown"}`,
    spanType: () => "agent",
    requestFields: agentRequestFields,
    onResult: streamResult("completion", (options) => new AgentStreamState(options)),
  },
  InvokeInlineAgentCommand: {
    spanName: (input) => `invoke_agent ${stringValue(input.agentName) ?? "inline-agent"}`,
    spanType: () => "agent",
    requestFields: inlineAgentRequestFields,
    onResult: streamResult("completion", (options) => new AgentStreamState(options)),
  },
  RerankCommand: {
    spanName: rerankName,
    spanType: () => "span",
    requestFields: rerankRequestFields,
    onResult(result, span) {
      endSpanWithBoundedOutput(span, rerankResponseFields(result));

      return result;
    },
  },
  RetrieveCommand: {
    spanName: (input) => `retrieve ${stringValue(input.knowledgeBaseId) ?? "unknown"}`,
    spanType: () => "span",
    requestFields: retrieveRequestFields,
    onResult(result, span) {
      endSpan(span, retrieveResponseFields(result));

      return result;
    },
  },
  RetrieveAndGenerateCommand: {
    spanName: ragName,
    spanType: () => "generation",
    requestFields: ragRequestFields,
    onResult(result, span) {
      endSpan(span, ragResponseFields(result));

      return result;
    },
  },
  RetrieveAndGenerateStreamCommand: {
    spanName: ragName,
    spanType: () => "generation",
    requestFields: ragRequestFields,
    onResult: streamResult("stream", () => new RagStreamState()),
  },
  InvokeFlowCommand: {
    spanName: flowName,
    spanType: () => "agent",
    requestFields: flowRequestFields,
    onResult: streamResult("responseStream", () => new FlowStreamState()),
  },
} satisfies Record<string, OpHandler>;

/** Records the stream that a response has under `key`; without one, the span ends at once. */
function streamResult(
  key: string,
  createState: (options: BedrockInstrumentationOptions) => StreamState,
  { trackOutputChunks = false } = {},
): OpHandler["onResult"] {
  return (result, span, t0, _input, options, reportError) => {
    const response = result as JsonRecord;

    const base = () =>
      mergeFields(awsMetadataFields(response.$metadata), {
        metadata: omitUndefined({
          bedrock_session_id: stringValue(response.sessionId),
          bedrock_memory_id: stringValue(response.memoryId),
        }),
      });

    if (!response[key]) {
      endSpan(span, base());

      return result;
    }

    return {
      ...response,
      [key]: wrapAsyncIterable(
        response[key],
        createState(options),
        span,
        t0,
        streamResponseFields(response, reportError, base),
        reportError,
        trackOutputChunks,
      ),
    };
  };
}
