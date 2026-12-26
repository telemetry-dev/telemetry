# @telemetry-dev/bedrock

First-class AWS Bedrock instrumentation for the telemetry.dev TypeScript SDK.

Docs: https://telemetry.dev/docs/integrations/bedrock

This package instruments AWS SDK for JavaScript v3 clients for:

- `@aws-sdk/client-bedrock-runtime`
  - `Converse`
  - `ConverseStream`
  - `InvokeModel`
  - `InvokeModelWithResponseStream`
  - `ApplyGuardrail`
- `@aws-sdk/client-bedrock-agent-runtime`
  - `InvokeAgent`
  - `InvokeInlineAgent`
  - `Rerank`
  - `Retrieve`
  - `RetrieveAndGenerate`
  - `RetrieveAndGenerateStream`
  - `InvokeFlow`

Telemetry is emitted through the public `@telemetry-dev/sdk` span API. No AWS request payloads are mutated.

## Install

```sh
pnpm add @telemetry-dev/sdk @telemetry-dev/bedrock @aws-sdk/client-bedrock-runtime
# Agent Runtime support is optional:
pnpm add @aws-sdk/client-bedrock-agent-runtime
```

Requires `@aws-sdk/client-bedrock-runtime` 3.600.0 or a later 3.x release (and the same range for the optional `@aws-sdk/client-bedrock-agent-runtime`), and `@telemetry-dev/sdk`, which needs Node.js 20.19.0 or later.

## Quickstart

`init()` reads your project API key from the `TELEMETRY_DEV_API_KEY` environment variable, so set it before you start the app.

```ts
import { BedrockRuntimeClient, ConverseCommand } from "@aws-sdk/client-bedrock-runtime";
import { init, shutdown } from "@telemetry-dev/sdk";
import { wrapBedrock } from "@telemetry-dev/bedrock";

init({
  serviceName: "bedrock-app",
  environment: "production",
});

const bedrock = wrapBedrock(new BedrockRuntimeClient({ region: "us-east-1" }));

await bedrock.send(
  new ConverseCommand({
    modelId: "global.anthropic.claude-haiku-5-5",
    messages: [{ role: "user", content: [{ text: "Hello" }] }],
  }),
);

await shutdown();
```

Versions of `@telemetry-dev/sdk` before 0.2.0 sent data to `https://ingest.telemetry.dev` by
default. That hostname reaches the same service and stays supported: if a firewall allows only it,
set `TELEMETRY_DEV_BASE_URL` to it.

`wrapBedrock` is per-client and idempotent. It accepts any structural client with a `send(command, options?)` method, so it works with `BedrockRuntimeClient`, `BedrockRuntime`, and tests/fakes using real command objects.

## Global runtime instrumentation

```ts
import { instrumentBedrock, uninstrumentBedrock } from "@telemetry-dev/bedrock";

instrumentBedrock();
// BedrockRuntimeClient instances created before or after this point are instrumented.
uninstrumentBedrock();
```

Global instrumentation shadows `BedrockRuntimeClient.prototype.send`. It does not patch the shared Smithy base client, so other AWS SDK clients are untouched.

## Agent Runtime entrypoint

Agent Runtime support lives in a subpath so `@aws-sdk/client-bedrock-agent-runtime` can stay optional for runtime-only users.

```ts
import {
  BedrockAgentRuntimeClient,
  InvokeAgentCommand,
} from "@aws-sdk/client-bedrock-agent-runtime";
import { wrapBedrockAgents, instrumentBedrockAgents } from "@telemetry-dev/bedrock/agents";

const agent = wrapBedrockAgents(new BedrockAgentRuntimeClient({}));

await agent.send(
  new InvokeAgentCommand({
    agentId: process.env.BEDROCK_AGENT_ID!,
    agentAliasId: process.env.BEDROCK_AGENT_ALIAS_ID!,
    sessionId: crypto.randomUUID(),
    inputText: "Hello",
    enableTrace: true,
  }),
);

instrumentBedrockAgents({ captureAgentTrace: false });
```

## Options

| Option              | Default | Applies to            | Notes                                                                                                                                                                                                                                      |
| ------------------- | ------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `captureAgentTrace` | `true`  | Agent Runtime streams | Attaches the trace events of a request with `enableTrace: true` as `td.metadata.agent_trace`, filtered as described below; they hold the agent's action group calls and their results. With `false`, only trace usage and counts are kept. |

`td.metadata.agent_trace` is metadata, which is cut at `maxAttributeLength` when you set one but never passed to your `mask`, so each trace event is rebuilt from an explicit allowlist instead:

- Envelope fields: `agentId`, `agentAliasId`, `agentVersion`, `sessionId`, `collaboratorName`, `eventTime`, and the alias ARNs in `callerChain`.
- Content the agent sends to a model, tool, or guardrail (`modelInvocationInput`, `invocationInput`, `inputAssessments`) is kept as received when `captureInput` is on.
- Content that comes back (`modelInvocationOutput`, `rationale`, `observation`, `outputAssessments`, custom orchestration `event`) is kept as received when `captureOutput` is on.
- A failure reason (`failureTrace.failureReason`, and `td.metadata.failure_reason`) is free-form text, so it is kept only when both are on. `td.metadata.failure` always records that the invocation failed, with `td.metadata.failure_code` when AWS sends one.
- When a `mask` is set, all of this content is withheld.
- Withheld content and the trace structure around it keep only trace ids, step types, the foundation model, guardrail action, failure code, and the usage, timings, and `clientRequestId` from AWS's trace `metadata`.

Any other field, including unknown trace types and the AWS SDK's `$unknown` union member, is omitted even when both capture options are on; a content part that is kept is exported whole, including any fields inside it that are not listed here. Errors are not covered by this filtering: an AWS exception, including one raised inside the stream, records the provider's error message on the span when both `captureInput` and `captureOutput` are on, and the message passes through `mask`.

Output file names in `td.metadata.output_files` follow `captureOutput` the same way, and are withheld when a `mask` is set; file types are always kept.

## Signal coverage

All instrumented AWS responses/errors include `gen_ai.response.id` from the AWS request id, plus `aws.http.status_code`, `aws.request.attempts` when retries occurred, and `aws.request.total_retry_delay_ms` when the SDK exposes them.

| Operation                           | Span type                   | Span name                                             | Captured fields                                                                                                                                                                                        |
| ----------------------------------- | --------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Converse`                          | `generation`                | `chat {modelId}`                                      | normalized input/output messages, system instructions, sampling params, usage/cache usage, finish reason, request id, retry attempts, prompt-router response model, server latency, guardrail metadata |
| `ConverseStream`                    | `generation`                | `chat {modelId}`                                      | pull-through stream output, time-to-first-chunk, usage/latency from `metadata`, partial output on early break/error                                                                                    |
| `InvokeModel`                       | `generation` or `embedding` | `chat {modelId}` / `embeddings {modelId}`             | native JSON request/response bodies, provider-native sampling, provider-native usage, embedding output type                                                                                            |
| `InvokeModelWithResponseStream`     | `generation` or `embedding` | `chat {modelId}` / `embeddings {modelId}`             | provider-native chunk text where known, Anthropic Claude and Amazon Nova tool calls with their arguments, optional final `amazon-bedrock-invocationMetrics` usage                                      |
| `ApplyGuardrail`                    | `span`                      | `apply_guardrail {guardrailIdentifier}`               | guardrail input/output, action, action reason, request id                                                                                                                                              |
| `InvokeAgent` / `InvokeInlineAgent` | `agent`                     | `invoke_agent {agentId}` / `invoke_agent {agentName}` | user input, inline agent instruction, return-of-control results sent back, streamed answer, session/memory ids, alias id, trace usage aggregation, trace event count, return-control output            |
| `Rerank`                            | `span` (`rerank` operation) | `rerank {modelArn basename}`                          | queries, inline sources, model request fields, ranked results and scores, result counts, pagination metadata, request id                                                                               |
| `Retrieve`                          | `span`                      | `retrieve {knowledgeBaseId}`                          | query, retrieval results, guardrail action, result count metadata                                                                                                                                      |
| `RetrieveAndGenerate` / stream      | `generation`                | `retrieve_and_generate {modelArn basename}`           | input text, generated text, citations count, session id, guardrail action                                                                                                                              |
| `InvokeFlow`                        | `agent`                     | `invoke_flow {flowIdentifier}`                        | inputs, flow output events, completion reason                                                                                                                                                          |

## Message normalization

Converse messages follow the OpenTelemetry GenAI non-normative LLM-call examples:

- text blocks become `{ type: "text", content }`
- `toolUse` becomes `{ type: "tool_call", id, name, arguments }`
- `toolResult` becomes `{ type: "tool_call_response", id, response }`
- reasoning text becomes `{ type: "reasoning", content }`
- image/document/video/audio bytes become blob parts without byte content, also in `guardContent` blocks and in `ApplyGuardrail` content
- S3/URI sources become `{ type: "uri", uri, modality }`

InvokeModel captures provider-native JSON bodies verbatim. A body whose content type is not JSON is not captured, and that is not a failure. A JSON-typed or untyped response body that is not UTF-8 or not valid JSON records no output, sets `telemetry.dev.capture.truncated`, and is reported to `onError` (see below); a blank body records no output and is not a failure.

## Semantics and guarantees

- Provider is emitted as `amazon-bedrock`. This intentionally differs from the OpenTelemetry registry value `aws.bedrock` so telemetry.dev pricing keys match Bedrock model IDs exactly. The raw caller `modelId`, `modelArn`, or `foundationModel` is emitted as the model.
- Instrumentation is fail-open. Normalization, span updates, and span endings are guarded so telemetry failures do not break caller code. When the response of a successful non-streamed call (such as `Converse`, `InvokeModel`, `ApplyGuardrail`, `Rerank`, `Retrieve`, or `RetrieveAndGenerate`) fails to map, the failure is reported to `onError` and the span ends with the AWS response metadata, without output, and with `telemetry.dev.capture.truncated`; it is not marked failed. When a stream response's own fields fail to map, the failure is reported and the stream still records its output from its events.
- Requests are never modified. To read the response headers, the integration adds a middleware to each `InvokeModelCommand` object, but the input and the request that goes to AWS stay the same. This is especially important for AWS SigV4 signing and for application-level request object reuse.
- Streams are pull-through. The wrapper does not pre-buffer chunks and therefore preserves backpressure.
- Streams end spans exactly once. Exhaustion records full output and finish reason; early `break`, `return()`, `close()`, abort, or stream errors record partial output and set `telemetry.dev.capture.truncated`.
- Stream reconstruction (output, Agent trace events, and Agent output-file metadata) is kept up to 16 MiB, and all streams in flight share the `batch.maxStreamBytes` bound of the core (64 MiB by default); events past the bound still pass through to the caller. The configured `maxAttributeLength` does not shrink this bound; the core applies it to the exported attribute after the mask runs.
- A stream cut at the bound, stopped early, or failed sets `telemetry.dev.capture.truncated`. An event that fails to map, or a failure while the time to first chunk or an output-chunk timestamp is recorded, is reported to `onError`; only the first such failure of a stream is reported. A failure before the event's output is kept also sets the attribute, and no later text or content is kept; so does an `InvokeModel` stream chunk that is not UTF-8 or not JSON (a blank chunk holds no output and is skipped). Agent text is decoded across chunks, so a character split between two chunks is kept whole; Agent text that is not UTF-8, or a stream that ends inside a character, loses that text like a failed event and is reported; an Agent `returnControl` that arrives later still replaces the text output whole, also with a mask configured. A failure in the event's usage, metrics, Agent citations, or Agent trace summaries loses only that metadata and does not set the attribute, and so does a timing failure. A failure while Agent trace content (`captureAgentTrace`) or output-file metadata is captured loses that metadata and sets the attribute, but later text is still kept, also with a mask configured. A stream whose output fails to map when it ends records no output and sets the attribute; the stream still ends normally for the caller. With a mask configured, its incomplete reconstructed output is omitted because the mask cannot inspect the complete value. Agent trace events and output-file metadata share the bound but may use at most half of it, and dropping them only sets the attribute (after a dropped trace, later traces are dropped too); Agent text is omitted only when a text chunk was dropped or failed to map, or the stream stopped early or failed. A normally exhausted Agent stream that returned control keeps its complete `returnControl` output even if earlier text or metadata passed the bound; an early stop or failure still omits the output when a mask is configured.
- `AbortSignal` passed to `send(command, { abortSignal })` is forwarded untouched. Pre-response aborts end the span with the thrown abort error. Mid-stream aborts end the span with partial output and the stream error.
- `Rerank` input and results are bounded to 16 MiB each. A value over the bound sets `telemetry.dev.capture.truncated`. Without a mask, the bounded part is kept. With a mask configured, that value is omitted because the mask cannot inspect the complete value. Input is omitted before the span starts, so a custom `sampler` sees the bounded input when no mask is configured.
- Callback-style `send(command, callback)` and `send(command, options, callback)` calls are instrumented; callbacks receive the original data/error while the span is ended before callback invocation.

## Coverage gaps

The following calls pass through unless a supported operation above is used:

- `CountTokens`
- `InvokeGuardrailChecks`
- `InvokeModelWithBidirectionalStream`
- `StartAsyncInvoke`, `GetAsyncInvoke`, `ListAsyncInvokes`
- Agent Runtime session CRUD
- `GenerateQuery`
- `OptimizePrompt`
- `AgenticRetrieveStream`

The integration finds a command by its class, so it also traces bundled or minified apps and subclasses of a command. If the app loads a different copy of the AWS SDK than this package, the integration finds a command only by its class name. Keep the class names when you bundle such an app (for example, with `keepNames` in esbuild), because a bundler can rename a class also without minification.

Provider-native `InvokeModel` usage is best-effort. Anthropic Claude, Amazon Titan/Nova, Meta Llama, and Titan embeddings expose known token fields. Cohere and Mistral text models do not consistently include usage in the JSON body; for a non-streamed call, the counts then come from the Bedrock response headers. Spans still capture request/response bodies and finish reasons where present.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/packages/bedrock/LICENSE).
