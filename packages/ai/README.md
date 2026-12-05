# @telemetry-dev/ai-sdk

Vercel AI SDK telemetry integration for [telemetry.dev](https://telemetry.dev). Streams AI SDK
runs to the telemetry.dev ingest API.

Docs: https://telemetry.dev/docs/integrations/vercel-ai-sdk

The package ships one entry per supported `ai` major:

- `@telemetry-dev/ai-sdk` — for `ai@7`. Covers `generateText` / `streamText` / `Agent` /
  `generateObject` / `streamObject` / `embed` / `embedMany` / `rerank` /
  `experimental_evaluate`.
- `@telemetry-dev/ai-sdk/v6` — for `ai@6`. Covers `generateText` / `streamText` / `Agent`.

Each call produces a root span (operation `chat`, or `invoke_agent` once tools are used;
`embeddings` / `rerank` / `evaluate` for those operations), a client span per model call, and an
`execute_tool` span per tool call — spans are typed by `gen_ai.operation.name`. Calls that carry a `sessionId` share
one trace per session (the root of each call is a sibling under a session parent that is never
emitted, so the trace shows the calls in start order); a call without a session id is its own
trace. The session is also stamped as `gen_ai.conversation.id` on every span.

On `ai@7`, language-model requests and a tool's `execute` run inside the step/tool span context, so
auto-instrumented provider spans and nested AI SDK calls made from within a tool parent into the
outer call's trace instead of starting their own.
Evaluation calls have correlated root and model spans, but AI SDK does not expose an evaluation
execution wrapper, so provider HTTP spans do not automatically parent to the evaluation model span.

Provider-executed tools exposed through a completed model-call callback are recorded as
zero-duration `extension` spans when their final result is observed. AI SDK does not expose their
execution timing, so they are excluded from the `execute_tool` duration histogram. If the call ends
after the SDK confirms a valid provider-tool execution but before it reports a final result, the
span remains non-error and records that the result was not observed. Calls awaiting or denied
approval are omitted because no execution occurred. A confirmed tool call flagged as invalid is
recorded as an error unless a later concrete result resolves it. AI SDK does not expose partial
provider-tool stream content to telemetry before an abort or error.

## Install

```sh
npm install @telemetry-dev/ai-sdk ai
```

Requires `ai >= 6.0.111 < 8` (import from the entry matching your major).
Evaluation telemetry requires `ai >= 7.0.111`.

## Media and batch wrappers

AI SDK telemetry hooks do not cover media or batch APIs. Wrap the functions supplied by your
installed `ai` version instead; this package does not import version-specific runtime exports:

```ts
import { generateImage, experimental_generateSpeech, experimental_transcribe } from "ai";
import {
  wrapGenerateImage,
  wrapGenerateSpeech,
  wrapTranscribe,
  type TelemetryDevOptions,
} from "@telemetry-dev/ai-sdk"; // use /v6 with ai@6

const telemetryOptions = {
  apiKey: process.env.TELEMETRY_DEV_API_KEY,
} satisfies TelemetryDevOptions;
const generateImageWithTelemetry = wrapGenerateImage(generateImage, telemetryOptions);
const generateSpeechWithTelemetry = wrapGenerateSpeech(
  experimental_generateSpeech,
  telemetryOptions,
);
const transcribeWithTelemetry = wrapTranscribe(experimental_transcribe, telemetryOptions);
```

`wrapGenerateVideo` wraps the caller-provided `experimental_generateVideo` in the same way. Media
spans use `generate_content` with output type `image`, `speech`, `text`, or `video`. They record
model/provider metadata, image token usage when the SDK reports it, output image/video counts,
transcription duration, and speech input character count. Binary inputs and outputs are never
captured.

Each wrapper resolves its own telemetry configuration. Options passed to `telemetryDev()` are not
inherited; pass the same options as the wrapper's second argument, or configure the corresponding
environment variables.

The root entry also exports `wrapStartBatch`, `wrapGetBatchStatus`, `wrapCancelBatch`, and
`wrapGetBatchResults`. These wrappers require `ai >= 7.0.55 < 8`, when the corresponding
experimental batch functions became available. Each network operation gets its own bounded span;
no span remains open for the asynchronous job lifetime. A results span remains open only while its
returned `ReadableStream` or async iterable is consumed, so it can report the observed item count.
If a results stream is never consumed or cancelled, that retrieval span cannot be completed.

## Environment

| Variable                    | Required | Default                     | Notes                                                                                                                                                                                                                                       |
| --------------------------- | -------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TELEMETRY_DEV_API_KEY`     | yes      | —                           | Ingest key (`td_live_…`). No key ⇒ the integration is a complete no-op and warns once per process; `setLogLevel("error")` from `@telemetry-dev/ai-sdk`, called after any `init()` and before you create the integration, hides the warning. |
| `TELEMETRY_DEV_BASE_URL`    | no       | `https://api.telemetry.dev` | Trailing slashes are stripped.                                                                                                                                                                                                              |
| `TELEMETRY_DEV_ENVIRONMENT` | no       | `production`                | Environment label on every trace.                                                                                                                                                                                                           |
| `OTEL_SERVICE_NAME`         | no       | `unknown_service`           | Service name on every trace.                                                                                                                                                                                                                |

All four are also settable via `telemetryDev({ apiKey, baseUrl, environment, serviceName })`, which
takes precedence over the environment.

Earlier versions sent data to `https://ingest.telemetry.dev` by default. That hostname reaches the
same service and stays supported: if a firewall allows only it, set `TELEMETRY_DEV_BASE_URL` or
`baseUrl` to it.

Trace sampling uses `OTEL_TRACES_SAMPLER` / `OTEL_TRACES_SAMPLER_ARG`, which also control session roots.
The default is parent-based always-on.
Pass an OTel `Sampler` as `telemetryDev({ sampler })` to override the environment for version 6 or version 7.
Real active parents keep their sampling decisions. The integration does not send dropped or record-only spans.
The [session sampling contract](https://github.com/telemetry-dev/telemetry/blob/main/packages/otel/README.md#correlation-attributes) lists environment modes and argument defaults.

## Usage (ai@7)

```ts
import { generateText } from "ai";
import { telemetryDev } from "@telemetry-dev/ai-sdk";

const { text } = await generateText({
  model,
  prompt: "Summarize the incident report.",
  runtimeContext: { userId: "u_123", sessionId: "s_456", tenant: "acme" },
  telemetry: {
    functionId: "summarize-incident",
    includeRuntimeContext: { userId: true, sessionId: true, tenant: true },
    integrations: [telemetryDev()],
  },
});
```

AI SDK exports evaluation as `experimental_evaluate`:

```ts
import { experimental_evaluate } from "ai";
import { telemetryDev } from "@telemetry-dev/ai-sdk";

await experimental_evaluate({
  model: evaluationModel,
  state,
  questions,
  telemetry: { integrations: [telemetryDev()] },
});
```

`functionId` becomes the root-span name (it defaults to `chat`, or `embeddings` / `rerank` /
`evaluate` for those operations). User context flows through the call-level `runtimeContext`
option — **by default none of it reaches telemetry integrations**; opt keys in per call via
`telemetry.includeRuntimeContext: { <key>: true }`. Of the included keys, `userId` is recorded as
the `user.id` span attribute and `sessionId` as `gen_ai.conversation.id`; any remaining included
keys ride along as `td.metadata.<key>` attributes. Calls that share a `sessionId` share one trace;
a call without one is its own trace.

AI SDK records inputs and outputs by default. Each step's `chat` span records the step's
instructions (the call's `instructions`, or a `prepareStep` override; `system` on `ai@6`) as
`gen_ai.system_instructions`, next to its input messages, and the tools offered to the model in
`gen_ai.tool.definitions`: each tool's type and name, and its description and input JSON Schema
(as `parameters`). On `ai@6`, a schema is recorded when it is a `jsonSchema()` schema or a schema
that converts itself to JSON Schema, such as zod 4. Inputs also include tool arguments and
results, including provider tools, which can contain shell commands, code, search data, or MCP
payloads. To suppress payload capture:

```ts
telemetry: {
  recordInputs: false,
  recordOutputs: false,
  integrations: [telemetryDev()],
}
```

These flags omit prompt, instructions, tool description and schema, response, tool-argument,
tool-result, and detailed error payloads. Tool
identity, status, error type, token usage, and other non-payload metadata are still recorded. On
text generation steps, model warning messages are reduced to a generic "Model warning" unless both
input and output recording are enabled; a warning that supplies a string `type` still records it
as `warning.type`.

To redact payloads instead of dropping them, pass a `mask` to `telemetryDev()`:

```ts
telemetryDev({
  mask: (value, { key }) => redact(value, key),
});
```

The mask receives each payload before it is JSON-stringified: prompt and response messages, tool
arguments and results (including provider-executed tools), detailed error messages including
failed tool calls (`key` is `exception.message`), and model warning text (`key` is
`log.message`). For other payloads `key` is the attribute being written, such as
`gen_ai.input.messages` or `gen_ai.tool.call.result`. It runs only on payloads that
`recordInputs` and `recordOutputs` allow. Returning `undefined` omits the payload. If the mask
throws, the payload is omitted, an error message falls back to a generic text, and the error goes
to `onError`. The mask does not see `runtimeContext` keys recorded as `user.id`,
`gen_ai.conversation.id`, or `td.metadata.*`; leave out keys that should not be recorded. The
media and batch wrappers record no payloads; when a `mask` is passed to a wrapper, a failed call
records the masked error message as its status and exception message, or a generic text when the
mask omits it or throws, and no stack trace.

The mask sees only error messages. Error names and error types (`error.type` and
`exception.type`) are recorded unmasked. Without a mask, a wrapper records the original error,
and OpenTelemetry uses its `code`, when it has one, as `exception.type`. With a mask, a wrapper
records the exception as `{ name, message }`, so `code` is not used: a file-not-found error with
code `ENOENT` is recorded with type `Error`.

`ai@7` still accepts `experimental_telemetry` as a deprecated alias for `telemetry`.

### Global registration

```ts
import { registerTelemetry } from "ai";
import { telemetryDev } from "@telemetry-dev/ai-sdk";

registerTelemetry(telemetryDev());
```

A single global instance is concurrency-safe on `ai@7`: state is keyed by the SDK's per-call
`callId`, so overlapping concurrent generations produce disjoint traces.

### Serverless (Cloudflare Workers etc.)

By default the end-of-call flush awaits the ingest POST so the runtime doesn't tear down before it
completes. Supply `waitUntil` to hand the POST off to the platform instead:

```ts
telemetryDev({ waitUntil: (p) => ctx.waitUntil(p) });
```

## Usage (ai@6)

```ts
import { generateText } from "ai";
import { telemetryDev } from "@telemetry-dev/ai-sdk/v6";

const { text } = await generateText({
  model,
  prompt: "Summarize the incident report.",
  experimental_telemetry: {
    functionId: "summarize-incident",
    metadata: { userId: "u_123", sessionId: "s_456", tenant: "acme" },
    integrations: [telemetryDev()],
  },
});
```

`metadata.userId` / `metadata.sessionId` / remaining keys map to the same attributes as the
`runtimeContext` keys above (no opt-in filter exists on `ai@6`).

The `mask` option works the same way on `ai@6`, but this entry has no `recordInputs` /
`recordOutputs` gate, so the mask receives every payload. As on `ai@7`, it does not see
`metadata`.

> **Caveat (ai@6 only):** a single globally-registered instance holds mutable per-generation state
> and is **not** safe for overlapping concurrent generations. Prefer the per-call form above —
> pass a fresh `telemetryDev()` per call so overlapping generations never interleave.

## Logs

Alongside spans, each run emits structured logs (shown on the trace and the Logging page):

- One **info** log per text-generation turn — `Generation completed (<finish_reason>)`, with
  `: <in> in / <out> out tokens` appended when the model reported usage (an **error** log instead
  when `finishReason === "error"`, and a `Generation aborted` **info** log when a streaming call
  is aborted on `ai@7`).
- An **error** `exception` event on each failed tool call; successful tool calls emit no extra
  log.
- A **warn** log for each model warning (unsupported settings, etc.).

Logs are emitted as OTLP span events on the owning span (sent on the same `/v1/traces` request), so
they correlate to the turn/tool they describe.

## Testing

To check your telemetry in tests without a network, pass a second argument to `telemetryDev()`.
`sendSpans` receives each flushed batch of sampled spans instead of posting it, and
`recordDuration` and `recordTokens` receive each metric point instead of recording it. The media
and batch wrappers, and the `/v6` entry, take the same object as their last argument.

```ts
import { telemetryDev } from "@telemetry-dev/ai-sdk";

const spanNames: string[] = [];
const tokens: number[] = [];

const telemetry = telemetryDev(
  { apiKey: "td_live_test" },
  {
    sendSpans: async (batch) => {
      spanNames.push(...batch.map((span) => span.name));
    },
    recordDuration: () => {},
    recordTokens: (_type, count) => {
      tokens.push(count);
    },
  },
);
```

The integration still needs an API key, or it does nothing; any non-empty value works. Each
function you leave out keeps its default, so pass all three to keep the test offline. An error
thrown by `sendSpans` goes to `onError`. Each span in a batch is an OpenTelemetry `ReadableSpan`, so
a test can also read its `attributes` and `events`.

## Limitations

On `ai@7` (root entry):

- **TTFT** is captured for streaming text steps (from the SDK's
  `performance.timeToFirstOutputMs`) and emitted as `gen_ai.client.operation.time_to_first_chunk`.
- **Thrown errors** are captured via the SDK's `onError` telemetry hook: the trace is flushed with
  `status: "error"` and an `exception` event.
- `generateObject` / `streamObject` / `embed` / `embedMany` / `rerank` are covered.
- `experimental_evaluate` telemetry is covered with `ai >= 7.0.111`.
- Experimental realtime APIs are not instrumented.

On `ai@6` (`/v6` entry) all three remain limitations:

- **Supported entry points:** integration hooks fire only for `generateText`, `streamText`, and
  `Agent`. `generateObject` / `streamObject` do **not** fire them and emit no telemetry.
- **TTFT:** there is no first-chunk/TTFT signal on any `ai@6` integration hook, so it is never
  sent by this client on `ai@6`.
- **Thrown errors:** a generation that throws never reaches `onFinish`, so no trace is emitted for
  it. A non-throwing failure (`finishReason === "error"`) and failed tool calls **are** captured
  and marked `status: "error"`.

On both majors:

- **Cost:** this client does not send cost. The server estimates standard token cost when reported usage and
  matching model pricing are available. Missing pricing leaves cost unavailable, not zero,
  and does not prevent tracing or token accounting.
- Integration hook exceptions are swallowed by the AI SDK; this client additionally wraps every
  hook in `try/catch` and routes errors to the optional `onError` callback so instrumentation can
  never break your generation.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/packages/ai/LICENSE).
