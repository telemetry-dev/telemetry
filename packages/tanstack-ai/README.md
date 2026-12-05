# @telemetry-dev/tanstack-ai

TanStack AI telemetry integration for [telemetry.dev](https://telemetry.dev). Middleware for
`chat()`, `decide()`, `embed()`, `summarize()`, `generateImage()`, `generateSpeech()`,
`generateTranscription()`, and `generateVideo()` / `getVideoJobStatus()` that streams every run to
the telemetry.dev ingest API. Other TanStack AI activities are not traced (see
[Limitations](#limitations)). Each `chat()` call produces a root span
(operation `chat`, or `invoke_agent` once tools are used), a `chat` span per agent-loop iteration,
and an `execute_tool` span per tool call — spans are typed by `gen_ai.operation.name`. All calls of
one conversation (`metadata.sessionId`, falling back to the chat's `threadId`) share one trace, with
the root of each call as a sibling in start order; the id is also stamped as
`gen_ai.conversation.id` on every span.

Docs: https://telemetry.dev/docs/integrations/tanstack-ai

## Install

```sh
npm install @telemetry-dev/tanstack-ai @tanstack/ai
```

Requires `@tanstack/ai >= 0.28.0 < 1` for `chat()`. The `decide()` activity requires
`@tanstack/ai >= 0.57.0`. Tracing of the other activities is tested against `@tanstack/ai` 0.57.0.

## Environment

| Variable                    | Required | Default                     | Notes                                                                                                                                                                                                                                          |
| --------------------------- | -------- | --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TELEMETRY_DEV_API_KEY`     | yes      | —                           | Ingest key (`td_live_…`). No key ⇒ the middleware is a complete no-op and warns once per process; `setLogLevel("error")` from `@telemetry-dev/tanstack-ai`, called after any `init()` and before you create the middleware, hides the warning. |
| `TELEMETRY_DEV_BASE_URL`    | no       | `https://api.telemetry.dev` | Trailing slashes are stripped.                                                                                                                                                                                                                 |
| `TELEMETRY_DEV_ENVIRONMENT` | no       | `production`                | Environment label on every trace.                                                                                                                                                                                                              |
| `OTEL_SERVICE_NAME`         | no       | `unknown_service`           | Service name on every trace.                                                                                                                                                                                                                   |

All four are also settable via `telemetryDev({ apiKey, baseUrl, environment, serviceName })`, which
takes precedence over the environment.

Earlier versions sent data to `https://ingest.telemetry.dev` by default. That hostname reaches the
same service and stays supported: if a firewall allows only it, set `TELEMETRY_DEV_BASE_URL` or
`baseUrl` to it.

Trace sampling uses `OTEL_TRACES_SAMPLER` / `OTEL_TRACES_SAMPLER_ARG`, which also control session roots.
The default is parent-based always-on.
Pass an OTel `Sampler` as `telemetryDev({ sampler })` to override the environment.
Real active parents keep their sampling decisions. The integration does not send dropped or record-only spans.
The [session sampling contract](https://github.com/telemetry-dev/telemetry/blob/main/packages/otel/README.md#correlation-attributes) lists environment modes and argument defaults.

## Usage

```ts
import { chat } from "@tanstack/ai";
import { openaiText } from "@tanstack/ai-openai";
import { telemetryDev } from "@telemetry-dev/tanstack-ai";

const stream = chat({
  adapter: openaiText("gpt-6-luna"),
  messages,
  metadata: { userId: "u_123", sessionId: "s_456", tenant: "acme" },
  middleware: [telemetryDev()],
});
```

TanStack AI 0.57.0 and newer can use the same middleware with `decide()`:

```ts
const result = await decide({
  adapter,
  state: ticket,
  questions,
  middleware: [telemetryDev()],
});
```

Evaluation telemetry includes the activity, request id, provider, requested model, duration, and
provider-reported token usage. TanStack AI's generation middleware does not expose the evaluation
state, questions, answers, or resolved response model, so the integration does not capture them.

### Embeddings, summaries, and media generation

Pass the same middleware to the other activities:

```ts
const telemetry = telemetryDev();

await embed({ adapter, input: "hello", middleware: [telemetry] });
await generateImage({ adapter, prompt, middleware: [telemetry] });
```

Each call emits one CLIENT span. Operation names follow the other telemetry.dev integrations:

| Activity                  | Span name                 | `gen_ai.operation.name` | `gen_ai.output.type` |
| ------------------------- | ------------------------- | ----------------------- | -------------------- |
| `embed()`                 | `embeddings`              | `embeddings`            | —                    |
| `summarize()`             | `summarize`               | `chat`                  | `text`               |
| `generateImage()`         | `generate_content image`  | `generate_content`      | `image`              |
| `generateSpeech()`        | `generate_content speech` | `generate_content`      | `speech`             |
| `generateTranscription()` | `generate_content text`   | `generate_content`      | `text`               |
| `generateVideo()`         | `generate_content video`  | `generate_content`      | `video`              |

The span records the provider, requested model, request id, the model the result reports
(`gen_ai.response.model`, except for `embed()`), duration, errors and aborts, and the token usage
the provider reports, including text, image, and audio token breakdowns and cost when present.
Duration and token metrics are recorded per call. The integration does not capture prompts,
input text, summaries, transcripts, or image, audio, and video payloads. Error messages and abort
reasons are recorded as-is and can contain sensitive content.

Video jobs are traced at the two points where TanStack AI calls middleware:

- `generateVideo()` without `stream` emits a span when the provider accepts the job. TanStack AI
  calls middleware only after the job is created, so this span marks job acceptance and has no
  meaningful duration; it records no duration metric.
- `getVideoJobStatus()` emits a span only for the poll that sees the job `completed` or `failed`,
  with the provider-reported usage. Polls that see `pending` or `processing` emit nothing.

Both spans carry the job id as `gen_ai.response.id` and, when no span is active, share one trace
derived from the job id, so a job created in one process and finished in another still lands in
one trace. `generateVideo({ stream: true })` emits one span from job creation to the terminal state,
with the job id once the job completes.

`metadata.userId` is recorded as the `user.id` span attribute and `metadata.sessionId` as
`gen_ai.conversation.id` (when absent, the chat's `threadId` is used); any remaining metadata keys
ride along as `td.metadata.<key>` attributes. Calls that share a conversation id share one trace.

A single `telemetryDev()` instance is **concurrency-safe**: per-run state is keyed by the chat's
middleware context, so you can create one at module scope and share it across overlapping `chat()`
calls:

```ts
const telemetry = telemetryDev();

// reuse in every handler
chat({ adapter, messages, middleware: [telemetry] });
```

### Serverless (Cloudflare Workers etc.)

By default the terminal hook awaits the ingest POST so the runtime doesn't tear down before it
flushes. Supply `waitUntil` to hand the POST off to the platform instead:

```ts
telemetryDev({ waitUntil: (p) => ctx.waitUntil(p) });
```

## What gets captured

- **Tokens:** input/output per iteration, plus cache-read, cache-write, reasoning, and
  text/image/audio token breakdowns and provider-reported cost when the adapter supplies them
  (`gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens`,
  `gen_ai.usage.reasoning.output_tokens`,
  `gen_ai.usage.{text,image,audio}.{input_tokens,output_tokens}`, `gen_ai.usage.cost`). Absent
  fields are omitted, never zeroed. Provider-reported cost takes precedence; otherwise, the server estimates standard token cost when
  reported usage and matching model pricing are available. Missing pricing leaves cost
  unavailable, not zero, and does not prevent tracing or token accounting.
- **Content:** the per-iteration request messages (`gen_ai.input.messages`, exactly what the
  adapter sends) and the assistant text (`gen_ai.output.messages`); tool calls carry
  `gen_ai.tool.call.arguments` / `gen_ai.tool.call.result`.
- **Sampling:** `gen_ai.request.temperature` / `top_p` / `max_tokens`, read across provider-native
  spellings (including Ollama's nested `options`).
- **Errors:** a run that errors or aborts is still flushed — open spans are closed with
  `status: "error"` and an `error.type` attribute (`"cancelled"` for aborts); failed tool calls get
  an `exception` event.
- **Structured output:** when `chat({ outputSchema })` finalizes through a separate
  structured-output model call, that call gets its own span (`gen_ai.output.type: "json"`, output
  set to the raw JSON) and its usage is counted alongside — never instead of — the agent loop's.
- **Metrics:** `gen_ai.client.operation.duration` per iteration and tool call, and
  `gen_ai.client.token.usage` per iteration, both following the OTel GenAI semantic conventions.

## Testing

To check your telemetry in tests without a network, pass a second argument to `telemetryDev()`.
`sendSpans` receives each flushed batch of sampled spans instead of posting it, and
`recordDuration` and `recordTokens` receive each metric point instead of recording it.

```ts
import { telemetryDev } from "@telemetry-dev/tanstack-ai";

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

The middleware still needs an API key, or it does nothing; any non-empty value works. Each
function you leave out keeps its default, so pass all three to keep the test offline. An error
thrown by `sendSpans` goes to `onError`. Each span in a batch is an OpenTelemetry `ReadableSpan`, so
a test can also read its `attributes` and `events`.

## Limitations

- **TTFT:** time-to-first-chunk is not currently reported.
- **Untraced activities:** `rerank()`, `generateAudio()`, `generateVoice()`, `generateWorld()`,
  and `generateLiveVideo()` accept the middleware but emit no spans or metrics.
- **Generation activities:** spans for `embed()`, `summarize()`, and the media activities are not
  linked to a chat conversation; `metadata`, `userId`, and `sessionId` apply to `chat()` only.
  Billing units that are not tokens (seconds, characters, images) are not recorded.
- **Video:** a streamed video run that fails carries no job id, because TanStack AI does not
  pass it to middleware before completion.
- **Summarize streams:** with `@tanstack/ai` 0.57.0, a native `summarize({ stream: true })` that
  fails mid-stream with a `RUN_ERROR` chunk reaches the middleware's `onFinish`, not `onError`, so
  its span records success.
- **Non-`Error` rejections:** with `@tanstack/ai` 0.57.0, when an `embed()`, `generateSpeech()`, or
  `generateTranscription()` adapter rejects with `null` or `undefined`, TanStack AI skips the
  middleware error hook (the call rejects with a `TypeError` instead), so no span is ended for that
  call.
- Middleware hook exceptions are wrapped in `try/catch` and routed to the optional `onError`
  callback so instrumentation can never break your chat.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/packages/tanstack-ai/LICENSE).
