# @telemetry-dev/anthropic

Anthropic SDK instrumentation for telemetry.dev. It wraps the Anthropic Messages API and emits OpenTelemetry GenAI spans through `@telemetry-dev/sdk`.

Docs: https://telemetry.dev/docs/integrations/anthropic

## Install

```sh
pnpm add @telemetry-dev/sdk @telemetry-dev/anthropic @anthropic-ai/sdk
```

Requires `@anthropic-ai/sdk` 0.110.0 or later, below 2, and `@telemetry-dev/sdk`, which needs Node.js 20.19.0 or later.

Set `TELEMETRY_DEV_API_KEY` for telemetry export and `ANTHROPIC_API_KEY` for Anthropic.

Versions of `@telemetry-dev/sdk` before 0.2.0 sent data to `https://ingest.telemetry.dev` by
default. That hostname reaches the same service and stays supported: if a firewall allows only it,
set `TELEMETRY_DEV_BASE_URL` to it.

## Per-client wrapping

```ts
import Anthropic from "@anthropic-ai/sdk";
import { init, shutdown } from "@telemetry-dev/sdk";
import { wrapAnthropic } from "@telemetry-dev/anthropic";

init({ serviceName: "anthropic-worker" });

const anthropic = wrapAnthropic(new Anthropic());
const response = await anthropic.messages.create({
  model: "claude-haiku-5-5",
  max_tokens: 256,
  messages: [{ role: "user", content: "Say hello." }],
});

await shutdown();
```

`wrapAnthropic(client)` mutates and returns that client. It is idempotent.

## Global instrumentation

```ts
import { instrumentAnthropic, uninstrumentAnthropic } from "@telemetry-dev/anthropic";

instrumentAnthropic();
// new Anthropic().messages.create(...) is now traced.
uninstrumentAnthropic();
```

Global instrumentation patches both the stable and beta `Messages.prototype.create`, so it covers `messages` and `beta.messages` on every client that loads the same copy of `@anthropic-ai/sdk` through `import` (see Limitations). Call it once during process startup. `uninstrumentAnthropic()` restores both methods.

## Instrumented surfaces

- `client.messages.create(...)`, including `stream: true` responses.
- `client.messages.stream(...)` when the SDK helper is used.
- `client.messages.parse(...)`, which routes through `create()`.
- `client.beta.messages.create(...)`, `stream(...)`, and `parse(...)`.
- `client.beta.messages.toolRunner(...)`: each model request in the tool loop records its own generation span.
- `client.beta.messages.thread(...)` in `@anthropic-ai/sdk` 1.2 or later: each `send()`, `stream()`, and `toolRunner()` request records its own generation span. The server keeps the thread, so from the second request on, the span's input has only the new messages, with no system instructions or tool definitions. From 1.2, `toolRunner()` on an `Anthropic` client also runs over a thread by default; pass `thread: false` to it to send, and record, the full history, system instructions, and tools on each request. Clients for other platforms, such as Bedrock and Vertex, do not support threads.
- Anthropic, Bedrock, Bedrock Mantle, and Vertex clients, including subclasses. Provider attributes are emitted as `anthropic`, `aws.bedrock` (Bedrock and Bedrock Mantle), or `gcp.vertex_ai`. `AnthropicAws` (Claude Platform on AWS) and `AnthropicFoundry` (Microsoft Foundry) serve the Anthropic API, so they are recorded as `anthropic`.

Captured request fields include model, max tokens, temperature and top-p (which only the types of `@anthropic-ai/sdk` 0.x have), stop sequences, system instructions, tools, and messages. Captured response fields include model, finish reason, content blocks, message id, and token usage including cache and thinking token details when Anthropic returns them.

## Streaming behavior

Streaming spans start when the request is made and end when the stream is consumed, closes early, or errors. The integration aggregates text, tool input JSON fragments, thinking deltas, signatures, usage, and the latest known stop reason before ending the span.

Reconstructed output is kept up to 16 MiB, and all streams in flight share the `batch.maxStreamBytes` bound of the core (64 MiB by default). The configured `maxAttributeLength` does not shrink these retention bounds; the core applies it to the exported attribute after the mask runs, with its `...[truncated]` marker, without setting `telemetry.dev.capture.truncated`. A stream that ends without `message_stop`, encounters a mapping failure, or
exceeds a capture bound sets `telemetry.dev.capture.truncated`. With a mask configured, incomplete
output is omitted because the mask cannot inspect the complete value. When output capture is
disabled, response IDs and models, finish reasons, usage, timing, and errors may still be recorded.
Capture flags do not gate stop sequences, the `sandbox.provider` (`anthropic`) and `sandbox.id` of
the container that ran a code execution tool, or caller-supplied metadata or raw attributes; redact
those separately when needed. Exception messages and stack traces are recorded only when both
`captureInput` and `captureOutput` are on, and pass through `mask`. Request tools and `tool_choice` are part of the captured input, so `captureInput: false` removes them. Each tool's type and name are still recorded in `gen_ai.tool.definitions`. With `captureInput` on, that attribute also holds each custom tool's description and input schema (as `parameters`), and passes through `mask`; with it off, it holds only the types and names.

## Native Claude SDK spans

`@anthropic-ai/sdk` 0.134.0 and later emits OpenTelemetry spans natively when the application registers a global tracer provider. Use this package or the native spans, not the two. If you use the two, each request has two spans.

To keep this package, turn off the native spans on each client:

```ts
const anthropic = wrapAnthropic(new Anthropic({ openTelemetry: false }));
```

With global instrumentation, set `ANTHROPIC_OPEN_TELEMETRY=false` before you make the clients. The Claude SDK reads this variable only for a client that has no `openTelemetry` option. For a client with this option, set `openTelemetry: false`.

To use the native spans instead of this package, refer to [Claude SDK](https://telemetry.dev/docs/integrations/claude-sdk). The Claude API can also send server-side spans to telemetry.dev. Refer to [Claude Platform](https://telemetry.dev/docs/integrations/claude-platform).

## Limitations

- `messages.countTokens`, `beta.messages.countTokens`, batches, and other non-Messages surfaces are not instrumented.
- Wrapped calls preserve `withResponse()` and `asResponse()`.
- If application code never consumes or closes a stream, the span cannot finish until the stream is finalized by the runtime.
- Global instrumentation patches the ES module build of the `@anthropic-ai/sdk` copy this package resolves. Clients loaded through `require()` use the package's CommonJS build, which has separate classes. The Bedrock, Vertex, AWS, and Foundry client packages depend on their own range of `@anthropic-ai/sdk`, so a package manager can also install them a separate copy. Wrap those clients with `wrapAnthropic()`.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/packages/anthropic/LICENSE).
