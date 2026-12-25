# @telemetry-dev/eve

Eve telemetry integration for [telemetry.dev](https://telemetry.dev). It wires Vercel's
[Eve](https://eve.dev) agent framework to telemetry.dev through Eve's native OpenTelemetry,
lifecycle-hook, and HTTP-client surfaces.

Docs: https://telemetry.dev/docs/integrations/eve

## Install

```sh
npm install @telemetry-dev/eve eve
```

Requires `eve >=1.9.0 <2` and Node.js 24 or newer.

## Environment

| Variable                    | Required | Default                     | Notes                                                                                                                                                                                                                                                                                                                                                              |
| --------------------------- | -------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `TELEMETRY_DEV_API_KEY`     | yes      | —                           | Ingest key (`td_live_…`). No key ⇒ the integration sends nothing and warns once per process on stderr. Pass `enabled: false` to turn it off without the warning, or `logLevel: "error"` to hide it; `telemetryDevOtelIntegration()` has no `enabled` option: call `setLogLevel("error")` from this package before you call it, or leave it out when no key is set. |
| `TELEMETRY_DEV_BASE_URL`    | no       | `https://api.telemetry.dev` | Trailing slashes are stripped.                                                                                                                                                                                                                                                                                                                                     |
| `TELEMETRY_DEV_ENVIRONMENT` | no       | `production`                | Environment label on every trace/log.                                                                                                                                                                                                                                                                                                                              |
| `OTEL_SERVICE_NAME`         | no       | SDK default                 | Used by the hook and the client wrapper. eve sets the service name of its server spans to the agent name.                                                                                                                                                                                                                                                          |

All four are also settable through SDK options. `eve dev` loads them from the app's `.env` file.
`telemetryDevHook()` and `wrapEveClient()` share one SDK instance per process: pass options to one
of them; whichever initializes first wins. Pass `serviceName` or set `OTEL_SERVICE_NAME` for them.

Don't also call `init()` from `@telemetry-dev/sdk` in the same process: the hook or the wrapper
replaces a client that `init()` made earlier. Every later span of the app then uses the options of
the hook or the wrapper, so pass all your options there, such as `captureInput`, `captureOutput`,
`mask`, and `sampler`. Without them, prompts and replies are captured with no mask.

Earlier versions sent data to `https://ingest.telemetry.dev` by default. That hostname reaches the
same service and stays supported: if a firewall allows only it, set `TELEMETRY_DEV_BASE_URL` to it.

## Server traces

Add two files under `agent/instrumentation/`:

```ts
// agent/instrumentation/otel.ts
import { otel } from "eve/instrumentation/otel";

export default otel({
  tracePolicy: () => ({ emit: true, recordInputs: true, recordOutputs: true }),
});
```

```ts
// agent/instrumentation/telemetry-dev.ts
import { telemetryDevOtelIntegration } from "@telemetry-dev/eve";

export default telemetryDevOtelIntegration();
```

eve owns the OpenTelemetry tracer provider, so `telemetryDevOtelIntegration()` adds telemetry.dev as
one of its destinations, with a span processor. It accepts the span processor options of
`@telemetry-dev/sdk`, plus:

```ts
export default telemetryDevOtelIntegration({
  runtimeContext: (input) => ({ "channel.kind": input.channel.kind }),
  exportPolicy: { span: () => ({ redact: true, outputs: true }) },
});
```

The integration adds `user.id` to the runtime context of each model call when a person is behind
the session: the current caller if it is a user, else the user who started the session. Scheduled
runs, services, and anonymous callers get no `user.id`. Your `runtimeContext` values win on key
conflicts. Eve gives every destination the same runtime context, so other destinations in
`agent/instrumentation/` receive `user.id` too; remove it there with their `exportPolicy`. Eve records runtime
context on the step and model-call spans under the `ai.settings.context.` prefix. `exportPolicy` is
eve's destination filter: it can remove spans, attributes, or content, and replace attribute
values, but never add content.

### Content capture

`otel({ tracePolicy })` decides what content every eve destination can receive. Without an
`otel.ts` file, eve records prompts and replies only for public conversations, such as Slack public
channels, or in development. HTTP clients, web chat, schedules, and private conversations then
export metadata only in preview and production, and the `invoke_agent` span says so with
`agent.trace.content.input` and `agent.trace.content.output` set to `false`.

The policy above records content for every conversation, private ones included. Two effects to
weigh:

- The project's capture setting in telemetry.dev still applies: while it is off, the exporter leaves
  content out.
- The same decision sets eve's Workflow run-data retention. With both directions recorded, completed
  sessions keep the Workflow world's default retention instead of being deleted when the run ends.
  Set `experimental.workflow.retention` on the agent to choose retention separately.

To record content only where eve's defaults allow it, leave `otel.ts` out. To choose per audience,
return a decision from the policy's `audience` and `environment` inputs.

## Lifecycle logs

Create `agent/hooks/telemetry-dev.ts`:

```ts
import { telemetryDevHook } from "@telemetry-dev/eve";

export default telemetryDevHook();
```

The hook writes a log for each of these events. Logs carry no messages, tool inputs or outputs, or
replies; a failure's log does carry the error message that eve, the model provider, or the tool
reported.

- session start, completion, and failure;
- turn start, input waits, completion, cancellation, and failure;
- message receipt, and failed or refused messages;
- model call start, retries, completion, and failure;
- recorded token usage;
- tool and subagent calls that fail, are rejected, or are interrupted;
- input requests (approvals, questions, sign-ins) and their outcomes;
- subagent sessions;
- compactions and other context changes.

Every log includes `gen_ai.conversation.id`, `gen_ai.agent.name`, `eve.channel.kind`, the eve turn
and run ids when present, and `eventName` equal to the eve event type. Hook handlers are fail-open;
instrumentation errors are routed to `onError` and never thrown back into eve.

## Client wrapper

For apps that call an eve agent over HTTP:

```ts
import { wrapEveClient } from "@telemetry-dev/eve";
import { Client } from "eve/client";

const client = wrapEveClient(new Client({ baseUrl: "http://127.0.0.1:2000" }), {
  agentName: "support-agent",
});

const { delivery, session } = await client.sessions.create({
  message: "Summarize this incident.",
});
const result = await delivery.result();
const followUp = await session.send("What do we do next?");
```

`wrapEveClient()` makes one caller-side `invoke_agent` span for each message or answer:
`sessions.create()` with a message, `ClientSession.send()`, and `ClientSession.respond()`, also on
sessions from `sessions.attach()` and the turns eve's `SessionStore` sends. The wrapper reads each
turn's events itself, so the span ends when eve settles the delivery, whether or not your code reads
it. It reads through a session handle of its own, with the request's `headers`: your session's
`state` and its stream cursor do not move. While a turn runs, that read holds one extra stream
connection to the eve server. Without an API key, the wrapper reads nothing. Each span records:

- the message, or the answers for `respond()`, as input;
- the reply, as eve's `result()` reads it, or the structured result when the turn has an output
  schema, as output;
- time to the first streamed content, the model's finish reason, and the eve turn and delivery ids;
- failed and cancelled turns, failed sessions, and failed or refused deliveries, as errors, and a
  failed read of the turn's events as `stream_failed`, or `stream_incomplete` when the stream ends
  before eve settles the delivery;
- subagent sessions, input requests, and sign-in requests, as span events.

`gen_ai.conversation.id` is the eve session id, the same id eve puts on its server spans, so caller
and server spans of one session join on it. The wrapper records no token usage or cost: eve starts
each server turn as a new trace, so caller and server spans never share one, and the server spans
already count each model call.

## Trace shape

A server turn is one trace:

- `invoke_agent {agent}`, the turn, with the run's total usage and the channel, audience, and
  content decision.
- `agent.step` spans, one per model step, and under them `chat {model}` spans for the model calls
  and `execute_tool {tool}` spans for the tool calls.
- Model content on the `chat` spans as `gen_ai.input.messages` and `gen_ai.output.messages`, when
  the trace policy records it.

telemetry.dev counts each model call's usage once, on its `chat` span. Turns of one session share
`gen_ai.conversation.id`.

By default, only AI spans are exported: tracer scopes `eve`, `eve.agent`, `gen_ai`, and this SDK.
eve's `workflow` engine spans and other libraries' spans are dropped. Pass
`spanFilter: () => true` to export every span.

## Upgrading from eve 0.x

Version 0.3 supports eve 1.9 and later only; for eve 0.x, use `@telemetry-dev/eve` 0.2.

- Delete `agent/instrumentation.ts`: eve 1.x does not load it, and `telemetryDevInstrumentation()`
  is gone. Add the two files in [Server traces](#server-traces).
- `runtimeContext` and `stepStarted` become one `runtimeContext: (input) => ({ ... })` function.
  `functionId` is removed.
- Remove `experimental.instrumentationProviders` from the agent definition: eve 1.x always loads
  `agent/instrumentation/`, and its types reject the key. Keep `otel.ts` and `telemetry-dev.ts` if you have
  them.
- `recordInputs: false` and `recordOutputs: false`, or `captureInput: false` and
  `captureOutput: false`, still remove that content from what telemetry.dev receives, but they are
  deprecated. Use
  `exportPolicy: { span: () => ({ redact: true, inputs: true, outputs: true }) }` instead.
  Turning content on is now `otel({ tracePolicy })`'s job.
- On the client, `create()`, `send()`, and `respond()` return eve 1.x deliveries; the wrapper
  follows them.

## Limitations

- `ClientSession.stream()`, `Client.info()`, and `Client.health()` are not spanned.
- A wrapped turn whose process exits before eve settles the delivery is never exported. The
  wrapper's read keeps a Node.js process running until the turn settles.
- The hook names a failed tool or subagent from its `call.requested` event in the same process.
  After a restart between the two, the log has the call id without the name.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/packages/eve/LICENSE).
