# @telemetry-dev/claude-agent-sdk

Claude Agent SDK integration for [telemetry.dev](https://telemetry.dev). It sends each turn of an
agent to telemetry.dev: the user messages and the final answer, each model call with its tokens,
each tool call with its input and output, and each subagent.

## Install

```sh
npm install @telemetry-dev/claude-agent-sdk @anthropic-ai/claude-agent-sdk
```

Requires `@anthropic-ai/claude-agent-sdk >=0.3.346 <0.4`.

## Environment

| Variable                    | Required | Default                     | Notes                                                                                                                                           |
| --------------------------- | -------- | --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `TELEMETRY_DEV_API_KEY`     | yes      | —                           | Ingest key (`td_live_…`). No key ⇒ nothing is sent and the SDK warns once per process on stderr. Always removed from Claude Code's environment. |
| `TELEMETRY_DEV_BASE_URL`    | no       | `https://api.telemetry.dev` | Trailing slashes are stripped.                                                                                                                  |
| `TELEMETRY_DEV_ENVIRONMENT` | no       | `production`                | Environment label on every trace.                                                                                                               |
| `OTEL_SERVICE_NAME`         | no       | SDK default                 | Service name on every trace.                                                                                                                    |

All four are also settable through the options of `wrapClaudeAgentSDK`.

## Usage

Wrap the SDK module once and use its functions instead of the SDK's own:

```ts
import * as claudeAgentSDK from "@anthropic-ai/claude-agent-sdk";
import { wrapClaudeAgentSDK } from "@telemetry-dev/claude-agent-sdk";

const { query, tool, createSdkMcpServer } = wrapClaudeAgentSDK(claudeAgentSDK, {
  agentName: "support-agent",
});

for await (const message of query({ prompt: "Summarize the open tickets." })) {
  // The messages are the ones the SDK sends.
}
```

The wrapper takes the options of `init` from `@telemetry-dev/sdk`, such as `captureInput`,
`captureOutput`, and `mask`, and `agentName`, the name of each turn's agent span, which defaults
to the `agent` option of the query. Don't also call `init()` yourself: the first query initializes
the SDK, and the `init` options of later wrappers are ignored. Each wrapper keeps its own
`agentName`.

To record the user and metadata of a turn, call `query` inside `propagateAttributes` from
`@telemetry-dev/sdk`. The session is the Claude `session_id`, unless `propagateAttributes` gives
one.

```ts
import { propagateAttributes } from "@telemetry-dev/sdk";

await propagateAttributes({ userId: "user-42" }, async () => {
  for await (const message of query({ prompt })) handle(message);
});
```

## What a trace holds

The turns of a session share
[one trace per session](https://telemetry.dev/docs/sdk/typescript#one-trace-per-session), each
turn as a root span. A query that starts inside an active span, such as an HTTP request span,
joins that span's trace instead.

```text
invoke_agent support-agent              one turn: user messages, final answer, session
├── chat claude-sonnet-5-5              conversation so far, reply, tokens, stop reason
├── execute_tool Bash                   input, output, tool call ID, permission decision
├── execute_tool Agent
│   └── invoke_agent code-reviewer      type, ID, prompt, and system prompt of the subagent
│       ├── chat claude-haiku-5-5
│       └── execute_tool Read
└── chat claude-haiku-5-5               usage only: tokens of this model that no chat span has
```

- A query with a streamed prompt holds many turns, and each one ends at its `result` message.
  Messages sent close together that Claude Code answers in one turn are the input of one span. A
  turn that a background task started is marked with its origin and has no input.
- Model calls with stream events, which today are those of the main loop, carry their exact
  tokens. Subagent calls and the requests Claude Code makes for itself, such as the one that
  titles a session, have no tokens in the stream, so the tokens that no `chat` span recorded go
  on one usage span for each model, taken from the growth of `modelUsage` between two results.
  The first result of a resumed session and a crash with zero usage add none. `total_cost_usd` is
  not recorded: telemetry.dev prices each span from its model and tokens.
- A tool call that a rule, a hook, the permission mode, or `canUseTool` denied is not a failed
  call: its span gets `claude_agent_sdk.permission.decision` and
  `claude_agent_sdk.permission.source`, which is the classification `canUseTool` returned,
  `can_use_tool` without one, or the part of Claude Code that denied it, such as `rule`. A turn
  whose result is an error only because a call needed approval that nobody could give keeps its
  reply as output.
- A turn stopped by `interrupt()`, `close()`, the query's `abortController`, or a loop that stops
  reading (`break`) is marked cancelled, not failed.
- Spans made in the handler of a `tool()` of a server from `createSdkMcpServer` are children of
  the span of its tool call. Claude Code can call a handler before the application has read the
  message that asks for the tool; the handler then waits up to 250 ms for it, and past that runs
  outside the tool's span.

Only `query()` is traced. `startup()` and `prewarm()` start Claude Code without
`TELEMETRY_DEV_API_KEY` in its environment, and their runs are not traced.

The wrapper asks Claude Code for partial messages and for the text of subagents, and removes them
from the stream unless the query asked for them. It removes `TELEMETRY_DEV_API_KEY` from the
environment of Claude Code, so that a command of the agent cannot read it; a key that another
variable holds, such as `OTEL_EXPORTER_OTLP_HEADERS`, stays. When Claude Code's OTLP traces
endpoint is telemetry.dev, the wrapper removes `otlp` from Claude Code's `OTEL_TRACES_EXPORTER` for
its queries and warns once, since each model call would count twice. Claude Code's metrics and log
events still export. A trace export that Claude Code's settings files configure is not detected.

## Limits

- The wrapper reads the stream as the application reads it, so time comes from the arrival of the
  messages. A loop that does slow work between messages delays the end of model and tool calls.
- The wrapper does not see the request that Claude Code sends to the model. For the preset system
  prompt it records the preset name and the `append` text only, and for built-in and MCP tools
  only their names. Tools of `createSdkMcpServer` also get their description and annotations.
- A subagent's tool call that a hook or a path rule denied shows as a failed call.
- A WebFetch or WebSearch call that steps aside for a new user message ends with
  `claude_agent_sdk.tool.detached` and the placeholder as its output; its later result is not
  recorded.
- After a compaction or a conversation reset, the input of a `chat` span holds only the messages
  the stream sent since. After a refusal fallback, it still holds the refused reply.
- A usage span holds the tokens of every subagent and every request of Claude Code itself that
  used that model in the turn.
