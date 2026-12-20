# telemetry-dev-claude-agent-sdk

Claude Agent SDK integration for [telemetry.dev](https://telemetry.dev). It sends each turn of an
agent to telemetry.dev: the user messages and the final answer, each model call with its tokens,
each tool call with its input and output, and each subagent.

## Install

```sh
pip install telemetry-dev-claude-agent-sdk
```

Requires Python 3.10 or later and `claude-agent-sdk` 0.2.183 or later, below 0.3.

## Usage

Initialize the core SDK first. `init()` reads your project API key from the
`TELEMETRY_DEV_API_KEY` environment variable, so set it before you start the app. Then instrument
the Claude Agent SDK once, before the first query:

```py
import telemetry_dev
from claude_agent_sdk import query
from telemetry_dev_claude_agent_sdk import instrument_claude_agent_sdk

telemetry_dev.init(service_name="support-agent")
instrument_claude_agent_sdk(agent_name="support-agent")

async for message in query(prompt="Summarize the open tickets."):
    ...  # The messages are the ones the SDK sends.
```

`instrument_claude_agent_sdk()` traces every `query()` of the process and every `ClaudeSDKClient`
that connects after the call, including clients your code built before it. `agent_name` is the
name of each turn's agent span. `uninstrument_claude_agent_sdk()` restores the SDK: a `query()`
already running stays traced until it ends, and the open turn of a connected client ends,
cancelled. That client then receives partial messages and subagent text, which the integration
asked Claude Code for, until it reconnects.

To record the user and metadata of a turn, send its prompt inside `propagate_attributes`. The
session is the Claude `session_id`, unless `propagate_attributes` gives one.

```py
with telemetry_dev.propagate_attributes(user_id="user-42"):
    async for message in query(prompt=prompt):
        handle(message)
```

With `ClaudeSDKClient`, each turn takes its span context from the `client.query()` call that sent
its prompt, so a turn nests under the request that asked for it:

```py
async with ClaudeSDKClient(options) as client:
    with telemetry_dev.propagate_attributes(user_id="user-42"):
        await client.query("What changed today?")
    async for message in client.receive_response():
        handle(message)
```

## What a trace holds

The root spans of a session join one trace. A query that starts inside an active span, such as an
HTTP request span, joins that span's trace instead.

```text
invoke_agent support-agent              one turn: user messages, final answer, session
├── chat claude-sonnet-5-5              conversation so far, reply, tokens, stop reason
├── execute_tool Bash                   input, output, tool call ID, permission decision
├── execute_tool Agent
│   └── invoke_agent code-reviewer      type, prompt, and system prompt of the subagent
│       ├── chat claude-haiku-5-5
│       └── execute_tool Read
└── chat claude-haiku-5-5               usage only: tokens of this model that no chat span has
```

- A query with a streamed prompt, and a `ClaudeSDKClient`, hold many turns, and each one ends at
  its `ResultMessage`. Messages sent close together that Claude Code answers in one turn are the
  input of one span. A turn that a background task starts keeps its origin even if Claude Code
  takes in a user prompt while it runs.
- Model calls with stream events, which today are those of the main loop, carry their exact
  tokens. Subagent calls and the requests Claude Code makes for itself, such as the one that
  titles a session, have no tokens in the stream, so the tokens that no `chat` span recorded go
  on one usage span for each model, taken from the growth of `model_usage` between two results.
  The first result of a resumed session and a crash with zero usage add none. `total_cost_usd` is
  not recorded: telemetry.dev prices each span from its model and tokens.
- A tool call that a rule, a hook, the permission mode, or `can_use_tool` denied is not a failed
  call. Its span records `claude_agent_sdk.permission.decision`. When the SDK reports who
  denied it, `claude_agent_sdk.permission.source` identifies `can_use_tool` or the part of
  Claude Code that denied it, such as `rule`.
- A turn stopped by `interrupt()` or `disconnect()`, or a `query()` that the application stops
  reading (`break`) or whose task is cancelled, is marked cancelled, not failed. Stopping a loop
  over `receive_response()` ends nothing: the next read goes on with the same turn.
- Spans made in the handler of a `tool()` of a server from `create_sdk_mcp_server` are children of
  the tool call if the application has already read the tool request. Otherwise the handler
  runs immediately, outside the tool span.

The integration asks Claude Code for partial messages and for the text of subagents, and removes
them from the stream unless the options asked for them. It gives each prompt sent to
`ClaudeSDKClient.query()`, and each message of a streamed prompt, a `uuid` unless it has one, so
that each turn finds the prompts it answers; Claude Code keeps it as the message's ID. It sets `TELEMETRY_DEV_API_KEY` to an
empty value in the environment of Claude Code, so that a command of the agent cannot read it; a
key that another variable holds, such as `OTEL_EXPORTER_OTLP_HEADERS`, stays. When Claude Code's
OTLP traces endpoint is telemetry.dev, the integration removes `otlp` from Claude Code's
`OTEL_TRACES_EXPORTER` and warns once, since each model call would count twice. Claude Code's
metrics and log events still export. A trace export that Claude Code's settings files configure is
not detected. These environment changes apply to the SDK's subprocess transport. If you launch
Claude Code with your own transport, clear the key and configure trace exporters yourself.

## Limits

- After `/clear`, the next result supplies the new session ID. The integration buffers up to
  4,096 messages for that turn. If it reaches the limit or stops before the result, the turn
  may lack a session ID. MCP handlers run outside tool spans while messages are buffered.
- The integration reads the stream as the application reads it, so time comes from the arrival of
  the messages. A loop that does slow work between messages delays the end of model and tool
  calls.
- The integration does not see the request that Claude Code sends to the model. For the preset
  system prompt it records the preset name and the `append` text only, and for built-in and MCP
  tools only their names. Tools of `create_sdk_mcp_server` also get their description and
  annotations.
- The Python SDK drops the request ID of each model call and the ID of each subagent, so `chat`
  spans have no `anthropic.request.id` and subagent spans no `gen_ai.agent.id`.
- Within one query and MCP server, a `tool()` handler matches calls by name and arguments.
  If two identical calls run concurrently, their child spans can trade parents.
- The Python SDK drops the `isReplay` flag, so with `extra_args={"replay-user-messages": None}` a
  replayed prompt shows twice in the input of the next `chat` span.
- A subagent's tool call that a hook or a path rule denied shows as a failed call.
- A WebFetch or WebSearch call that steps aside for a new user message ends with
  `claude_agent_sdk.tool.detached` and the placeholder as its output; its later result is not
  recorded.
- After a compaction or a conversation reset, the input of a `chat` span holds only the messages
  the stream sent since.
- A usage span holds the tokens of every subagent and every request of Claude Code itself that
  used that model in the turn.
