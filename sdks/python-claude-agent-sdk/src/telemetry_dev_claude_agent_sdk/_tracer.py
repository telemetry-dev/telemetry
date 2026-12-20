"""Turns the messages of one query, or one ``ClaudeSDKClient`` connection, into spans.

One ``invoke_agent`` span per turn, which ends at the turn's ``ResultMessage``; a ``chat`` span
per assistant message ID; an ``execute_tool`` span per tool call; an ``invoke_agent`` span per
subagent, under the span of its Agent tool call; and usage-only ``chat`` spans for the tokens no
other span has. It follows the Claude Agent SDK section of the SDK conformance doc, which the
TypeScript package ``@telemetry-dev/claude-agent-sdk`` follows too.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import telemetry_dev
from anyio.lowlevel import current_token
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ConversationResetMessage,
    ResultMessage,
    ServerToolUseBlock,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from opentelemetry import trace
from opentelemetry.context import Context
from telemetry_dev._context import propagated_attributes

from ._usage import NO_TOKENS, Tokens, UsageLedger, message_tokens, model_key

_SESSION_ATTR = "gen_ai.conversation.id"

# The model name of the assistant messages that Claude Code writes itself, such as an API error or
# "Not logged in"; they are not model calls.
_SYNTHETIC_MODEL = "<synthetic>"

# MCP servers in these states never gave the agent their tools.
_FAILED_MCP_STATUSES = frozenset({"failed", "needs-auth"})


_EPOCH = time.time_ns() - time.monotonic_ns()
# Keep a window for late acknowledgements without retaining every failed write until disconnect.
_MAX_UNCERTAIN_WRITES = 64


def _now() -> int:
    return _EPOCH + time.monotonic_ns()


def _typed_error(error_type: str, message: str) -> Exception:
    """An error that telemetry.dev records with ``error.type``: the core records the class name."""
    return type(error_type, (Exception,), {})(message)


def child_context(handle: telemetry_dev.SpanHandle) -> Context:
    """The context of a span's children. The handle's context holds the propagated attributes,
    such as the session ID, which a child started from the span alone would lose."""
    return trace.set_span_in_context(handle.span, handle._context)  # pyright: ignore[reportPrivateUsage]


def _defined(attrs: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in attrs.items() if value is not None}


def _uuids(message: AssistantMessage | StreamEvent | ResultMessage) -> list[str] | None:
    """The user messages a message answers. Older CLIs send only ``user_message_uuid``."""
    if message.user_message_uuids is not None:
        return message.user_message_uuids
    return [message.user_message_uuid] if message.user_message_uuid else None


def _block(block: object) -> dict[str, Any]:
    """A content block of the SDK as the Messages API block it was parsed from."""
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ThinkingBlock):
        return {"type": "thinking", "thinking": block.thinking}
    if isinstance(block, ServerToolUseBlock):
        return {"type": "server_tool_use", "id": block.id, "name": block.name, "input": block.input}
    if isinstance(block, ToolUseBlock):
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    if isinstance(block, ToolResultBlock):
        return _defined(
            {
                "type": "tool_result",
                "tool_use_id": block.tool_use_id,
                "content": block.content,
                "is_error": block.is_error,
            }
        )
    out = {"type": type(block).__name__}
    out.update(getattr(block, "__dict__", {}))
    return out


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for item in cast(list[object], content):
        if isinstance(item, TextBlock):
            texts.append(item.text)
        elif isinstance(item, Mapping):
            record = cast(Mapping[str, Any], item)
            if record.get("type") == "text" and isinstance(record.get("text"), str):
                texts.append(record["text"])
    return "\n".join(texts)


def _system_prompt(options: ClaudeAgentOptions | None) -> tuple[object, str | None]:
    """The custom system prompt, or the ``append`` text of a preset, and the preset's name."""
    prompt = options.system_prompt if options is not None else None
    if prompt is None or isinstance(prompt, str):
        return prompt, None
    record = cast(Mapping[str, Any], prompt)
    if record.get("type") == "preset":
        return record.get("append"), record.get("preset")
    return record.get("prompt"), None


@dataclass
class PendingInput:
    """A user message that the application sent, with the time and context it sent it in."""

    message: dict[str, Any]
    at: int
    context: Context
    uuid: str | None = None
    # Only prompts without a caller UUID or a write failure qualify for fallback matching.
    unnamed: bool = True
    origin: str | None = None
    written: bool = False


@dataclass
class _Retry:
    at: int
    attrs: dict[str, Any]


@dataclass
class _Chat:
    id: str
    span: telemetry_dev.SpanHandle
    model: str
    last_at: int
    content: list[dict[str, Any]] = field(default_factory=lambda: [])
    partial: dict[int, dict[str, Any]] = field(default_factory=lambda: {})
    partial_size: int = 0
    # The call has stream events, so it ends at message_stop and not at the next user message.
    streamed: bool = False
    in_history: bool = False
    # Exact tokens from the stream events of the call; None without stream events.
    tokens: Tokens | None = None
    stop_reason: str | None = None
    error: str | None = None


@dataclass
class _Thread:
    """The main loop or one subagent: the messages its model calls see, and its open model
    call."""

    history: list[Any] = field(default_factory=lambda: [])
    system: object = None
    chat: _Chat | None = None
    retries: list[_Retry] = field(default_factory=lambda: [])
    # The span of a subagent; the main loop uses the span of the current turn.
    span: telemetry_dev.SpanHandle | None = None
    ended: bool = False
    background: bool = False


@dataclass
class _Failed:
    output: object
    at: int


@dataclass
class _Tool:
    span: telemetry_dev.SpanHandle
    thread: _Thread
    # An error result with no decision yet, kept until the turn's result tells if it was denied.
    failed: _Failed | None = None


@dataclass
class _Turn:
    span: telemetry_dev.SpanHandle
    # The turn answers a message of the application, not a task notification.
    from_user: bool
    inputs: list[PendingInput]
    # The inputs are messages sent without a UUID, which no message of Claude Code named.
    guessed: bool
    error: Exception | None = None


@dataclass
class Decision:
    decision: str
    source: str | None = None
    reason: str | None = None


@dataclass
class _Task:
    subagent_type: str | None
    prompt: str | None
    background: bool


class QueryTracer:
    def __init__(
        self,
        options: ClaudeAgentOptions | None,
        parent: Context,
        agent_name: str | None,
    ) -> None:
        self.sdk_tool_definitions: dict[str, dict[str, Any]] = {}
        # Each server's handler claims the first matching request before that request returns.
        self.tool_calls: dict[str, list[tuple[str, object, str]]] = {}
        # Only UUIDs added for tracing are hidden from callers, through the matching result.
        self.generated_ids: set[str] = set()
        token = current_token()
        self.owner: Any = getattr(token, "native_token", token)
        self.owner_thread = threading.get_ident()
        self.sdk_stamps_prompts = False
        self.finished = False
        self._observing = False
        self._cancel_after_observe = False
        self._after_reset: list[tuple[int, object]] | None = None
        self._observed_at: int | None = None
        self._options = options
        self._parent = parent
        self._agent_name = agent_name
        text, self._preset = _system_prompt(options)
        self._main = _Thread(system=text)
        self._pending: list[PendingInput] = []
        self._pending_ids: Counter[str | None] = Counter()
        self._uncertain: dict[str, PendingInput] = {}
        # Claude Code names the prompts that each turn answers, as CLIs since 0.2.183 do.
        self._names_prompts = False
        self._subagents: dict[str, _Thread] = {}
        self._active: dict[str, _Thread] = {}
        self._tasks: dict[str, _Task] = {}
        # The Agent tool call of each task, by task ID.
        self._task_tools: dict[str, str] = {}
        self._tools: dict[str, _Tool] = {}
        self._decisions: dict[str, Decision] = {}
        flags: set[str] = (
            {key.partition("=")[0] for key in options.extra_args} if options else set()
        )
        self._ledger = UsageLedger(
            bool(
                options
                and (
                    options.resume
                    or options.continue_conversation
                    or flags & {"resume", "continue", "from-pr"}
                )
            )
        )
        self._terminal: dict[str, int] = {}
        self._turn: _Turn | None = None
        self._last_turn_end: int | None = None
        # Tokens that the chat spans of the current turn recorded, by model.
        self._recorded: dict[str, Tokens] = {}
        # Tool calls whose span ended in the current turn.
        self._ended: set[str] = set()
        self._session_id: str | None = None
        self._failed_mcp_servers: list[str] = []
        self._tool_definitions: str | None = None
        # Set by ClaudeSDKClient.interrupt() until the next turn opens: spans that finish() ends,
        # with no result, are cancelled, not failed. A result tells for itself whether its turn
        # was aborted.
        self.interrupted = False

    def launching(self, command: list[str]) -> None:
        # Only the final command knows whether a store continuation found a session.
        self._ledger = UsageLedger(
            any(arg.partition("=")[0] in {"--resume", "--continue", "--from-pr"} for arg in command)
        )

    def fresh_session(self) -> None:
        self._ledger = UsageLedger(resumed=False)
        self._recorded.clear()
        self._session_id = None

    def tool_span(self, tool_use_id: str) -> telemetry_dev.SpanHandle | None:
        tool = self._tools.get(tool_use_id)
        return tool.span if tool else None

    def sent(
        self, message: Mapping[str, Any], context: Context, *, unnamed: bool
    ) -> PendingInput | None:
        """A user message that the application sent, as the dict the SDK writes to Claude Code."""
        param = message.get("message")
        if self.finished or not isinstance(param, Mapping):
            return None
        origin = message.get("origin")
        uid = message.get("uuid")
        if isinstance(uid, str):
            # A retry supersedes the failed attempt, including its parent context.
            self._uncertain.pop(uid, None)
        self._pending.append(
            PendingInput(
                message=dict(cast(Mapping[str, Any], param)),
                at=_now(),
                context=context,
                uuid=uid if isinstance(uid, str) else None,
                unnamed=unnamed,
                origin=cast(Mapping[str, Any], origin).get("kind")
                if isinstance(origin, Mapping)
                else None,
            )
        )

        self._pending_ids[self._pending[-1].uuid] += 1
        return self._pending[-1]

    def uncertain_write(self, attempt: PendingInput) -> None:
        uid = attempt.uuid
        if uid is None:
            return
        for index in range(len(self._pending) - 1, -1, -1):
            if self._pending[index] is attempt:
                self._pending.pop(index)
                self._pending_ids[uid] -= 1
                if self._pending_ids[uid]:
                    return
                # Cancellation may race delivery. Accept an explicit acknowledgement but
                # never guess that the next reply belongs to a failed write.
                self._uncertain[uid] = attempt
                del self._pending_ids[uid]
                if len(self._uncertain) > _MAX_UNCERTAIN_WRITES:
                    oldest = next(iter(self._uncertain))
                    del self._uncertain[oldest]
                    self.generated_ids.discard(oldest)
                break

    def observe(self, message: object) -> None:
        if self.finished:
            return
        self._observing = True
        try:
            # Only the result knows the new session ID. Bound the backlog for a long or
            # unfinished turn, even if that means starting a trace without its session ID.
            if self._after_reset is not None:
                if isinstance(message, ResultMessage):
                    self._session_id = message.session_id
                elif (
                    not isinstance(message, ConversationResetMessage)
                    and len(self._after_reset) < 4096
                ):
                    self._after_reset.append((_now(), message))
                    return
                self._flush_reset()
            self._observe(message)
        finally:
            self._observing = False
            if self._cancel_after_observe:
                self.finish(cancelled=True)

    def _flush_reset(self) -> None:
        backlog, self._after_reset = self._after_reset, None
        try:
            for self._observed_at, message in backlog or []:
                self._observe(message)
        finally:
            self._observed_at = None

    def flush_tasks(self) -> None:
        for task_id in list(self._terminal):
            self._complete_task(task_id, "completed")

    def _observe(self, message: object) -> None:
        # A notification immediately after a terminal patch supplies the task summary. Some
        # tasks (notably TaskStop) emit only the patch, so don't wait beyond the next message.
        if self._terminal:
            notification = (
                message.data.get("task_id")
                if isinstance(message, SystemMessage) and message.subtype == "task_notification"
                else None
            )
            for task_id in list(self._terminal):
                if task_id != notification:
                    self._complete_task(task_id, "completed")
        if isinstance(message, (StreamEvent, AssistantMessage, UserMessage)):
            parent = message.parent_tool_use_id
            if parent and parent in self._subagents and self._subagents[parent].ended:
                return
        if isinstance(message, ConversationResetMessage):
            self.fresh_session()
            self._main.history = []
            self._after_reset = []
        elif isinstance(message, StreamEvent):
            self._stream_event(message)
        elif isinstance(message, AssistantMessage):
            self._assistant(message)
        elif isinstance(message, UserMessage):
            self._user(message)
        elif isinstance(message, ResultMessage):
            self._result(message)
        elif isinstance(message, SystemMessage):
            self._system(message)

    def finish(self, error: Exception | None = None, *, cancelled: bool = False) -> None:
        """Ends every open span: the stream ended, the application stopped reading it, or it
        raised. A stop or a cancellation marks the turn cancelled, not failed."""
        if self.finished:
            return
        if self._observing:
            self._cancel_after_observe = True
            return
        self.finished = True
        try:
            self._flush_reset()
            self.flush_tasks()
            self._end_all(error, cancelled or self.interrupted)
        except Exception as exc:
            client = telemetry_dev.get_client()
            if client is not None:
                client.report("claude-agent-sdk: could not end the spans of a query", exc)

    def _end_all(self, error: Exception | None, cancelled: bool) -> None:
        failure = None if cancelled or error is None else error
        for thread in list(self._active.values()):
            self._end_thread(thread, error=failure)
        self._end_chat(self._main)
        for tool_use_id, tool in list(self._tools.items()):
            self._end_tool(tool_use_id, tool, error=failure)
        if self._turn is not None:
            turn, self._turn = self._turn, None
            turn.span.end(
                end_time=self._observed_at or _now(),
                input=[i.message for i in turn.inputs] if turn.inputs else telemetry_dev.NOT_GIVEN,
                error=failure if failure is not None else turn.error,
                attributes={"claude_agent_sdk.turn.cancelled": True} if cancelled else None,
            )

    def _system(self, message: SystemMessage) -> None:
        data = message.data
        subtype = message.subtype
        if subtype == "init":
            if self._observed_at is None:
                self._session_id = data.get("session_id")
            # The SDK passes through the CLI's init arrays: server status objects and tool names.
            servers = cast(list[Mapping[str, Any]], data.get("mcp_servers") or [])
            self._failed_mcp_servers = [
                str(server.get("name"))
                for server in servers
                if server.get("status") in _FAILED_MCP_STATUSES
            ]
            tools = cast(list[str], data.get("tools") or [])
            self._tool_definitions = json.dumps(
                [
                    self.sdk_tool_definitions.get(name, {"type": "function", "name": name})
                    for name in tools
                ]
            )
        elif subtype == "compact_boundary":
            # Model calls after a compaction no longer see the messages before it.
            self._main.history = []
        elif subtype == "api_retry":
            # The message names no turn or subagent: the retries go on the next main-loop call.
            self._main.retries.append(
                _Retry(
                    self._observed_at or _now(),
                    _defined(
                        {
                            "claude_agent_sdk.retry.attempt": data.get("attempt"),
                            "claude_agent_sdk.retry.max_retries": data.get("max_retries"),
                            "claude_agent_sdk.retry.delay_ms": data.get("retry_delay_ms"),
                            "error.type": data.get("error"),
                            "http.response.status_code": data.get("error_status"),
                        }
                    ),
                )
            )
        elif subtype == "permission_denied":
            tool_use_id = data.get("tool_use_id")
            # A denial of can_use_tool keeps the source that it returned.
            existing = self._decisions.get(tool_use_id) if isinstance(tool_use_id, str) else None
            if isinstance(tool_use_id, str) and (existing is None or existing.decision != "deny"):
                self.decided(
                    tool_use_id,
                    Decision(
                        "deny",
                        data.get("decision_reason_type"),
                        data.get("decision_reason") or data.get("message"),
                    ),
                )
        elif subtype == "task_started":
            tool_use_id = data.get("tool_use_id")
            if isinstance(tool_use_id, str):
                self._task_tools[str(data.get("task_id"))] = tool_use_id
                self._tasks[tool_use_id] = _Task(
                    data.get("subagent_type"),
                    data.get("prompt"),
                    data.get("is_backgrounded") is True,
                )
                # A subagent starts here, under its Agent tool call, which ends right away when
                # the subagent runs in the background.
                if data.get("subagent_type") and tool_use_id in self._tools:
                    self._thread_for(tool_use_id)
        elif subtype == "task_updated":
            tool_use_id = self._task_tools.get(str(data.get("task_id")))
            patch = data.get("patch")
            if tool_use_id is None or not isinstance(patch, Mapping):
                return
            update = cast(Mapping[str, Any], patch)
            if update.get("is_backgrounded"):
                task = self._tasks.get(tool_use_id)
                if task is not None:
                    task.background = True
                thread = self._subagents.get(tool_use_id)
                if thread is not None:
                    thread.background = True
            status = update.get("status")
            if status in ("killed", "failed", "completed"):
                task_id = str(data.get("task_id"))
                if status == "completed":
                    self._terminal[task_id] = self._observed_at or _now()
                else:
                    self._complete_task(task_id, status)
        elif subtype == "task_notification":
            self._complete_task(
                str(data.get("task_id")),
                str(data.get("status")),
                data.get("tool_use_id"),
                data.get("summary"),
            )

    def _complete_task(
        self, task_id: str, status: str, tool_id: str | None = None, summary: str | None = None
    ) -> None:
        end_time = self._terminal.pop(task_id, None)
        mapped = self._task_tools.pop(task_id, None)
        tool_id = tool_id or mapped
        if tool_id is None:
            return
        self._tasks.pop(tool_id, None)
        thread = self._subagents.get(tool_id)
        if thread is not None and thread.background:
            self._end_thread(
                thread,
                output=summary or telemetry_dev.NOT_GIVEN,
                end_time=end_time,
                error=_typed_error("task_failed", summary or status)
                if status == "failed"
                else None,
            )

    def _stream_event(self, message: StreamEvent) -> None:
        if message.event.get("type") == "ping":
            return
        self._touch_turn(message.parent_tool_use_id, _uuids(message))
        thread = self._thread_for(message.parent_tool_use_id)
        event = message.event
        at = self._observed_at or _now()
        kind = event.get("type")
        if kind == "message_start":
            # StreamEvent carries the raw Messages API event, discriminated by type.
            started = cast(Mapping[str, Any], event.get("message") or {})
            chat = self._start_chat(thread, str(started.get("id")), str(started.get("model")), at)
            chat.tokens = message_tokens(started.get("usage"))
            chat.streamed = True
            return
        chat = thread.chat
        if chat is None:
            return
        chat.last_at = at
        if kind == "message_stop":
            self._end_chat(thread)
        elif kind == "message_delta":
            delta = cast(Mapping[str, Any], event.get("delta") or {})
            chat.stop_reason = delta.get("stop_reason") or chat.stop_reason
            chat.tokens = message_tokens(event.get("usage"), chat.tokens or NO_TOKENS)
        elif kind == "content_block_start":
            started = cast(Mapping[str, Any], event.get("content_block") or {})
            if started.get("type") in ("tool_use", "server_tool_use") and len(chat.partial) < 1024:
                chat.partial[int(event.get("index", 0))] = {
                    "type": started.get("type"),
                    "id": started.get("id"),
                    "name": started.get("name"),
                    "partial_json": "",
                }
        elif kind == "content_block_delta":
            # No time to first chunk: the stream does not show when the request was sent.
            chat.span.record_output_chunk(timestamp_ms=at / 1_000_000)
            # Keep a bounded fallback for cancellation before the assembled block arrives.
            delta = cast(Mapping[str, Any], event.get("delta") or {})
            index = int(event.get("index", 0))
            key = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "input_json_delta": "partial_json",
            }.get(str(delta.get("type")))
            if key and index >= len(chat.content) and chat.partial_size < 65536:
                fragment = str(delta.get(key) or "")[: 65536 - chat.partial_size]
                if fragment:
                    block = chat.partial.setdefault(index, {"type": key, key: ""})
                    block[key] += fragment
                    chat.partial_size += len(fragment)

    def _assistant(self, message: AssistantMessage) -> None:
        turn = self._touch_turn(message.parent_tool_use_id, _uuids(message))
        if message.model == _SYNTHETIC_MODEL:
            if turn is not None and turn.error is None:
                turn.error = _typed_error(message.error or "error", _text_of(message.content))
            return
        thread = self._thread_for(message.parent_tool_use_id)
        at = self._observed_at or _now()
        message_id = message.message_id or ""
        chat = thread.chat
        if chat is None or chat.id != message_id:
            chat = self._start_chat(thread, message_id, message.model, at)
        chat.content.extend(_block(block) for block in message.content)
        # The SDK may skip raw blocks. Match assembled content rather than assuming the
        # parsed list and the stream still have the same indexes.
        for block in message.content:
            for index, partial in chat.partial.items():
                if (
                    (isinstance(block, TextBlock) and partial["type"] == "text")
                    or (isinstance(block, ThinkingBlock) and partial["type"] == "thinking")
                    or (
                        isinstance(block, (ToolUseBlock, ServerToolUseBlock))
                        and partial.get("id") == block.id
                    )
                ):
                    del chat.partial[index]
                    break
        chat.last_at = at
        chat.stop_reason = chat.stop_reason or message.stop_reason
        if message.error:
            chat.error = message.error
        for block in message.content:
            if isinstance(block, ToolUseBlock):
                self._start_tool(thread, block.id, block.name, block.input)

    def _user(self, message: UserMessage) -> None:
        self._touch_turn(message.parent_tool_use_id, None)
        thread = self._thread_for(message.parent_tool_use_id)
        # A tool result can arrive before the last stream events of the call that asked for the
        # tool, such as for a denied call: that call keeps its span until message_stop.
        if thread.chat is not None and thread.chat.streamed:
            self._add_to_history(thread, thread.chat)
        else:
            self._end_chat(thread)
        content = message.content
        # A WebFetch or WebSearch call that stepped aside for a new user message: its real result
        # reaches the model in a later turn, which the tracer does not follow.
        result = message.tool_use_result
        detached = (
            isinstance(result, Mapping)
            and cast(Mapping[str, Any], result).get("detachedToolCall") is True
        )
        if isinstance(content, list):
            for block in content:
                if isinstance(block, ToolResultBlock):
                    tool = self._tools.get(block.tool_use_id)
                    if tool is not None:
                        self._tool_result(block.tool_use_id, tool, block, detached)
        thread.history.append(
            {
                "role": "user",
                "content": content
                if isinstance(content, str)
                else [_block(block) for block in content],
            }
        )

    def _result(self, message: ResultMessage) -> None:
        self._session_id = message.session_id
        turn = self._ensure_turn(_uuids(message))
        self._end_chat(self._main)
        for thread in list(self._active.values()):
            if not thread.background:
                self._end_thread(thread)
        # ResultMessage leaves the CLI's denial objects and per-model usage map untyped.
        denials = cast(list[Mapping[str, Any]], message.permission_denials or [])
        for denial in denials:
            tool_use_id = str(denial.get("tool_use_id"))
            if tool_use_id in self._ended:
                # Its span recorded the denial already; a decision kept now would never be read.
                continue
            existing = self._decisions.get(tool_use_id)
            if existing is None or existing.decision != "deny":
                self.decided(tool_use_id, Decision("deny"))
            if tool_use_id not in self._tools:
                self._start_tool(
                    self._main, tool_use_id, str(denial.get("tool_name")), denial.get("tool_input")
                )
        for tool_use_id, tool in list(self._tools.items()):
            if tool.thread is self._main:
                self._end_tool(tool_use_id, tool)
        for model, tokens in self._ledger.unrecorded(
            cast(Mapping[str, object], message.model_usage or {}), self._recorded
        ).items():
            telemetry_dev.start_span(
                f"chat {model}",
                type="generation",
                provider="anthropic",
                model=model,
                parent=child_context(turn.span),
                attributes={"claude_agent_sdk.usage_only": True},
            ).end(usage=tokens.span_usage())
        self._add_retries(turn.span, self._main)

        terminal_reason = message.terminal_reason or ""
        cancelled = terminal_reason.startswith("aborted")
        origin_value = message.origin
        origin = (
            cast(Mapping[str, Any], origin_value).get("kind")
            if isinstance(origin_value, Mapping)
            else None
        )
        # Claude Code started the turn itself, such as for a task notification or a channel,
        # unless a message it took has the turn's origin: messages without a UUID that it took
        # belong to the next turn.
        self_started = (
            origin is not None
            and origin != "human"
            and not any(item.origin == origin for item in turn.inputs)
        )
        answered_uuids = set(_uuids(message) or [])
        handed_back = [i for i in turn.inputs if i.uuid is None or i.uuid not in answered_uuids]
        if self_started and turn.guessed and handed_back:
            self._pending[:0] = handed_back
            self._pending_ids.update(i.uuid for i in handed_back)
            # The last copy only: an application can send one message in many turns.
            for item in handed_back:
                for index in range(len(self._main.history) - 1, -1, -1):
                    if self._main.history[index] is item.message:
                        del self._main.history[index]
                        break
            turn.inputs = [i for i in turn.inputs if i not in handed_back]
            turn.from_user = bool(turn.inputs)
        # With an unchecked denial a success result is the final reply, not an error.
        answered = message.subtype == "success" and (
            not message.is_error or any(d.get("auto_mode_unchecked") for d in denials)
        )
        error: Exception | None = None
        if message.is_error and not cancelled and not answered:
            error = turn.error or _typed_error(
                message.subtype,
                "; ".join(message.errors or []) or message.result or message.subtype,
            )
        self._last_turn_end = self._observed_at or _now()
        turn.span.end(
            end_time=self._last_turn_end,
            input=[i.message for i in turn.inputs] if turn.inputs else telemetry_dev.NOT_GIVEN,
            output=[{"role": "assistant", "content": message.result}]
            if answered
            else telemetry_dev.NOT_GIVEN,
            finish_reason=message.stop_reason,
            error=error,
            attributes=_defined(
                {
                    "claude_agent_sdk.result.subtype": message.subtype,
                    "claude_agent_sdk.terminal_reason": message.terminal_reason,
                    "claude_agent_sdk.num_turns": message.num_turns,
                    "claude_agent_sdk.turn.origin": origin
                    if origin is not None and origin != "human"
                    else ("user" if turn.from_user else (origin or "other")),
                    "claude_agent_sdk.turn.cancelled": True if cancelled else None,
                    "claude_agent_sdk.permission_denials": len(denials) or None,
                    "claude_agent_sdk.mcp_servers.failed": self._failed_mcp_servers or None,
                    "claude_agent_sdk.system_prompt.preset": self._preset,
                }
            ),
        )
        self._turn = None
        self._recorded = {}
        self._ended = set()

    def _touch_turn(self, parent_tool_use_id: str | None, uuids: list[str] | None) -> _Turn | None:
        """The current turn, or none for a message of a subagent already running: a background
        subagent keeps sending messages after the result of the turn that started it."""
        if parent_tool_use_id is not None and parent_tool_use_id in self._subagents:
            return self._turn
        return self._ensure_turn(uuids)

    def _ensure_turn(self, uuids: list[str] | None) -> _Turn:
        """The span of the current turn, started at the first message of the turn. Its input is
        the user messages that the message names in ``user_message_uuids``, or, when it names none
        that the application sent, the messages sent without a UUID. Messages that Claude Code
        takes in while the turn runs join its input when a later message names them."""
        ids: set[str | None] = set(uuids or [])
        if uuids is not None:
            self._names_prompts = True
            for uid in uuids:
                if (late := self._uncertain.pop(uid, None)) is not None:
                    self._pending.append(late)
                    self._pending_ids[uid] += 1
        if self._turn is not None and not any(uid in self._pending_ids for uid in ids):
            return self._turn
        # A string passed to connect() has no ID until Claude Code assigns it one.
        if self._turn is None and ids - self._pending_ids.keys() and None in self._pending_ids:
            ids.add(None)
        named = [i for i in self._pending if i.uuid in ids]
        if named:
            self._pending = [i for i in self._pending if i.uuid not in ids]
            for uid in ids:
                self._pending_ids.pop(uid, None)
            # Claude Code lists consumed UUIDs in order and repeats them on later frames.
            # Prefer the newest successful attempt in send order over an in-flight retry.
            attempts: dict[str, PendingInput] = {}
            for item in named:
                if item.uuid is not None and (item.written or item.uuid not in attempts):
                    attempts[item.uuid] = item
            if self._turn is not None:
                for prior in self._turn.inputs:
                    if prior.uuid is not None:
                        attempts.pop(prior.uuid, None)
            named = [i for i in named if i.uuid is None]
            named.extend(attempts.pop(uid) for uid in uuids or [] if uid in attempts)
        if self._turn is not None:
            self._turn.inputs.extend(named)
            self._main.history.extend(i.message for i in named)
            return self._turn
        # An interrupt before this turn stopped an earlier one.
        self.interrupted = False
        taken = named
        guessed = not taken
        if guessed and uuids != []:
            # Claude Code names a prompt sent without a UUID by a UUID of its own, or by none. A
            # prompt that the integration gave a UUID is named by it, so it is a guess only for a
            # CLI that names no prompts.
            pending: list[PendingInput] = []
            for item in self._pending:
                matches = item.uuid is None if self._names_prompts else item.unnamed
                (taken if matches else pending).append(item)
            self._pending = pending
            self._pending_ids = Counter(i.uuid for i in pending)
        # The turn nests under the span that was current when the application sent its input.
        parent = taken[0].context if taken else self._parent
        name = self._agent_name
        sent_at = min((i.at for i in taken), default=None)
        # A message sent while the previous turn ran waits for it, so the turn starts no earlier
        # than that turn ended.
        start = (
            (self._observed_at or _now())
            if sent_at is None
            else max(sent_at, self._last_turn_end if self._last_turn_end is not None else sent_at)
        )
        propagated = propagated_attributes(parent).get(_SESSION_ATTR)
        span = telemetry_dev.start_span(
            f"invoke_agent {name}" if name else "invoke_agent",
            type="agent",
            agent_name=name,
            parent=parent,
            start_time=start,
            attributes={_SESSION_ATTR: self._session_id}
            if propagated is None and self._session_id
            else None,
        )
        self._main.history.extend(i.message for i in taken)
        self._turn = _Turn(span, from_user=bool(taken), inputs=taken, guessed=guessed)
        return self._turn

    def _thread_for(self, parent_tool_use_id: str | None) -> _Thread:
        """The main loop, or the subagent that an Agent tool call started. A subagent's span
        starts at its first message, under the span of the tool call."""
        if parent_tool_use_id is None:
            return self._main
        existing = self._subagents.get(parent_tool_use_id)
        if existing is not None:
            return existing
        tool = self._tools.get(parent_tool_use_id)
        task = self._tasks.get(parent_tool_use_id)
        subagent_type = task.subagent_type if task is not None else None
        prompt = task.prompt if task is not None else None
        parent = tool.span if tool is not None else self._ensure_turn(None).span
        span = telemetry_dev.start_span(
            f"invoke_agent {subagent_type}" if subagent_type else "invoke_agent",
            type="agent",
            agent_name=subagent_type,
            start_time=self._observed_at or _now(),
            parent=child_context(parent),
            input=[{"role": "user", "content": prompt}]
            if prompt is not None
            else telemetry_dev.NOT_GIVEN,
        )
        agents = self._options.agents if self._options is not None else None
        definition = agents.get(subagent_type) if agents and subagent_type else None
        thread = _Thread(
            system=definition.prompt if definition is not None else None,
            span=span,
            background=task.background if task is not None else False,
        )
        self._subagents[parent_tool_use_id] = thread
        self._active[parent_tool_use_id] = thread
        return thread

    def _span_of(self, thread: _Thread) -> telemetry_dev.SpanHandle:
        return thread.span if thread.span is not None else self._ensure_turn(None).span

    def _start_chat(self, thread: _Thread, message_id: str, model: str, at: int) -> _Chat:
        self._end_chat(thread)
        span = telemetry_dev.start_span(
            f"chat {model}",
            type="generation",
            provider="anthropic",
            model=model,
            response_id=message_id or None,
            parent=child_context(self._span_of(thread)),
            start_time=at,
            input=list(thread.history),
            system_instructions=thread.system,
            attributes=_defined(
                {
                    "gen_ai.tool.definitions": self._tool_definitions
                    if thread is self._main
                    else None,
                    # The api_retry messages before a model call are the resends of its request.
                    "http.request.resend_count": len(thread.retries) or None,
                }
            ),
        )
        self._add_retries(span, thread)
        thread.chat = _Chat(message_id, span, model, at)
        return thread.chat

    def _end_chat(self, thread: _Thread) -> None:
        chat = thread.chat
        if chat is None:
            return
        thread.chat = None
        chat.content.extend(chat.partial[index] for index in sorted(chat.partial))
        output = self._add_to_history(thread, chat)
        if chat.tokens is not None:
            key = model_key(chat.model)
            self._recorded[key] = self._recorded.get(key, NO_TOKENS) + chat.tokens
        chat.span.end(
            output=[output],
            usage=chat.tokens.span_usage() if chat.tokens is not None else None,
            finish_reason=chat.stop_reason,
            error=_typed_error(chat.error, chat.error) if chat.error else None,
            end_time=chat.last_at,
        )

    def _add_to_history(self, thread: _Thread, chat: _Chat) -> dict[str, Any]:
        # The same list: blocks that arrive later are part of the same reply.
        output = {"role": "assistant", "content": chat.content}
        if not chat.in_history:
            thread.history.append(output)
        chat.in_history = True
        return output

    def _add_retries(self, span: telemetry_dev.SpanHandle, thread: _Thread) -> None:
        for retry in thread.retries:
            span.span.add_event("api_retry", retry.attrs, retry.at)
        thread.retries = []

    def _start_tool(self, thread: _Thread, tool_use_id: str, name: str, tool_input: object) -> None:
        if tool_use_id in self._tools:
            return
        mcp_server = name.split("__")[1] if name.startswith("mcp__") else None
        span = telemetry_dev.start_span(
            f"execute_tool {name}",
            type="tool",
            tool_name=name,
            tool_call_id=tool_use_id,
            start_time=self._observed_at or _now(),
            input=tool_input,
            parent=child_context(self._span_of(thread)),
            attributes={"claude_agent_sdk.mcp_server": mcp_server} if mcp_server else None,
        )
        self._tools[tool_use_id] = _Tool(span, thread)

    def _tool_result(
        self, tool_use_id: str, tool: _Tool, block: ToolResultBlock, detached: bool
    ) -> None:
        subagent = self._subagents.get(tool_use_id)
        if subagent is not None and not subagent.background:
            self._end_thread(subagent, output=block.content)
        decision = self._decisions.get(tool_use_id)
        # A hook or a path rule that denies a call sends no permission_denied: only the result's
        # permission_denials names it, so the span waits for the result.
        if block.is_error and decision is None and tool.thread is self._main and not detached:
            tool.failed = _Failed(block.content, self._observed_at or _now())
            return
        denied = decision is not None and decision.decision == "deny"
        self._end_tool(
            tool_use_id,
            tool,
            output=block.content,
            error=_typed_error("tool_error", _text_of(block.content))
            if block.is_error and not denied
            else None,
            attributes={"claude_agent_sdk.tool.detached": True} if detached else None,
        )

    def _end_tool(
        self,
        tool_use_id: str,
        tool: _Tool,
        *,
        output: object = telemetry_dev.NOT_GIVEN,
        error: Exception | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        decision = self._decisions.pop(tool_use_id, None)
        self._tools.pop(tool_use_id, None)
        self._ended.add(tool_use_id)
        end_time = self._observed_at or _now()
        if tool.failed is not None:
            output, end_time = tool.failed.output, tool.failed.at
            error = (
                None
                if decision is not None and decision.decision == "deny"
                else _typed_error("tool_error", _text_of(tool.failed.output))
            )
        tool.span.end(
            output=output,
            error=error,
            end_time=end_time,
            attributes=_defined(
                {
                    **(attributes or {}),
                    "claude_agent_sdk.permission.decision": decision.decision if decision else None,
                    "claude_agent_sdk.permission.source": decision.source if decision else None,
                    "claude_agent_sdk.permission.reason": (decision.reason or None)
                    if decision
                    else None,
                }
            ),
        )

    def decided(self, tool_use_id: str, decision: Decision) -> None:
        """A permission decision on a tool call: from the application's can_use_tool, which can
        ask a person, or from Claude Code, whose permission_denied message names the component
        that denied it, such as a rule or the mode."""
        if not self.finished:
            self._decisions[tool_use_id] = decision

    def _end_thread(
        self,
        thread: _Thread,
        *,
        output: object = telemetry_dev.NOT_GIVEN,
        error: Exception | None = None,
        end_time: int | None = None,
    ) -> None:
        self._end_chat(thread)
        if thread.ended:
            return
        thread.ended = True
        for tool_use_id, tool in list(self._tools.items()):
            if tool.thread is thread:
                self._end_tool(tool_use_id, tool, error=error)
        if thread.span is not None:
            self._add_retries(thread.span, thread)
            thread.span.end(
                output=output, error=error, end_time=end_time or self._observed_at or _now()
            )
            thread.span = None
        for key, active in self._active.items():
            if active is thread:
                del self._active[key]
                break
        # The entry stays so that late messages of the subagent open no second invoke_agent span;
        # its content goes.
        thread.history = []
        thread.system = None
