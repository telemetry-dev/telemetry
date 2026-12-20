"""Claude Agent SDK integration for telemetry.dev.

``instrument_claude_agent_sdk()`` traces every ``query()`` and ``ClaudeSDKClient`` of the process:
their turns, model calls, tool calls, and subagents, following the Claude Agent SDK section of the
SDK conformance doc, which the TypeScript package ``@telemetry-dev/claude-agent-sdk`` follows too.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import re
import threading
import uuid
import weakref
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
)
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import replace
from typing import Any, cast, overload
from urllib.parse import urlsplit

import telemetry_dev
from claude_agent_sdk import (
    AssistantMessage,
    CanUseTool,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    Message,
    PermissionResult,
    PermissionResultAllow,
    ResultMessage,
    SdkMcpTool,
    StreamEvent,
    ToolPermissionContext,
    ToolUseBlock,
)
from claude_agent_sdk._internal.client import InternalClient
from claude_agent_sdk._internal.query import Query
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from opentelemetry import context as otel_context
from opentelemetry.context import Context

from ._tracer import Decision, PendingInput, QueryTracer, child_context

__version__ = "0.1.0"

__all__ = ["__version__", "instrument_claude_agent_sdk", "uninstrument_claude_agent_sdk"]

_logger = logging.getLogger("telemetry_dev")

_API_KEY_VARIABLE = "TELEMETRY_DEV_API_KEY"

# The `_meta` key with which Claude Code names the tool call of an SDK MCP tool call.
_TOOL_USE_ID_META = "claudecode/toolUseId"

_TRACER_ATTR = "_telemetry_dev_tracer"

_OMIT = object()
_ORIGINALS: list[tuple[type[Any], str, Any, Any]] = []
# The SDK's own methods, kept after uninstrument_claude_agent_sdk() for the queries and clients
# that are still running.
_SDK_METHODS: dict[tuple[type[Any], str], Any] = {}
_install_lock = threading.Lock()
_agent_name: str | None = None
# Clients connected while instrumented, whose tracers uninstrument_claude_agent_sdk() ends.
_connected_clients: weakref.WeakValueDictionary[int, ClaudeSDKClient] = (
    weakref.WeakValueDictionary()
)
_warned_duplicate = False

# The SDK reader inherits the query context at startup. Each server inherits its name when
# the reader opens the MCP bridge, before individual tool calls arrive.
_run: ContextVar[QueryTracer | None] = ContextVar("claude_agent_run", default=None)
_server: ContextVar[str | None] = ContextVar("claude_agent_server", default=None)


def _report(message: str, exc: BaseException) -> None:
    client = telemetry_dev.get_client()
    if client is not None:
        client.report(f"claude-agent-sdk: {message}", exc)


def _mcp_name(name: str) -> str:
    """Claude Code's name for an MCP server or tool: characters outside ``[A-Za-z0-9_-]`` become
    ``_``."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    return scheme, parts.hostname or "", parts.port or {"https": 443, "http": 80}.get(scheme)


def _is_telemetry_dev_endpoint(endpoint: str, base_url: str | None) -> bool:
    """Whether an OTLP endpoint is telemetry.dev's, or the base URL the SDK exports to."""
    try:
        origin = _origin(endpoint.strip())
        host = origin[1]
        if host == "telemetry.dev" or host.endswith(".telemetry.dev"):
            return True
        return bool(origin[0]) and base_url is not None and origin == _origin(base_url)
    except ValueError:
        return False


def _truthy(value: str | None) -> bool:
    return value is not None and value not in ("", "0") and value.lower() != "false"


def _traces_exporters_without_duplicate(env: Mapping[str, str], base_url: str | None) -> str | None:
    """The trace exporters of the Claude Code process without ``otlp``, when Claude Code would also
    send its own traces of the same runs to telemetry.dev. Ingest keeps the tokens of both client
    spans of one model call, so each call would count twice. Its metrics and log events still
    export."""
    global _warned_duplicate
    if not _truthy(env.get("CLAUDE_CODE_ENABLE_TELEMETRY")):
        return None
    exporters = [name.strip() for name in env.get("OTEL_TRACES_EXPORTER", "").split(",")]
    if "otlp" not in exporters:
        return None
    # OpenTelemetry reads a blank variable as unset.
    traces = env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
    endpoint = traces if traces.strip() else env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    if not _is_telemetry_dev_endpoint(endpoint, base_url):
        return None
    if not _warned_duplicate:
        _warned_duplicate = True
        _logger.warning(
            "claude-agent-sdk: removed otlp from Claude Code's OTEL_TRACES_EXPORTER for traced "
            "queries, because its OTLP traces endpoint (OTEL_EXPORTER_OTLP_TRACES_ENDPOINT or "
            "OTEL_EXPORTER_OTLP_ENDPOINT) is telemetry.dev and each model call would count twice. "
            "Claude Code's metrics and log events still export."
        )
    return ",".join(name for name in exporters if name != "otlp") or "none"


def _child_env(env: dict[str, str], base_url: str | None, traced: bool) -> dict[str, str]:
    """``options.env`` for the Claude Code process: with the telemetry.dev API key emptied, so that
    a command of the agent cannot read it, and without a second trace export to telemetry.dev. The
    SDK merges ``options.env`` over the inherited environment, so a variable can only be emptied,
    not removed."""
    merged = {**os.environ, **env}
    out = dict(env)
    out[_API_KEY_VARIABLE] = ""
    exporters = _traces_exporters_without_duplicate(merged, base_url) if traced else None
    if exporters is not None:
        out["OTEL_TRACES_EXPORTER"] = exporters
    return out


def _record_decisions(can_use_tool: CanUseTool | None, tracer: QueryTracer) -> CanUseTool | None:
    """Records each decision of the application's ``can_use_tool`` on the span of its tool call."""
    if can_use_tool is None:
        return None
    decide = can_use_tool

    async def recorded(
        tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext
    ) -> PermissionResult:
        result = await decide(tool_name, tool_input, context)
        try:
            if context.tool_use_id is not None:
                allowed = isinstance(result, PermissionResultAllow)
                tracer.decided(
                    context.tool_use_id,
                    Decision(
                        "allow" if allowed else "deny",
                        "can_use_tool",
                        None if isinstance(result, PermissionResultAllow) else result.message,
                    ),
                )
        except Exception as exc:
            _report("could not record a permission decision", exc)
        return result

    return recorded


def _traced_options(
    options: ClaudeAgentOptions, tracer: QueryTracer, base_url: str | None
) -> ClaudeAgentOptions:
    """The options Claude Code gets: with partial messages and the text of subagents, which the
    tracer reads and ``_caller_view`` removes again unless the application asked for them."""
    return replace(
        options,
        include_partial_messages="include-partial-messages" not in options.extra_args,
        forward_subagent_text=True,
        can_use_tool=_record_decisions(options.can_use_tool, tracer),
        env=_child_env(options.env, base_url, traced=True),
    )


def _valid_ids(first: object, ids: object) -> bool:
    # The SDK copies these from JSON without checking the annotated types.
    return (first is None or isinstance(first, str)) and (
        ids is None
        or (isinstance(ids, list) and all(isinstance(uid, str) for uid in cast(list[object], ids)))
    )


def _caller_view(
    message: Message, options: ClaudeAgentOptions, tracer: QueryTracer
) -> Message | None:
    """The message as the application asked for it, or None for one it did not ask for."""
    if isinstance(message, (StreamEvent, AssistantMessage, ResultMessage)) and tracer.generated_ids:
        ids = message.user_message_uuids
        first = message.user_message_uuid
        valid = _valid_ids(first, ids)
        visible = [uid for uid in ids or [] if uid not in tracer.generated_ids] if valid else []
        if valid and (first in tracer.generated_ids or len(visible) != len(ids or [])):
            message = replace(
                message,
                user_message_uuid=None if first in tracer.generated_ids else first,
                user_message_uuids=visible or None,
            )
        if valid and isinstance(message, ResultMessage):
            tracer.generated_ids.difference_update(ids or [])
            if first:
                tracer.generated_ids.discard(first)
    if isinstance(message, StreamEvent):
        return (
            message
            if options.include_partial_messages or "include-partial-messages" in options.extra_args
            else None
        )
    # Without forward_subagent_text the SDK still sends a subagent's prompt and its tool blocks,
    # but no text or thinking of its replies.
    if (
        options.forward_subagent_text
        or not isinstance(message, AssistantMessage)
        or message.parent_tool_use_id is None
    ):
        return message
    kept = [block for block in message.content if isinstance(block, ToolUseBlock)]
    if not kept:
        return None
    if len(kept) == len(message.content):
        return message
    return replace(message, content=list(kept))


def _user_message(prompt: str) -> dict[str, Any]:
    return {"type": "user", "message": {"role": "user", "content": prompt}}


def _with_uuid(message: dict[str, Any]) -> dict[str, Any]:
    """The message with a UUID, which Claude Code keeps as the message's ID and names in the
    ``user_message_uuids`` of the turn that answers it. Without one, prompts sent before the
    application reads would all be the input of the first turn."""
    if message.get("type") != "user" or message.get("uuid"):
        return message
    return {**message, "uuid": str(uuid.uuid4())}


def _sent(
    tracer: QueryTracer, message: Mapping[str, Any], context: Context, *, unnamed: bool = True
) -> PendingInput | None:
    try:
        return tracer.sent(message, context, unnamed=unnamed)
    except Exception as exc:
        _report("could not record a prompt message", exc)
        return None


async def _record_sent(
    prompt: AsyncIterable[dict[str, Any]], tracer: QueryTracer, context: Context
) -> AsyncGenerator[dict[str, Any], None]:
    """Records each message of a prompt stream as the SDK sends it."""
    async for message in prompt:
        if tracer.finished:
            yield message
            continue
        unnamed = not message.get("uuid")
        message = _with_uuid(message)
        if unnamed and message.get("uuid") and not tracer.sdk_stamps_prompts:
            tracer.generated_ids.add(message["uuid"])
        pending = _sent(tracer, message, context, unnamed=unnamed)
        try:
            yield message
            if pending is not None:
                pending.written = True
        except GeneratorExit:
            # client.query() requests the next item only after the current write succeeds.
            if message.get("type") == "user" and pending is not None:
                tracer.uncertain_write(pending)
            raise


@overload
def _record_prompt(prompt: str, tracer: QueryTracer, context: Context) -> str: ...
@overload
def _record_prompt(
    prompt: AsyncIterable[dict[str, Any]], tracer: QueryTracer, context: Context
) -> AsyncIterable[dict[str, Any]]: ...
@overload
def _record_prompt(
    prompt: str | AsyncIterable[dict[str, Any]], tracer: QueryTracer, context: Context
) -> str | AsyncIterable[dict[str, Any]]: ...
@overload
def _record_prompt(
    prompt: str | AsyncIterable[dict[str, Any]] | None, tracer: QueryTracer, context: Context
) -> str | AsyncIterable[dict[str, Any]] | None: ...
def _record_prompt(
    prompt: str | AsyncIterable[dict[str, Any]] | None, tracer: QueryTracer, context: Context
) -> str | AsyncIterable[dict[str, Any]] | None:
    if isinstance(prompt, str):
        _sent(tracer, _user_message(prompt), context)
        return prompt
    return None if prompt is None else _record_sent(prompt, tracer, context)


def _observe(tracer: QueryTracer, message: Message) -> None:
    try:
        tracer.observe(message)
    except Exception as exc:
        _report(f"could not trace a {type(message).__name__}", exc)


def _tracing_client() -> telemetry_dev.Client | None:
    client = telemetry_dev.get_client()
    return client if client is not None and client.enabled else None


def _original(cls: type[Any], name: str) -> Any:
    return _SDK_METHODS[cls, name]


async def _next_message(
    inner: AsyncIterator[Message], tracer: QueryTracer | None
) -> Message | None:
    # The SDK starts its reader lazily. Reset before yielding control to the caller.
    token = _run.set(tracer)
    try:
        return await anext(inner, None)
    finally:
        _run.reset(token)


def _caller_options(options: ClaudeAgentOptions, transport: object) -> ClaudeAgentOptions:
    if not isinstance(transport, SubprocessCLITransport):
        return options
    # The transport builds the CLI arguments, but the client sends these at initialization.
    return replace(
        vars(transport)["_options"],
        forward_subagent_text=options.forward_subagent_text,
        agents=options.agents,
    )


async def _process_query(
    self: InternalClient,
    prompt: str | AsyncIterable[dict[str, Any]],
    options: ClaudeAgentOptions,
    transport: Any = None,
) -> AsyncIterator[Message]:
    original = _original(InternalClient, "process_query")
    client = _tracing_client()
    if client is None:
        # Nothing is traced, but the agent still must not read the key.
        untraced = replace(options, env=_child_env(options.env, None, traced=False))
        async with aclosing(original(self, prompt, untraced, transport)) as messages:
            while (message := await _next_message(messages, None)) is not None:
                yield message
        return

    context = otel_context.get_current()
    caller = _caller_options(options, transport)
    tracer = QueryTracer(caller, context, _agent_name)
    traced_prompt = _record_prompt(prompt, tracer, context)
    inner = original(
        self, traced_prompt, _traced_options(options, tracer, client.config.base_url), transport
    )
    failure: Exception | None = None
    cancelled = False
    try:
        while (message := await _next_message(inner, tracer)) is not None:
            _observe(tracer, message)
            view = _caller_view(message, caller, tracer)
            if view is not None:
                yield view
    except Exception as exc:
        failure = exc
        raise
    except BaseException:
        # The application stopped reading, such as with `break`, or its task was cancelled.
        cancelled = True
        raise
    finally:
        # Before the SDK stops Claude Code, which can take seconds: the turn ended here.
        tracer.finish(failure, cancelled=cancelled)
        await inner.aclose()


async def _connect(
    self: ClaudeSDKClient, prompt: str | AsyncIterable[dict[str, Any]] | None = None
) -> None:
    original = _original(ClaudeSDKClient, "connect")
    options = self.options
    previous: QueryTracer | None = self.__dict__.pop(_TRACER_ATTR, None)
    if previous is not None:
        previous.finish(cancelled=True)
    client = _tracing_client()
    if client is None:
        traced_options = replace(options, env=_child_env(options.env, None, traced=False))
    else:
        context = otel_context.get_current()
        tracer = QueryTracer(
            _caller_options(options, vars(self).get("_custom_transport")), context, _agent_name
        )
        tracer.sdk_stamps_prompts = getattr(options, "wait_for_background_agents", False)
        with _install_lock:
            active = bool(_ORIGINALS)
            if active:
                setattr(self, _TRACER_ATTR, tracer)
                _connected_clients[id(self)] = self
        if active:
            prompt = _record_prompt(prompt, tracer, context)
            traced_options = _traced_options(options, tracer, client.config.base_url)
        else:
            traced_options = replace(options, env=_child_env(options.env, None, traced=False))
    # connect() reads the options; the application keeps its own.
    self.options = traced_options
    token = _run.set(getattr(self, _TRACER_ATTR, None))
    try:
        await original(self, prompt)
    except BaseException:
        # Not every failure goes through disconnect(), such as invalid session store options.
        failed: QueryTracer | None = self.__dict__.pop(_TRACER_ATTR, None)
        if failed is not None:
            failed.finish(cancelled=True)
        raise
    finally:
        _run.reset(token)
        self.options = options


async def _query(
    self: ClaudeSDKClient, prompt: str | AsyncIterable[dict[str, Any]], session_id: str = "default"
) -> None:
    original = _original(ClaudeSDKClient, "query")
    tracer: QueryTracer | None = getattr(self, _TRACER_ATTR, None)
    if tracer is not None:
        # A string is sent as a stream of one message, which the SDK writes the same way, so
        # that it gets a UUID.
        stream = _one_message(prompt, session_id) if isinstance(prompt, str) else prompt
        # The turn that answers this prompt nests under the span current here.
        async with aclosing(_record_sent(stream, tracer, otel_context.get_current())) as messages:
            await original(self, messages, session_id)
        return
    await original(self, prompt, session_id)


async def _one_message(prompt: str, session_id: str) -> AsyncIterator[dict[str, Any]]:
    yield {**_user_message(prompt), "parent_tool_use_id": None, "session_id": session_id}


async def _client_messages(
    client: ClaudeSDKClient, inner: AsyncGenerator[Message, None]
) -> AsyncIterator[Message]:
    tracer: QueryTracer | None = getattr(client, _TRACER_ATTR, None)
    options = _caller_options(client.options, vars(client).get("_custom_transport"))
    async with aclosing(inner):
        try:
            async for message in inner:
                if tracer is None:
                    yield message
                    continue
                _observe(tracer, message)
                view = _caller_view(message, options, tracer)
                if view is not None:
                    yield view
            if tracer is not None:
                tracer.flush_tasks()
        except Exception as exc:
            # A stopped read, such as a `break` out of receive_response(), ends nothing: the
            # next read goes on with the same turns. A failed one ends them.
            if tracer is not None:
                tracer.finish(exc)
            raise


def _receive_messages(self: ClaudeSDKClient) -> AsyncIterator[Message]:
    return _client_messages(self, _original(ClaudeSDKClient, "receive_messages")(self))


def _receive_until_idle(self: ClaudeSDKClient, query: Query) -> AsyncIterator[Message]:
    return _client_messages(self, _original(ClaudeSDKClient, "_receive_until_idle")(self, query))


async def _interrupt(self: ClaudeSDKClient) -> None:
    tracer: QueryTracer | None = getattr(self, _TRACER_ATTR, None)
    if tracer is not None:
        tracer.interrupted = True
    await _original(ClaudeSDKClient, "interrupt")(self)


async def _disconnect(self: ClaudeSDKClient) -> None:
    with _install_lock:
        _connected_clients.pop(id(self), None)
        tracer: QueryTracer | None = self.__dict__.pop(_TRACER_ATTR, None)
    if tracer is not None:
        # Before Claude Code stops, which can take seconds: an open turn ends here, cancelled.
        tracer.finish(cancelled=True)
    await _original(ClaudeSDKClient, "disconnect")(self)


def _tool_call(message: Mapping[str, Any]) -> tuple[str, object, str] | None:
    if message.get("method") != "tools/call":
        return None
    params = message.get("params")
    if not isinstance(params, Mapping):
        return None
    params = cast(Mapping[str, Any], params)
    meta = params.get("_meta")
    tool_use_id = (
        cast(Mapping[str, Any], meta).get(_TOOL_USE_ID_META) if isinstance(meta, Mapping) else None
    )
    name = params.get("name")
    if not isinstance(tool_use_id, str) or not isinstance(name, str):
        return None
    return name, params.get("arguments") or {}, tool_use_id


def _record_definitions(tracer: QueryTracer, server_name: str, response: object) -> None:
    """Keeps the definitions of an SDK MCP server's tools for the ``chat`` spans."""
    result = (
        cast(Mapping[str, Any], response).get("result") if isinstance(response, Mapping) else None
    )
    tools = cast(Mapping[str, Any], result).get("tools") if isinstance(result, Mapping) else None
    if not isinstance(tools, list):
        return
    for tool in cast(list[object], tools):
        if not isinstance(tool, Mapping):
            continue
        tool = cast(Mapping[str, Any], tool)
        name = f"mcp__{_mcp_name(server_name)}__{_mcp_name(str(tool.get('name')))}"
        definition: dict[str, Any] = {"type": "function", "name": name}
        if tool.get("description") is not None:
            definition["description"] = tool["description"]
        if tool.get("annotations"):
            definition["annotations"] = tool["annotations"]
        tracer.sdk_tool_definitions[name] = definition


async def _handle_sdk_mcp_request(
    self: Query, server_name: str, message: dict[str, Any]
) -> dict[str, Any] | None:
    original = _original(Query, "_handle_sdk_mcp_request")
    tracer = _run.get()
    if tracer is None:
        return await original(self, server_name, message)
    calls = tracer.tool_calls.setdefault(server_name, [])
    call = _tool_call(message)
    if call is not None:
        calls.append(call)
    token = _server.set(server_name)
    try:
        response = await original(self, server_name, message)
    finally:
        _server.reset(token)
        if call is not None:
            calls[:] = [entry for entry in calls if entry is not call]
    if message.get("method") == "tools/list":
        try:
            _record_definitions(tracer, server_name, response)
        except Exception as exc:
            _report("could not record the tools of an SDK MCP server", exc)
    return response


Handler = Callable[..., Awaitable[dict[str, Any]]]


def _in_tool_span(name: str, handler: Handler) -> Handler:
    """Runs a tool() handler inside the span of its tool call, so that the spans it makes nest
    under it."""

    @functools.wraps(handler)
    async def run(*positional: Any, **kwargs: Any) -> dict[str, Any]:
        tracer, server = _run.get(), _server.get()
        if tracer is None or server is None or len(positional) != 1 or kwargs:
            return await handler(*positional, **kwargs)
        arguments = positional[0]
        calls = tracer.tool_calls.get(server, [])
        for index, (tool_name, args, tool_use_id) in enumerate(calls):
            if tool_name == name and args == arguments:
                calls.pop(index)
                span = tracer.tool_span(tool_use_id)
                break
        else:
            return await handler(arguments)
        if span is None:
            return await handler(arguments)
        token = otel_context.attach(child_context(span))
        try:
            return await handler(arguments)
        finally:
            otel_context.detach(token)

    return run


def _get_handler(tool: SdkMcpTool[Any]) -> Handler:
    handler: Handler = tool.__dict__["handler"]
    if _run.get() is None or _server.get() is None:
        return handler
    return _in_tool_span(tool.name, handler)


def _set_handler(tool: SdkMcpTool[Any], handler: Handler) -> None:
    tool.__dict__["handler"] = handler


# The SDK calls `tool.handler(arguments)` when Claude Code calls a tool, also for the tools that
# the application made before it instrumented the SDK. A property on the class reads the handler
# that each tool keeps in its __dict__ and wraps it.
_HANDLER_PROPERTY = property(_get_handler, _set_handler)


def _patch(cls: type[Any], name: str, replacement: Any) -> None:
    original = vars(cls).get(name, _OMIT)
    if original is _OMIT and name != "handler":
        return
    _SDK_METHODS.setdefault((cls, name), original)
    setattr(cls, name, replacement)
    _ORIGINALS.append((cls, name, original, replacement))


async def _launch(self: SubprocessCLITransport) -> None:
    # A caller-supplied subprocess transport owns separate options. The SDK reads these
    # at spawn, ignoring the options passed to query() or connect().
    options: ClaudeAgentOptions = vars(self)["_options"]
    tracer = _run.get()
    client = _tracing_client() if tracer else None
    if tracer and client:
        vars(self)["_options"] = _traced_options(options, tracer, client.config.base_url)
    else:
        vars(self)["_options"] = replace(options, env=_child_env(options.env, None, traced=False))
    try:
        await _original(SubprocessCLITransport, "connect")(self)
    finally:
        vars(self)["_options"] = options


def _build_command(self: SubprocessCLITransport) -> list[str]:
    command: list[str] = _original(SubprocessCLITransport, "_build_command")(self)
    tracer = _run.get()
    if tracer:
        tracer.launching(command)
    return command


def instrument_claude_agent_sdk(agent_name: str | None = None) -> None:
    """Traces each ``query()`` and ``ClaudeSDKClient`` of the process. Call ``telemetry_dev.init()``
    first. ``agent_name`` is ``gen_ai.agent.name`` of each turn's ``invoke_agent`` span."""
    global _agent_name
    with _install_lock:
        _agent_name = agent_name
        if _ORIGINALS:
            return
        _patch(InternalClient, "process_query", _process_query)
        _patch(SubprocessCLITransport, "connect", _launch)
        _patch(SubprocessCLITransport, "_build_command", _build_command)
        _patch(ClaudeSDKClient, "connect", _connect)
        _patch(ClaudeSDKClient, "query", _query)
        _patch(ClaudeSDKClient, "receive_messages", _receive_messages)
        # Since 0.2.196 receive_response() reads through it with wait_for_background_agents.
        _patch(ClaudeSDKClient, "_receive_until_idle", _receive_until_idle)
        _patch(ClaudeSDKClient, "interrupt", _interrupt)
        _patch(ClaudeSDKClient, "disconnect", _disconnect)
        _patch(Query, "_handle_sdk_mcp_request", _handle_sdk_mcp_request)
        _patch(SdkMcpTool, "handler", _HANDLER_PROPERTY)


def uninstrument_claude_agent_sdk() -> None:
    """Restores the SDK. A ``query()`` already running stays traced until it ends; the open turn of
    a connected ``ClaudeSDKClient`` ends here, cancelled, and its later turns are not traced. Such
    a client keeps receiving the partial messages and subagent text that the integration asked
    Claude Code for, until it reconnects."""
    detached: list[QueryTracer] = []
    with _install_lock:
        for client in list(_connected_clients.values()):
            tracer: QueryTracer | None = client.__dict__.pop(_TRACER_ATTR, None)
            if tracer is not None:
                detached.append(tracer)
        _connected_clients.clear()
        while _ORIGINALS:
            cls, name, original, replacement = _ORIGINALS.pop()
            if vars(cls).get(name, _OMIT) is not replacement:
                continue
            if original is _OMIT:
                delattr(cls, name)
            else:
                setattr(cls, name, original)
    # Ending a span can call application code, including instrumentation itself.
    for tracer in detached:
        finish = functools.partial(tracer.finish, cancelled=True)
        loop = tracer.owner
        if tracer.owner_thread == threading.get_ident():
            finish()
        elif isinstance(loop, asyncio.AbstractEventLoop):
            if loop.is_running():
                loop.call_soon_threadsafe(finish)
            else:
                finish()
        else:
            loop.run_sync_soon(finish)
