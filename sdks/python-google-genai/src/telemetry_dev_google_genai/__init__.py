# Google GenAI accepts both pydantic models and plain dicts; the defensive readers below
# intentionally traverse dynamic shapes without trusting SDK internals.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false
# pyright: reportUnnecessaryIsInstance=false

from __future__ import annotations

import contextvars
import json
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from functools import wraps
from io import StringIO
from typing import Any, TypeVar, cast
from weakref import WeakKeyDictionary

import telemetry_dev
from google.genai import _extra_utils, errors
from google.genai.client import AsyncClient, Client
from google.genai.models import AsyncModels, Models
from google.genai.operations import AsyncOperations, Operations
from telemetry_dev._serialize import json_dumps

__version__ = "0.2.8"

ProviderResolver = Callable[[object | None], str]
RequestMapper = Callable[[Any, Any, Any], tuple[str, dict[str, Any]]]
ResponseMapper = Callable[[Any], dict[str, Any]]

_WRAPPED_ATTR = "_telemetry_dev_google_genai_wrapped"
_ORIGINAL_ATTR = "_telemetry_dev_google_genai_original"
_ORIGINALS: list[tuple[type[Any], str, Any, Any]] = []
_installed = False
_install_lock = threading.Lock()


def _reset_install_lock_in_child() -> None:
    """A thread of the parent can hold the lock at a fork, and only this thread exists here."""
    global _install_lock
    _install_lock = threading.Lock()


# A hook is enough: a fork that runs no hooks, as uWSGI's fork of its workers by default,
# starts from its master, which serves no requests. os.register_at_fork cannot remove a hook,
# and importlib.reload runs this module again with the same globals, so the hook of the first
# run stays. Windows has no fork.
if hasattr(os, "register_at_fork") and "_install_fork_hook" not in globals():
    _install_fork_hook = True
    os.register_at_fork(after_in_child=_reset_install_lock_in_child)

_T = TypeVar("_T")
# Each call sets it, to None without AFC, so a call made inside an AFC tool does not add its usage
# to the outer call. A destroyed task closes its coroutine in another context, where reset() raises
# ValueError, so the async calls ignore that error.
_AFC_USAGE_STATE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "telemetry_dev_google_genai_afc_usage_state", default=None
)
_MAX_PENDING_VIDEO_OPERATIONS = 1024
# The client errors in the retry list of the SDK. A later poll of the operation can succeed.
_RETRYABLE_CLIENT_ERRORS = (408, 429)
_MAX_CAPTURE_DEPTH = 32
# The core applies max_attribute_length after the mask. More candidates than this are not kept.
_STREAM_CAPTURE_MAX_ITEMS = 1000
# Retained finish reasons stay outside the output budget so a terminal one is still exported,
# so each is capped instead. Gemini's longest is 25 characters.
_FINISH_REASON_MAX_LENGTH = 128
_CAPTURE_TRUNCATED_ATTRIBUTE = "telemetry.dev.capture.truncated"

_BUILTIN_TOOL_FIELDS = (
    ("google_search", "googleSearch"),
    ("google_search_retrieval", "googleSearchRetrieval"),
    ("code_execution", "codeExecution"),
    ("url_context", "urlContext"),
    ("computer_use", "computerUse"),
    ("file_search", "fileSearch"),
    ("retrieval", "retrieval"),
    ("google_maps", "googleMaps"),
    ("enterprise_web_search", "enterpriseWebSearch"),
    ("parallel_ai_search", "parallelAiSearch"),
    ("mcp_servers", "mcpServers"),
)


def _camel_name(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(part.capitalize() for part in parts[1:])


def _field(value: Any, name: str) -> Any:
    camel = _camel_name(name)
    if isinstance(value, Mapping):
        if name in value:
            return value[name]
        return value.get(camel)
    for key in (name, camel):
        if hasattr(value, key):
            return getattr(value, key, None)
    return None


def _sequence_items(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return list(cast(Sequence[Any], value))
    return []


def _native(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json", by_alias=True, exclude_none=True)
        except Exception:
            try:
                return value.model_dump(by_alias=True, exclude_none=True)
            except Exception:
                return str(value)
    if isinstance(value, Mapping):
        return {str(key): _native(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_native(item) for item in value]
    if hasattr(value, "value") and not isinstance(value, str | int | float | bool):
        return _native(value.value)
    return value


def _normalized_content_input(contents: Any) -> list[Any]:
    if contents is None:
        return []
    if isinstance(contents, str):
        return [{"role": "user", "parts": [{"text": contents}]}]
    items = _sequence_items(contents)
    if items:
        if any(
            _string(_field(item, "role")) is not None or _sequence_items(_field(item, "parts"))
            for item in items
        ):
            return [_native(item) for item in items]
        parts: list[Any] = []
        for item in items:
            if isinstance(item, str):
                parts.append({"text": item})
            else:
                parts.append(_native(item))
        return [{"role": "user", "parts": parts}]
    if _string(_field(contents, "role")) is None and not _sequence_items(_field(contents, "parts")):
        return [{"role": "user", "parts": [_native(contents)]}]
    return [_native(contents)]


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return value
    return None


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _enum_value(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "value") and not isinstance(value, str):
        raw = value.value
        return raw if isinstance(raw, str) else str(raw)
    return _string(value)


def _usage(fields: dict[str, int | float | None]) -> dict[str, int | float] | None:
    usage = {key: value for key, value in fields.items() if value is not None}
    return usage or None


def _sum_usage(
    total: dict[str, int | float] | None, part: dict[str, int | float] | None
) -> dict[str, int | float] | None:
    if not total:
        return part
    if not part:
        return total
    merged = dict(total)
    for key, value in part.items():
        merged[key] = merged.get(key, 0) + value
    return merged


def _afc_usage_state(config: Any) -> dict[str, Any] | None:
    try:
        if _extra_utils.should_disable_afc(config):
            return None
        tools = _sequence_items(_field(config, "tools"))
        if not any(
            callable(tool)
            or callable(getattr(tool, "call_tool", None))
            or callable(getattr(tool, "callTool", None))
            for tool in tools
        ):
            return None
        return {}
    except Exception:
        return None


def _earlier_afc_usage() -> dict[str, Any]:
    return dict(_AFC_USAGE_STATE.get() or {})


def _record_afc_usage(response: Any, earlier: Mapping[str, Any]) -> Any:
    """Sets the call's usage to that of the ``earlier`` turns plus this response's. The chunks of
    a streamed turn carry cumulative usage, so each one replaces the last."""
    state = _AFC_USAGE_STATE.get()
    if state is None:
        return response
    try:
        fields = _generate_response_fields(response)
        usage = fields.get("usage")
        if isinstance(usage, dict):
            state["usage"] = _sum_usage(
                cast(dict[str, int | float] | None, earlier.get("usage")), usage
            )
        attrs = fields.get("attributes")
        if isinstance(attrs, Mapping):
            tool_use = _number(attrs.get("google_genai.usage.tool_use_prompt_tokens"))
            if tool_use is not None:
                state["tool_use_prompt_tokens"] = int(
                    earlier.get("tool_use_prompt_tokens", 0)
                ) + int(tool_use)
    except Exception as exc:
        # The turn's usage is lost, so the call's usage is undercounted; its output is not cut.
        report_error = state.get("report_error")
        if callable(report_error):
            report_error(exc)
    return response


def _fields_with_afc_usage(fields: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any]:
    usage = state.get("usage") if state else None
    if isinstance(usage, dict):
        fields["usage"] = usage
    tool_use = _number(state.get("tool_use_prompt_tokens")) if state else None
    if tool_use is not None:
        attrs = fields.get("attributes")
        if not isinstance(attrs, dict):
            attrs = {}
            fields["attributes"] = attrs
        attrs["google_genai.usage.tool_use_prompt_tokens"] = int(tool_use)
    return fields


def _stop_sequences(value: Any) -> list[str] | None:
    if isinstance(value, str):
        return [value]
    strings = [item for item in (_string(part) for part in _sequence_items(value)) if item]
    return strings or None


def _json_attr(value: Any) -> str | None:
    try:
        return json_dumps(_native(value), default=None)
    except (TypeError, ValueError, RecursionError):
        return None


def _clean_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


def _safe_fields(
    mapper: ResponseMapper,
    response: Any,
    handle: telemetry_dev.SpanHandle | None,
    report_error: Callable[[BaseException], None] | None = None,
) -> dict[str, Any]:
    try:
        return mapper(response)
    except Exception as exc:
        if report_error is not None:
            report_error(exc)
        elif handle is not None:
            _stream_span_reporter(handle)(exc)
        else:
            # A finished video operation is ended where its span handle is not kept.
            client = telemetry_dev.get_client()
            if client is not None:
                client.report("provider instrumentation failed", exc)
        # The call succeeded, so it is not failed; its output and response fields are lost.
        return {"attributes": {_CAPTURE_TRUNCATED_ATTRIBUTE: True}}


def _end_once(handle: telemetry_dev.SpanHandle) -> Callable[..., None]:
    ended = False

    def end(**fields: Any) -> None:
        nonlocal ended
        if ended:
            return
        ended = True
        handle.end(**_clean_fields(fields))

    return end


def _output_type(config: Any) -> str | None:
    if config is None:
        return None
    mime = _string(_field(config, "response_mime_type"))
    if mime == "application/json":
        return "json"
    if (
        _field(config, "response_schema") is not None
        or _field(config, "response_json_schema") is not None
    ):
        return "json"
    if mime == "text/plain":
        return "text"
    return None


def _tool_definitions(tools: Any) -> str | None:
    """The request tools as ``gen_ai.tool.definitions``. Descriptions and schemas are prompt
    content and need input capture on. The core SDK also strips them with capture off; this
    check keeps them out with a core older than that rule."""
    items = _sequence_items(tools)
    if not items:
        return None
    client = telemetry_dev.get_client()
    content = client is not None and client.capture_input
    definitions: list[Any] = []
    for tool in items:
        if callable(tool):
            tool_name = getattr(tool, "__name__", None)
            if tool_name:
                definitions.append({"type": "function", "name": tool_name})
            continue
        if callable(getattr(tool, "call_tool", None)) or callable(getattr(tool, "callTool", None)):
            tool_name = getattr(tool, "name", None)
            if tool_name:
                definitions.append({"type": "function", "name": tool_name})
            continue
        native = _native(tool)
        tool_dict = native if isinstance(native, Mapping) else {}
        decls = tool_dict.get("function_declarations") or tool_dict.get("functionDeclarations")
        if decls is None:
            decls = _field(tool, "function_declarations")
        for decl in _sequence_items(decls):
            decl_native = _native(decl)
            if not isinstance(decl_native, Mapping):
                continue
            entry: dict[str, Any] = {"type": "function", "name": decl_native.get("name")}
            if not content:
                if entry["name"]:
                    definitions.append(entry)
                continue
            if decl_native.get("description") is not None:
                entry["description"] = decl_native.get("description")
            parameters = decl_native.get("parameters")
            if parameters is None:
                parameters = decl_native.get("parameters_json_schema")
            if parameters is None:
                parameters = decl_native.get("parametersJsonSchema")
            if parameters is not None:
                entry["parameters"] = parameters
            if entry.get("name"):
                definitions.append(entry)
        for field_name, type_name in _BUILTIN_TOOL_FIELDS:
            if _field(tool, field_name) is not None or (
                isinstance(tool_dict, Mapping) and tool_dict.get(field_name) is not None
            ):
                definitions.append({"type": type_name})
    if not definitions:
        return None
    # A schema that cannot be serialized leaves the types and names.
    return _json_attr(definitions) or _json_attr(
        [{key: tool[key] for key in ("type", "name") if key in tool} for tool in definitions]
    )


def _request_attributes(config: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    candidate_count = _number(_field(config, "candidate_count"))
    if candidate_count is not None:
        attrs["gen_ai.request.choice.count"] = int(candidate_count)
    tools = _tool_definitions(_field(config, "tools"))
    if tools is not None:
        attrs["gen_ai.tool.definitions"] = tools
    for field_name, attr_name in (
        ("tool_config", "google_genai.request.tool_config"),
        ("safety_settings", "google_genai.request.safety_settings"),
        ("thinking_config", "google_genai.request.thinking_config"),
        ("labels", "google_genai.request.labels"),
        ("response_modalities", "google_genai.request.response_modalities"),
    ):
        value = _field(config, field_name)
        if value is None:
            continue
        encoded = _json_attr(value)
        if encoded is not None:
            attrs[attr_name] = encoded
    cached_content = _field(config, "cached_content")
    if cached_content is not None:
        cached = _string(cached_content) or _string(_field(cached_content, "name"))
        if cached is not None:
            attrs["google_genai.request.cached_content"] = cached
    return attrs


def _prompt_attributes(messages: object) -> dict[str, Any]:
    # Older cores have no prompt_attributes_for and record a prompt only inside with_prompt.
    read = getattr(telemetry_dev, "prompt_attributes_for", None)
    return cast("dict[str, Any]", read(messages)) if callable(read) else {}


def _generate_request_fields(model: Any, contents: Any, config: Any) -> tuple[str, dict[str, Any]]:
    model_name = _string(model) or "unknown"
    fields: dict[str, Any] = {
        "type": "generation",
        "model": _string(model),
        "input": _normalized_content_input(contents),
    }
    system_instruction = _field(config, "system_instruction")
    if system_instruction is not None:
        fields["system_instructions"] = _native(system_instruction)
    for field_name in (
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "presence_penalty",
        "frequency_penalty",
    ):
        value = _number(_field(config, field_name))
        if value is not None:
            fields[field_name] = value
    max_output_tokens = _number(_field(config, "max_output_tokens"))
    if max_output_tokens is not None:
        fields["max_tokens"] = int(max_output_tokens)
    stop_sequences = _stop_sequences(_field(config, "stop_sequences"))
    if stop_sequences is not None:
        fields["stop_sequences"] = stop_sequences
    output_type = _output_type(config)
    if output_type is not None:
        fields["output_type"] = output_type
    attrs = {**_request_attributes(config), **_prompt_attributes(contents)}
    if attrs:
        fields["attributes"] = attrs
    return f"chat {model_name}", fields


def _generate_usage(raw: Any, attrs: dict[str, Any]) -> dict[str, int | float] | None:
    tool_use = _number(_field(raw, "tool_use_prompt_token_count"))
    if tool_use is not None:
        attrs["google_genai.usage.tool_use_prompt_tokens"] = int(tool_use)
    fields: dict[str, int | float | None] = {
        "input_tokens": _number(_field(raw, "prompt_token_count")),
        "output_tokens": _number(_field(raw, "candidates_token_count")),
        "total_tokens": _number(_field(raw, "total_token_count")),
        "cache_read_input_tokens": _number(_field(raw, "cached_content_token_count")),
        "reasoning_output_tokens": _number(_field(raw, "thoughts_token_count")),
    }
    for detail_field, suffix in (
        ("prompt_tokens_details", "input_tokens"),
        ("candidates_tokens_details", "output_tokens"),
        ("cache_tokens_details", "cache_read_input_tokens"),
    ):
        for detail in _sequence_items(_field(raw, detail_field)):
            modality = (_enum_value(_field(detail, "modality")) or "").lower()
            count = _number(_field(detail, "token_count"))
            if modality in {"text", "image", "audio"} and count is not None:
                key = f"{modality}_{suffix}"
                fields[key] = (fields.get(key) or 0) + count
    return _usage(fields)


def _media_request_fields(output_type: str | None) -> RequestMapper:
    def mapper(model: Any, contents: Any, config: Any) -> tuple[str, dict[str, Any]]:
        fields: dict[str, Any] = {
            "type": "generation",
            "model": _string(model),
            "input": contents,
            "output_type": output_type,
            "attributes": {"gen_ai.operation.name": "generate_content"},
        }
        return f"generate_content {_string(model) or 'unknown'}", fields

    return mapper


# google.rpc.Code names by number. The error of a long-running operation is a google.rpc.Status,
# which carries only the number, such as 8 for RESOURCE_EXHAUSTED.
_RPC_CODE_NAMES = (
    "OK",
    "CANCELLED",
    "UNKNOWN",
    "INVALID_ARGUMENT",
    "DEADLINE_EXCEEDED",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "ABORTED",
    "OUT_OF_RANGE",
    "UNIMPLEMENTED",
    "INTERNAL",
    "UNAVAILABLE",
    "DATA_LOSS",
    "UNAUTHENTICATED",
)


def _operation_error(status: Any) -> Exception:
    # The core SDK records the code name in error.type, else "operation.failed", because a plain
    # Exception names no cause; see _error_type in telemetry_dev/_spans.py.
    code = _field(status, "code")
    error = Exception(_string(_field(status, "message")) or "video operation failed")
    vars(error).update(
        code=_RPC_CODE_NAMES[code]
        if isinstance(code, int) and not isinstance(code, bool) and 0 <= code < len(_RPC_CODE_NAMES)
        else None,
        type="operation.failed",
    )
    return error


def _media_response_fields(response: Any, output_type: str | None = None) -> dict[str, Any]:
    operation_name = _string(_field(response, "name"))
    operation_error = _field(response, "error")
    fields: dict[str, Any] = {
        "response_id": _string(_field(response, "id")) or operation_name,
        "error": _operation_error(operation_error) if operation_error else None,
    }
    attrs: dict[str, Any] = {}
    done = _field(response, "done")
    if operation_name:
        attrs["google_genai.response.operation_name"] = operation_name
    if isinstance(done, bool):
        attrs["google_genai.response.operation_done"] = done
    if output_type:
        payload = _field(response, "response") or _field(response, "result") or response
        items = _sequence_items(_field(payload, f"generated_{output_type}s"))
        attrs[f"google_genai.response.{output_type}_count"] = len(items)
        uris = [
            uri
            for item in items
            if (uri := _string(_field(_field(item, output_type), "gcs_uri")))
            or (uri := _string(_field(_field(item, output_type), "uri")))
        ]
        if uris:
            fields["output"] = [{"type": output_type, "uri": uri} for uri in uris]
    if attrs:
        fields["attributes"] = attrs
    return fields


class _VideoOperationTracker:
    def __init__(self, scoped: bool = False) -> None:
        self._scoped = scoped
        self._pending: OrderedDict[tuple[object, str], tuple[str, Callable[..., None]]] = (
            OrderedDict()
        )
        # The lock of each process, by process ID. A fork can copy the lock while another thread
        # holds it, and no thread of the child can release the copy. Not a fork hook:
        # os.register_at_fork keeps each hook for good, and each wrapped client has a tracker.
        # Not the lock helper of telemetry-dev: the oldest version this package supports lacks it.
        self._locks = {os.getpid(): threading.Lock()}
        self._closed = False
        self._closed_scopes: WeakKeyDictionary[object, set[str]] = WeakKeyDictionary()

    def _lock(self) -> threading.Lock:
        pid = os.getpid()
        lock = self._locks.get(pid)
        if lock is None:
            # setdefault, so that threads that get here at the same time share one lock.
            lock = self._locks.setdefault(pid, threading.Lock())
            for other in list(self._locks):
                if other != pid:
                    self._locks.pop(other, None)
        return lock

    def _scope(self, resource: Any) -> object:
        return _field(resource, "_api_client") if self._scoped else self

    def add(self, resource: Any, name: str, transport: str, end: Callable[..., None]) -> None:
        evicted: Callable[..., None] | None = None
        closed_error: RuntimeError | None = None
        scope = self._scope(resource)
        with self._lock():
            if self._closed:
                closed_error = RuntimeError(
                    "Google GenAI instrumentation removed during video operation"
                )
            elif transport in self._closed_scopes.get(scope, set()):
                closed_error = RuntimeError("Google GenAI client closed during video operation")
            else:
                key = (scope, name)
                previous = self._pending.pop(key, None)
                self._pending[key] = (transport, end)
                if previous is not None:
                    _, evicted = previous
                elif len(self._pending) > _MAX_PENDING_VIDEO_OPERATIONS:
                    _, (_, evicted) = self._pending.popitem(last=False)
        if closed_error is not None:
            end(error=closed_error)
        if evicted is not None:
            evicted(error=RuntimeError("video operation tracking capacity exceeded"))

    def take(self, resource: Any, name: str) -> Callable[..., None] | None:
        with self._lock():
            pending = self._pending.pop((self._scope(resource), name), None)
        return pending[1] if pending is not None else None

    def close_scope(self, resource: Any, transport: str) -> None:
        scope = self._scope(resource)
        with self._lock():
            self._closed_scopes.setdefault(scope, set()).add(transport)
            pending: list[Callable[..., None]] = []
            for key, (pending_transport, end) in list(self._pending.items()):
                if key[0] is scope and pending_transport == transport:
                    self._pending.pop(key, None)
                    pending.append(end)
        for end in pending:
            end(error=RuntimeError("Google GenAI client closed during video operation"))

    def close(self) -> None:
        with self._lock():
            if self._closed:
                return
            self._closed = True
            pending = [end for _, end in self._pending.values()]
            self._pending.clear()
        for end in pending:
            end(error=RuntimeError("Google GenAI instrumentation removed during video operation"))


_global_video_tracker: _VideoOperationTracker | None = None


def _video_operation_state(operation: Any) -> tuple[str | None, bool | None]:
    try:
        name = _string(_field(operation, "name"))
        done = _field(operation, "done")
        return name, done if isinstance(done, bool) else None
    except Exception:
        return None, None


def _content_output(content: Any) -> dict[str, Any] | None:
    if content is None:
        return None
    parts = _sequence_items(_field(content, "parts"))
    if not parts:
        return None
    role = _string(_field(content, "role")) or "model"
    return {"role": role, "parts": [_native(part) for part in parts]}


def _candidate_index(candidate: Any, fallback: int) -> int:
    index = _number(_field(candidate, "index"))
    return int(index) if index is not None else fallback


# Response metadata is written as raw attributes, which skip capture_output and the mask. Without
# raw output capture only these fields are kept; segment text, retrieved document text, titles,
# URIs, search queries, the search widget and block reason messages are output content. Keep in
# sync with TypeScript.
_GROUNDING_STRUCTURE: Any = {
    "groundingChunks": [{"web": {}, "retrievedContext": {}, "maps": {}, "image": {}}],
    "groundingSupports": [
        {
            "segment": {"startIndex": "number", "endIndex": "number", "partIndex": "number"},
            "groundingChunkIndices": ["number"],
            "confidenceScores": ["number"],
        }
    ],
    "retrievalMetadata": {"googleSearchDynamicRetrievalScore": "number"},
}
_URL_RETRIEVAL_STATUSES = frozenset(
    {
        "URL_RETRIEVAL_STATUS_UNSPECIFIED",
        "URL_RETRIEVAL_STATUS_SUCCESS",
        "URL_RETRIEVAL_STATUS_ERROR",
        "URL_RETRIEVAL_STATUS_PAYWALL",
        "URL_RETRIEVAL_STATUS_UNSAFE",
    }
)
_URL_CONTEXT_STRUCTURE: Any = {"urlMetadata": [{"urlRetrievalStatus": _URL_RETRIEVAL_STATUSES}]}
# Harm categories gain values often, so enum fields keep any identifier-shaped value.
_SAFETY_RATINGS_STRUCTURE: Any = [
    {
        "category": "enum",
        "probability": "enum",
        "probabilityScore": "number",
        "severity": "enum",
        "severityScore": "number",
        "blocked": "boolean",
        "overwrittenThreshold": "enum",
    }
]
_ENUM_VALUE = re.compile(r"[A-Z][A-Z0-9_]{0,127}")


# A shape is "number", "boolean", "enum" (an identifier-shaped string), a frozenset of allowed
# strings, a one-item list, or a dict of listed keys.
def _project_structure(value: Any, shape: Any) -> Any:
    if shape == "number":
        return _number(value)
    if shape == "boolean":
        return value if isinstance(value, bool) else None
    if shape == "enum":
        return value if isinstance(value, str) and _ENUM_VALUE.fullmatch(value) else None
    if isinstance(shape, frozenset):
        return value if isinstance(value, str) and value in shape else None
    if isinstance(shape, list):
        return (
            [_project_structure(item, shape[0]) for item in value]
            if isinstance(value, list)
            else None
        )
    if not isinstance(value, dict):
        return None
    projected: dict[str, Any] = {}
    for key, nested in shape.items():
        field = _project_structure(value.get(key), nested)
        if field is not None:
            projected[key] = field
    return projected


def _metadata(value: Any, shape: Any, metadata_content: bool) -> Any:
    native = _native(value)
    return native if metadata_content else _project_structure(native, shape)


def _metadata_attr(value: Any, shape: Any, metadata_content: bool) -> str | None:
    projected = _metadata(value, shape, metadata_content)
    return None if projected is None else _json_attr(projected)


# metadata_content keeps response metadata whole instead of its structure.
def _record_candidate_metadata(
    candidate: Any,
    index: int,
    attrs: dict[str, Any],
    metadata_content: bool,
    accept: Callable[[str, str], bool] | None = None,
) -> None:
    ratings = _field(candidate, "safety_ratings")
    if ratings:
        existing = attrs.get("google_genai.response.safety_ratings")
        entries: list[Any]
        if isinstance(existing, str):
            try:
                parsed = json.loads(existing)
                entries = parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                entries = []
        else:
            entries = []
        entry = {
            "candidateIndex": index,
            "ratings": _metadata(ratings, _SAFETY_RATINGS_STRUCTURE, metadata_content),
        }
        # A stream repeats a candidate's ratings on later chunks; the latest replaces them.
        for at, existing_entry in enumerate(entries):
            if isinstance(existing_entry, dict) and existing_entry.get("candidateIndex") == index:
                entries[at] = entry
                break
        else:
            entries.append(entry)
        encoded = _json_attr(entries)
        if encoded is not None and (
            accept is None or accept("google_genai.response.safety_ratings", encoded)
        ):
            attrs["google_genai.response.safety_ratings"] = encoded
    if index == 0:
        grounding = _field(candidate, "grounding_metadata")
        if grounding is not None:
            encoded = _metadata_attr(grounding, _GROUNDING_STRUCTURE, metadata_content)
            if encoded is not None and (
                accept is None or accept("google_genai.response.grounding_metadata", encoded)
            ):
                attrs["google_genai.response.grounding_metadata"] = encoded
        url_context = _field(candidate, "url_context_metadata")
        if url_context is not None:
            encoded = _metadata_attr(url_context, _URL_CONTEXT_STRUCTURE, metadata_content)
            if encoded is not None and (
                accept is None or accept("google_genai.response.url_context_metadata", encoded)
            ):
                attrs["google_genai.response.url_context_metadata"] = encoded


def _generate_response_fields(response: Any, metadata_content: bool = False) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    attrs: dict[str, Any] = {}
    response_model = _string(_field(response, "model_version"))
    if response_model:
        fields["response_model"] = response_model
    response_id = _string(_field(response, "response_id"))
    if response_id:
        fields["response_id"] = response_id
    candidates = _sequence_items(_field(response, "candidates"))
    finish_reasons: list[str] = []
    output: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        candidate_index = _candidate_index(candidate, index)
        finish = _enum_value(_field(candidate, "finish_reason"))
        if finish is not None:
            finish_reasons.append(finish)
        content_output = _content_output(_field(candidate, "content"))
        if content_output is not None:
            output.append(content_output)
        _record_candidate_metadata(candidate, candidate_index, attrs, metadata_content)
    if finish_reasons:
        fields["finish_reason"] = finish_reasons[0]
        if len(finish_reasons) > 1:
            attrs["gen_ai.response.finish_reasons"] = finish_reasons
    if output:
        fields["output"] = output
    usage = _generate_usage(_field(response, "usage_metadata"), attrs)
    if usage:
        fields["usage"] = usage
    feedback = _field(response, "prompt_feedback")
    block_reason = _enum_value(_field(feedback, "block_reason"))
    if block_reason:
        attrs["google_genai.response.block_reason"] = block_reason
    block_message = _string(_field(feedback, "block_reason_message"))
    if block_message and metadata_content:
        attrs["google_genai.response.block_reason_message"] = block_message
    prompt_ratings = _sequence_items(_field(feedback, "safety_ratings"))
    if prompt_ratings:
        encoded = _metadata_attr(prompt_ratings, _SAFETY_RATINGS_STRUCTURE, metadata_content)
        if encoded is not None:
            attrs["google_genai.response.prompt_safety_ratings"] = encoded
    history = _field(response, "automatic_function_calling_history")
    if history:
        native_history = _native(history)
        if native_history:
            fields["input"] = native_history
            attrs["google_genai.automatic_function_calling"] = True
    if attrs:
        fields["attributes"] = attrs
    return fields


def _embed_request_fields(model: Any, contents: Any, config: Any) -> tuple[str, dict[str, Any]]:
    model_name = _string(model) or "unknown"
    fields: dict[str, Any] = {
        "type": "embedding",
        "model": _string(model),
        "input": _native(contents),
    }
    attrs: dict[str, Any] = {}
    task_type = _string(_field(config, "task_type"))
    if task_type:
        attrs["google_genai.request.task_type"] = task_type
    output_dimensionality = _number(_field(config, "output_dimensionality"))
    if output_dimensionality is not None:
        attrs["google_genai.request.output_dimensionality"] = int(output_dimensionality)
    if attrs:
        fields["attributes"] = attrs
    return f"embeddings {model_name}", fields


def _embed_response_fields(response: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    attrs: dict[str, Any] = {}
    embeddings = _sequence_items(_field(response, "embeddings"))
    if embeddings:
        attrs["google_genai.response.embedding_count"] = len(embeddings)
        values = _field(embeddings[0], "values")
        if values is not None:
            attrs["google_genai.response.embedding_dimensions"] = len(list(values))
    total_tokens = 0
    saw_tokens = False
    for embedding in embeddings:
        token_count = _number(_field(_field(embedding, "statistics"), "token_count"))
        if token_count is not None:
            total_tokens += int(token_count)
            saw_tokens = True
    usage = _usage({"input_tokens": total_tokens if saw_tokens else None})
    if usage:
        fields["usage"] = usage
    billable = _number(_field(_field(response, "metadata"), "billable_character_count"))
    if billable is not None:
        attrs["google_genai.usage.billable_characters"] = int(billable)
    if attrs:
        fields["attributes"] = attrs
    return fields


# On Python 3.10 and 3.11, StringIO keeps up to 100,000 written strings in a list before it
# joins them, about 60 bytes each that the stream bound does not charge: 15 bytes a character
# for 4-character deltas. Deltas are joined 256 at a time, so that those waiting hold under
# about 22 KB, onto a string that is written once it has 4,096 characters, so that what is
# written costs about 1.5% more than its text. Python 3.12 dropped the list.
_DELTA_BATCH = 256
_WRITE_CHARS = 4096


class _DeltaBuffer:
    # A write takes several steps, unlike one StringIO call, so without the lock a read on
    # another thread, such as one that closes the stream, could copy a batch twice or drop it.
    # A fork copies the lock held if another thread was writing, and that thread does not run
    # in the child to release it. Every fork, also one that runs no at-fork hooks, changes the
    # process ID, so a child takes a new lock. The check is inline because it runs per delta.
    # A signal handler runs on the thread it interrupts, so one that reads the stream, such as
    # one that closes it, can read inside a write. So the lock is reentrant, and each step takes
    # the deltas and the tail out of the buffer before it joins or writes them, so that a read
    # inside the step does not write them as well; that read returns a prefix, which can leave
    # out the deltas being joined. A handler that writes inside a step is not supported. An
    # exception inside a step, such as KeyboardInterrupt from a handler, puts back the text the
    # step took unless the StringIO has it, so that a later read still has every delta.
    __slots__ = ("_buffer", "_lock", "_pending", "_pid", "_tail")

    def __init__(self) -> None:
        self._buffer = StringIO()
        self._lock = threading.RLock()
        self._pid = os.getpid()
        self._pending: list[str] = []
        self._tail = ""

    def write(self, text: str) -> None:
        pid = os.getpid()
        if self._pid != pid:
            self._lock = threading.RLock()
            self._pid = pid
        with self._lock:
            self._pending.append(text)
            if len(self._pending) >= _DELTA_BATCH:
                self._join(_WRITE_CHARS)

    def getvalue(self) -> str:
        pid = os.getpid()
        if self._pid != pid:
            self._lock = threading.RLock()
            self._pid = pid
        with self._lock:
            self._join(1)
            return self._buffer.getvalue()

    def _join(self, write_at: int) -> None:
        if not self._pending and len(self._tail) < write_at:
            return
        written = self._buffer.tell()
        pending: list[str] = []
        tail = ""
        try:
            pending, self._pending = self._pending, []
            tail, self._tail = self._tail, ""
            joined = "".join([tail, *pending])
            if len(joined) >= write_at:
                self._buffer.write(joined)
            else:
                self._tail = joined
        except BaseException:
            if self._buffer.tell() == written:
                self._pending[:0] = pending
                self._tail = tail + self._tail
            raise


class _CandidateState:
    def __init__(self) -> None:
        self.role = "model"
        self.parts: list[Any] = []
        # The text of parts[-1] while later deltas extend it: repeated concatenation copies the
        # whole text for each delta. _candidate_parts writes it back.
        self.text_fragments: _DeltaBuffer | None = None


class _StreamState:
    def __init__(
        self,
        metadata_content: bool = False,
        report_error: Callable[[BaseException], None] = lambda _cause: None,
    ) -> None:
        self.metadata_content = metadata_content
        self.report_error = report_error
        self.candidates: dict[int, _CandidateState] = {}
        self.finish_reasons: dict[int, str] = {}
        self.usage: dict[str, int | float] | None = None
        self.response_id: str | None = None
        self.response_model: str | None = None
        self.attrs: dict[str, Any] = {}
        self.committed_usage: dict[str, int | float] | None = None
        self.prior_contents: list[dict[str, Any]] = []
        self.afc_history: Any = None
        self.budget = _stream_budget()
        # The bytes charged for each value that a chunk replaces whole, by key.
        self.replaced_bytes: dict[str, int] = {}
        self.output_truncated = False
        # Set when response content outside the output is lost: metadata kept as response
        # content (metadata_content), or the AFC history. It flags the capture without cutting
        # the output or withholding it from a mask.
        self.metadata_lost = False


def _reserve_bytes(budget: telemetry_dev.CaptureBudget, total: int) -> bool:
    # Older cores have no reserve_bytes; there the measure against max_bytes stands.
    reserve = getattr(budget, "reserve_bytes", None)
    if callable(reserve):
        return bool(reserve(total))
    if total > budget.max_bytes:
        return False
    budget.bytes_used = total
    return True


def _accept_replacement(state: _StreamState, key: str, value: Any) -> bool:
    """Charges ``value`` to the stream in place of the value charged under ``key`` before: each
    chunk repeats the whole AFC history and metadata, which replace the last ones."""
    budget = state.budget
    if budget.truncated:
        return False
    measured = telemetry_dev.CaptureBudget()
    held = state.replaced_bytes.get(key, 0)
    if not measured.accept(value) or not _reserve_bytes(
        budget, budget.bytes_used - held + measured.bytes_used
    ):
        budget.truncated = True
        return False
    state.replaced_bytes[key] = measured.bytes_used
    return True


def _stream_budget() -> telemetry_dev.CaptureBudget:
    # Older cores have no for_stream and bound each budget at 64 KiB on its own.
    for_stream = getattr(telemetry_dev.CaptureBudget, "for_stream", None)
    budget = for_stream() if callable(for_stream) else telemetry_dev.CaptureBudget()
    return cast(telemetry_dev.CaptureBudget, budget)


def _ending_stream(end: Callable[..., None], state: _StreamState) -> Callable[..., None]:
    def end_stream(**fields: Any) -> None:
        try:
            end(**fields)
        finally:
            release = getattr(state.budget, "release", None)
            if callable(release):
                release()

    return end_stream


def _capture_metadata_content(handle: telemetry_dev.SpanHandle) -> bool:
    return handle.capture_output and not handle.capture_masked


def _mark_stream_capture(
    fields: dict[str, Any], state: _StreamState, *, completed: bool, mask_output: bool
) -> dict[str, Any]:
    if completed and not state.budget.truncated and not state.metadata_lost:
        return fields
    attributes = fields.get("attributes")
    fields["attributes"] = {
        **(cast(dict[str, Any], attributes) if isinstance(attributes, dict) else {}),
        _CAPTURE_TRUNCATED_ATTRIBUTE: True,
    }
    if mask_output and (not completed or state.output_truncated):
        fields.pop("output", None)
    return fields


def _append_part(state: _CandidateState, native: Any) -> None:
    parts = state.parts
    if isinstance(native, dict):
        text = native.get("text")
        if text is not None:
            thought = native.get("thought", False)
            if parts:
                previous = parts[-1]
                if isinstance(previous, dict) and previous.get("text") is not None:
                    if previous.get("thought", False) == thought:
                        if state.text_fragments is None:
                            state.text_fragments = _DeltaBuffer()
                            state.text_fragments.write(f"{previous.get('text', '')}")
                        state.text_fragments.write(f"{text}")
                        return
    _candidate_parts(state)
    state.text_fragments = None
    parts.append(native)


def _candidate_parts(state: _CandidateState) -> list[Any]:
    if state.text_fragments is not None:
        state.parts[-1]["text"] = state.text_fragments.getvalue()
    return state.parts


def _fold_turn(state: _StreamState) -> None:
    # An AFC turn ended: archive its output and fold its usage so the next
    # internal model call does not overwrite what this turn produced.
    for index in sorted(state.candidates):
        candidate_state = state.candidates[index]
        if candidate_state.parts:
            state.prior_contents.append(
                {"role": candidate_state.role, "parts": _candidate_parts(candidate_state)}
            )
    state.candidates.clear()
    state.finish_reasons.clear()
    state.committed_usage = _sum_usage(state.committed_usage, state.usage)
    state.usage = None


def _stream_span_reporter(
    handle: telemetry_dev.SpanHandle,
) -> Callable[[BaseException], None]:
    reported = False

    # One report per stream: a mapper that fails on one chunk likely fails on each one after it.
    def report(cause: BaseException) -> None:
        nonlocal reported
        if reported:
            return
        reported = True
        try:
            handle.report_error(cause)
        except Exception:
            return

    return report


def _record_chunk(chunk: Any, state: _StreamState) -> None:
    try:
        _record_chunk_inner(chunk, state)
    except Exception as exc:
        # Candidate metadata, usage, prompt feedback and the function-calling history are
        # guarded where they are recorded. Any other failure, such as one in the response ID,
        # model version or finish reason, may stop the chunk before some of its parts, or those
        # of a later candidate, are recorded. The truncated budget keeps no later part, so the
        # output stays a prefix of the stream.
        state.budget.truncated = True
        state.output_truncated = True
        state.report_error(exc)


def _record_chunk_inner(chunk: Any, state: _StreamState) -> None:
    response_id = _string(_field(chunk, "response_id"))
    if response_id:
        if state.response_id and response_id != state.response_id:
            _fold_turn(state)
        state.response_id = response_id
    response_model = _string(_field(chunk, "model_version"))
    if response_model:
        state.response_model = response_model
    for index, candidate in enumerate(_sequence_items(_field(chunk, "candidates"))):
        candidate_index = _candidate_index(candidate, index)
        candidate_state = state.candidates.get(candidate_index)
        if candidate_state is None:
            # An entry outlives the part budget so its finish reason is still exported, so
            # distinct indices are capped at the item bound; later ones are dropped.
            if len(state.candidates) >= _STREAM_CAPTURE_MAX_ITEMS:
                state.budget.truncated = True
                state.output_truncated = True
                continue
            candidate_state = state.candidates[candidate_index] = _CandidateState()
        content = _field(candidate, "content")
        role = _string(_field(content, "role"))
        if role:
            candidate_state.role = role
        for part in _sequence_items(_field(content, "parts")):
            native = _native(part)
            if state.budget.accept(native):
                _append_part(candidate_state, native)
            else:
                state.output_truncated = True
        finish = _enum_value(_field(candidate, "finish_reason"))
        if finish is not None:
            state.finish_reasons[candidate_index] = finish[:_FINISH_REASON_MAX_LENGTH]
        try:
            _record_candidate_metadata(
                candidate,
                candidate_index,
                state.attrs,
                state.metadata_content,
                lambda key, value: _accept_replacement(state, key, value),
            )
        except Exception as exc:
            _lose_metadata(state, exc)
    try:
        _record_chunk_usage(chunk, state)
    except Exception as exc:
        state.report_error(exc)
    try:
        _record_prompt_feedback(chunk, state)
    except Exception as exc:
        _lose_metadata(state, exc)
    try:
        _record_afc_history(chunk, state)
    except Exception as exc:
        # The history is the only record of the tool calls and their results, so losing it
        # flags the capture whether or not a mask is configured. It is not output, so the
        # output is not cut; the last history that mapped, if any, is kept, and a later one
        # that maps replaces it.
        state.metadata_lost = True
        state.report_error(exc)


def _lose_metadata(state: _StreamState, cause: BaseException) -> None:
    # Metadata is not output, so the output stays whole. With metadata_content the metadata is
    # response content, and its loss flags the capture as the bound does when it drops it.
    # Without it only the structure is kept, which holds no response content, so its loss is
    # reported only.
    if state.metadata_content:
        state.metadata_lost = True
    state.report_error(cause)


def _record_chunk_usage(chunk: Any, state: _StreamState) -> None:
    usage = _generate_usage(_field(chunk, "usage_metadata"), state.attrs)
    if usage:
        state.usage = usage


def _record_prompt_feedback(chunk: Any, state: _StreamState) -> None:
    feedback = _field(chunk, "prompt_feedback")
    block_reason = _enum_value(_field(feedback, "block_reason"))
    if block_reason:
        state.attrs["google_genai.response.block_reason"] = block_reason
    block_message = _string(_field(feedback, "block_reason_message"))
    if block_message and state.metadata_content:
        state.attrs["google_genai.response.block_reason_message"] = block_message
    prompt_ratings = _sequence_items(_field(feedback, "safety_ratings"))
    if prompt_ratings:
        encoded = _metadata_attr(prompt_ratings, _SAFETY_RATINGS_STRUCTURE, state.metadata_content)
        key = "google_genai.response.prompt_safety_ratings"
        if encoded is not None and _accept_replacement(state, key, encoded):
            state.attrs[key] = encoded


def _record_afc_history(chunk: Any, state: _StreamState) -> None:
    history = _field(chunk, "automatic_function_calling_history")
    if history:
        native_history = _native(history)
        if native_history and _accept_replacement(state, "afc_history", native_history):
            state.afc_history = native_history


def _stream_fields(state: _StreamState) -> dict[str, Any]:
    try:
        return _stream_fields_inner(state)
    except Exception as exc:
        # The output that the stream kept is lost.
        state.budget.truncated = True
        state.report_error(exc)
        return {}


def _stream_fields_inner(state: _StreamState) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    attrs = dict(state.attrs)
    if state.response_id:
        fields["response_id"] = state.response_id
    if state.response_model:
        fields["response_model"] = state.response_model
    output: list[dict[str, Any]] = []
    finish_reasons: list[str] = []
    for index in sorted(state.candidates):
        candidate_state = state.candidates[index]
        if candidate_state.parts:
            output.append(
                {"role": candidate_state.role, "parts": _candidate_parts(candidate_state)}
            )
        if index in state.finish_reasons:
            finish_reasons.append(state.finish_reasons[index])
    if state.afc_history:
        # AFC turns are fully represented in the history (function calls and
        # responses included), mirroring the non-streaming AFC mapping.
        fields["input"] = state.afc_history
        attrs["google_genai.automatic_function_calling"] = True
    elif state.prior_contents:
        output = [*state.prior_contents, *output]
    if finish_reasons:
        fields["finish_reason"] = finish_reasons[0]
        if len(finish_reasons) > 1:
            attrs["gen_ai.response.finish_reasons"] = finish_reasons
    if output:
        fields["output"] = output
    usage = _sum_usage(state.committed_usage, state.usage)
    if usage:
        fields["usage"] = usage
    if attrs:
        fields["attributes"] = attrs
    return fields


def _provider_for_client(client: object | None) -> str:
    if client is not None and getattr(client, "vertexai", False):
        return "gcp.vertex_ai"
    return "gcp.gemini"


def _provider_for_resource(resource: object | None) -> str:
    api_client = getattr(resource, "_api_client", None) if resource is not None else None
    if api_client is not None and getattr(api_client, "vertexai", False):
        return "gcp.vertex_ai"
    return "gcp.gemini"


def _start_generate_span(
    model: Any, contents: Any, config: Any, provider: str
) -> tuple[telemetry_dev.SpanHandle, Callable[..., None], float]:
    try:
        name, fields = _generate_request_fields(model, contents, config)
    except Exception:
        name, fields = f"chat {_string(model) or 'unknown'}", {"type": "generation"}
    handle = telemetry_dev.start_span(name, provider=provider, **_clean_fields(fields))
    return handle, _end_once(handle), time.perf_counter()


def _start_embed_span(
    model: Any, contents: Any, config: Any, provider: str
) -> tuple[telemetry_dev.SpanHandle, Callable[..., None], float]:
    try:
        name, fields = _embed_request_fields(model, contents, config)
    except Exception:
        name, fields = f"embeddings {_string(model) or 'unknown'}", {"type": "embedding"}
    handle = telemetry_dev.start_span(name, provider=provider, **_clean_fields(fields))
    return handle, _end_once(handle), time.perf_counter()


def _first_chunk_update(
    chunk: Any,
    handle: telemetry_dev.SpanHandle,
    started_at: float,
    report_error: Callable[[BaseException], None],
) -> None:
    try:
        update: dict[str, Any] = {
            "time_to_first_chunk_ms": (time.perf_counter() - started_at) * 1000,
        }
        response_id = _string(_field(chunk, "response_id"))
        if response_id:
            update["response_id"] = response_id
        response_model = _string(_field(chunk, "model_version"))
        if response_model:
            update["response_model"] = response_model
        handle.update(**_clean_fields(update))
    except Exception as exc:
        # Only the first-chunk timing and IDs are lost; the chunk is still recorded.
        report_error(exc)


def _chunk_has_output(chunk: Any) -> bool:
    for candidate in _sequence_items(_field(chunk, "candidates")):
        content = _field(candidate, "content")
        for part in _sequence_items(_field(content, "parts")):
            text = _field(part, "text")
            function_call = _field(part, "function_call") or _field(part, "functionCall")
            args = _field(function_call, "args")
            partial_args = _field(function_call, "partial_args") or _field(
                function_call, "partialArgs"
            )
            inline_data = _field(part, "inline_data") or _field(part, "inlineData")
            mime_type = _string(_field(inline_data, "mime_type")) or _string(
                _field(inline_data, "mimeType")
            )
            data = _field(inline_data, "data")
            has_partial_arg_value = any(
                isinstance(_field(partial_arg, "bool_value"), bool)
                or isinstance(_field(partial_arg, "boolValue"), bool)
                or isinstance(_field(partial_arg, "number_value"), int | float)
                or isinstance(_field(partial_arg, "numberValue"), int | float)
                or bool(
                    _string(_field(partial_arg, "string_value"))
                    or _string(_field(partial_arg, "stringValue"))
                )
                or _field(partial_arg, "null_value") == "NULL_VALUE"
                or _field(partial_arg, "nullValue") == "NULL_VALUE"
                for partial_arg in _sequence_items(partial_args)
            )
            if (
                (isinstance(text, str) and bool(text))
                or args not in (None, "", [], {})
                or has_partial_arg_value
                or (
                    mime_type is not None
                    and mime_type.startswith("audio/")
                    and isinstance(data, str | bytes)
                    and bool(data)
                )
            ):
                return True
    return False


class _ObservedStream:
    def __init__(
        self,
        inner: Iterator[Any],
        handle: telemetry_dev.SpanHandle,
        end: Callable[..., None],
        started_at: float,
        afc_usage_state: dict[str, Any] | None = None,
    ) -> None:
        self._inner = inner
        self._handle = handle
        self._started_at = started_at
        self._state = _StreamState(_capture_metadata_content(handle), _stream_span_reporter(handle))
        self._end = _ending_stream(end, self._state)
        self._saw_first = False
        self._afc_usage_state = afc_usage_state
        if afc_usage_state is not None:
            # An AFC turn that fails to map reports through the stream, once per stream.
            afc_usage_state["report_error"] = self._state.report_error
        self._completed = False
        self._mask_output_when_incomplete = handle.capture_masked

    def _fields(self) -> dict[str, Any]:
        return _mark_stream_capture(
            _fields_with_afc_usage(_stream_fields(self._state), self._afc_usage_state),
            self._state,
            completed=self._completed,
            mask_output=self._mask_output_when_incomplete,
        )

    def __iter__(self) -> Iterator[Any]:
        try:
            while True:
                try:
                    yield self.__next__()
                except StopIteration:
                    return
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                self._end(**_clean_fields(self._fields()), error=exc)
            raise
        finally:
            # A loop that breaks drops this generator, and the caller can still read the stream.
            self._end(**_clean_fields(self._fields()))

    def __next__(self) -> Any:
        return self._advance(self._inner.__next__)

    def send(self, value: Any) -> Any:
        def pull() -> Any:
            return self._inner.send(value)

        return self._advance(pull)

    def throw(self, *args: Any) -> Any:
        def pull() -> Any:
            return self._inner.throw(*args)

        return self._advance(pull)

    def _advance(self, pull: Callable[[], Any]) -> Any:
        token = _AFC_USAGE_STATE.set(self._afc_usage_state)
        try:
            chunk = pull()
            received_at = time.perf_counter()
        except StopIteration:
            self._completed = True
            self._end(**_clean_fields(self._fields()))
            raise
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                self._end(**_clean_fields(self._fields()), error=exc)
            raise
        finally:
            _AFC_USAGE_STATE.reset(token)
        try:
            if _chunk_has_output(chunk):
                self._handle.record_output_chunk(received_at * 1000)
        except Exception as exc:
            # Only the chunk's timing is lost; the chunk is still recorded.
            self._state.report_error(exc)
        if not self._saw_first:
            self._saw_first = True
            _first_chunk_update(chunk, self._handle, self._started_at, self._state.report_error)
        _record_chunk(chunk, self._state)
        return chunk

    def close(self) -> None:
        self._end(**_clean_fields(self._fields()))
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


class _ObservedAsyncStream:
    def __init__(
        self,
        inner: AsyncIterator[Any],
        handle: telemetry_dev.SpanHandle,
        end: Callable[..., None],
        started_at: float,
        afc_usage_state: dict[str, Any] | None = None,
    ) -> None:
        self._inner = inner
        self._handle = handle
        self._started_at = started_at
        self._state = _StreamState(_capture_metadata_content(handle), _stream_span_reporter(handle))
        self._end = _ending_stream(end, self._state)
        self._saw_first = False
        self._afc_usage_state = afc_usage_state
        if afc_usage_state is not None:
            # An AFC turn that fails to map reports through the stream, once per stream.
            afc_usage_state["report_error"] = self._state.report_error
        self._completed = False
        self._mask_output_when_incomplete = handle.capture_masked

    def _fields(self) -> dict[str, Any]:
        return _mark_stream_capture(
            _fields_with_afc_usage(_stream_fields(self._state), self._afc_usage_state),
            self._state,
            completed=self._completed,
            mask_output=self._mask_output_when_incomplete,
        )

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        try:
            while True:
                try:
                    yield await self.__anext__()
                except StopAsyncIteration:
                    return
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                self._end(**_clean_fields(self._fields()), error=exc)
            raise
        finally:
            # A loop that breaks drops this generator, and the caller can still read the stream.
            self._end(**_clean_fields(self._fields()))

    def __anext__(self) -> Any:
        return self._advance(self._inner.__anext__)

    def asend(self, value: Any) -> Any:
        def pull() -> Awaitable[Any]:
            return self._inner.asend(value)

        return self._advance(pull)

    def athrow(self, *args: Any) -> Any:
        def pull() -> Awaitable[Any]:
            return self._inner.athrow(*args)

        return self._advance(pull)

    async def _advance(self, pull: Callable[[], Awaitable[Any]]) -> Any:
        token = _AFC_USAGE_STATE.set(self._afc_usage_state)
        try:
            chunk = await pull()
            received_at = time.perf_counter()
        except StopAsyncIteration:
            self._completed = True
            self._end(**_clean_fields(self._fields()))
            raise
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                self._end(**_clean_fields(self._fields()), error=exc)
            raise
        finally:
            with suppress(ValueError):
                _AFC_USAGE_STATE.reset(token)
        try:
            if _chunk_has_output(chunk):
                self._handle.record_output_chunk(received_at * 1000)
        except Exception as exc:
            # Only the chunk's timing is lost; the chunk is still recorded.
            self._state.report_error(exc)
        if not self._saw_first:
            self._saw_first = True
            _first_chunk_update(chunk, self._handle, self._started_at, self._state.report_error)
        _record_chunk(chunk, self._state)
        return chunk

    async def aclose(self) -> None:
        self._end(**_clean_fields(self._fields()))
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()


def _wrap_sync_collect_generate(
    original: Callable[..., Any], _provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return _record_afc_usage(original(*args, **kwargs), _earlier_afc_usage())

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_sync_collect_stream(
    original: Callable[..., Any], _provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Iterator[Any]:
        earlier = _earlier_afc_usage()
        for chunk in original(*args, **kwargs):
            yield _record_afc_usage(chunk, earlier)

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_async_collect_generate(
    original: Callable[..., Any], _provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        return _record_afc_usage(await original(*args, **kwargs), _earlier_afc_usage())

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_async_collect_stream(
    original: Callable[..., Any], _provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        inner = await original(*args, **kwargs)

        async def observed() -> AsyncIterator[Any]:
            earlier = _earlier_afc_usage()
            async for chunk in inner:
                yield _record_afc_usage(chunk, earlier)

        return observed()

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_sync_generate(
    original: Callable[..., Any], provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        handle, end, _started_at = _start_generate_span(
            kwargs.get("model"),
            kwargs.get("contents"),
            kwargs.get("config"),
            provider_resolver(resource),
        )
        afc_state = _afc_usage_state(kwargs.get("config"))
        # The call reports once, whether an AFC turn or the response fails to map.
        report_error = _stream_span_reporter(handle)
        if afc_state is not None:
            afc_state["report_error"] = report_error
        token = _AFC_USAGE_STATE.set(afc_state)
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        finally:
            _AFC_USAGE_STATE.reset(token)
        metadata_content = _capture_metadata_content(handle)
        fields = _safe_fields(
            lambda response: _generate_response_fields(response, metadata_content),
            result,
            handle,
            report_error,
        )
        end(**_fields_with_afc_usage(fields, afc_state))
        return result

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_sync_stream(
    original: Callable[..., Any], provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        handle, end, started_at = _start_generate_span(
            kwargs.get("model"),
            kwargs.get("contents"),
            kwargs.get("config"),
            provider_resolver(resource),
        )
        afc_state = _afc_usage_state(kwargs.get("config"))
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        return _ObservedStream(result, handle, end, started_at, afc_state)

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_sync_embed(
    original: Callable[..., Any], provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        handle, end, _started_at = _start_embed_span(
            kwargs.get("model"),
            kwargs.get("contents"),
            kwargs.get("config"),
            provider_resolver(resource),
        )
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        end(**_safe_fields(_embed_response_fields, result, handle))
        return result

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_async_generate(
    original: Callable[..., Any], provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        handle, end, _started_at = _start_generate_span(
            kwargs.get("model"),
            kwargs.get("contents"),
            kwargs.get("config"),
            provider_resolver(resource),
        )
        afc_state = _afc_usage_state(kwargs.get("config"))
        # The call reports once, whether an AFC turn or the response fails to map.
        report_error = _stream_span_reporter(handle)
        if afc_state is not None:
            afc_state["report_error"] = report_error
        token = _AFC_USAGE_STATE.set(afc_state)
        try:
            result = await original(*args, **kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        finally:
            with suppress(ValueError):
                _AFC_USAGE_STATE.reset(token)
        metadata_content = _capture_metadata_content(handle)
        fields = _safe_fields(
            lambda response: _generate_response_fields(response, metadata_content),
            result,
            handle,
            report_error,
        )
        end(**_fields_with_afc_usage(fields, afc_state))
        return result

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_async_stream(
    original: Callable[..., Any], provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        handle, end, started_at = _start_generate_span(
            kwargs.get("model"),
            kwargs.get("contents"),
            kwargs.get("config"),
            provider_resolver(resource),
        )
        afc_state = _afc_usage_state(kwargs.get("config"))
        try:
            result = await original(*args, **kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        return _ObservedAsyncStream(result, handle, end, started_at, afc_state)

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_async_embed(
    original: Callable[..., Any], provider_resolver: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        handle, end, _started_at = _start_embed_span(
            kwargs.get("model"),
            kwargs.get("contents"),
            kwargs.get("config"),
            provider_resolver(resource),
        )
        try:
            result = await original(*args, **kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        end(**_safe_fields(_embed_response_fields, result, handle))
        return result

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _media_reference(value: Any) -> dict[str, str] | None:
    result: dict[str, str] = {}
    for field in ("gcs_uri", "uri", "mime_type"):
        item = _string(_field(value, field))
        if item is not None:
            result[field] = item
    return result or None


class _CaptureLimit(Exception):
    pass


def _bounded_native(
    value: Any,
    budget: telemetry_dev.CaptureBudget,
    ancestors: set[int],
    depth: int = 0,
) -> Any:
    if depth > _MAX_CAPTURE_DEPTH:
        raise _CaptureLimit
    if value is None or isinstance(value, str | bool | int | float):
        if not budget.accept(value):
            raise _CaptureLimit
        return value

    value_id = id(value)
    if value_id in ancestors:
        if not budget.accept(None):
            raise _CaptureLimit
        return None
    ancestors.add(value_id)
    try:
        source: Mapping[Any, Any] | None = None
        if isinstance(value, Mapping):
            source = cast(Mapping[Any, Any], value)
        else:
            attributes = getattr(value, "__dict__", None)
            if isinstance(attributes, Mapping):
                source = cast(Mapping[Any, Any], attributes)
        if source is not None:
            if not budget.accept({}):
                raise _CaptureLimit
            result: dict[str, Any] = {}
            for raw_key, item in source.items():
                key = str(raw_key)
                if not budget.accept(key):
                    raise _CaptureLimit
                result[key] = _bounded_native(item, budget, ancestors, depth + 1)
            return result
        if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
            if not budget.accept([]):
                raise _CaptureLimit
            return [
                _bounded_native(item, budget, ancestors, depth + 1)
                for item in cast(Sequence[Any], value)
            ]
        enum_value = getattr(value, "value", None)
        if enum_value is not None:
            return _bounded_native(enum_value, budget, ancestors, depth + 1)
        if not budget.accept(None):
            raise _CaptureLimit
        return None
    finally:
        ancestors.remove(value_id)


def _media_contents(kwargs: Mapping[str, Any]) -> tuple[Any, bool]:
    client = telemetry_dev.get_client()
    if client is None or not client.capture_input:
        return None, False
    # The core applies max_attribute_length after the mask.
    budget = telemetry_dev.CaptureBudget()
    try:
        result: dict[str, Any] = {}
        prompt = kwargs.get("prompt")
        source = kwargs.get("source")
        if not isinstance(prompt, str):
            prompt = _string(_field(source, "prompt"))
        if prompt:
            if not budget.accept(prompt):
                raise _CaptureLimit
            result["prompt"] = prompt

        media: list[dict[str, str]] = []
        for value in (
            kwargs.get("image"),
            kwargs.get("video"),
            _field(source, "image"),
            _field(source, "video"),
        ):
            reference = _media_reference(value)
            if reference is not None:
                if not budget.accept(reference):
                    raise _CaptureLimit
                media.append(reference)
        reference_images = kwargs.get("reference_images")
        if isinstance(reference_images, Sequence) and not isinstance(
            reference_images, str | bytes | bytearray
        ):
            for item in cast(Sequence[Any], reference_images):
                if budget.items_used >= budget.max_items:
                    raise _CaptureLimit
                value = _field(item, "reference_image") or _field(item, "image") or item
                reference = _media_reference(value)
                if reference is not None:
                    if not budget.accept(reference):
                        raise _CaptureLimit
                    media.append(reference)
        if media:
            result["media"] = media

        config = kwargs.get("config")
        negative_prompt = _string(_field(config, "negative_prompt"))
        if negative_prompt:
            if not budget.accept(negative_prompt):
                raise _CaptureLimit
            result["negative_prompt"] = negative_prompt
        labels = _field(config, "labels")
        if labels is not None:
            result["labels"] = _bounded_native(labels, budget, set())
        for field in ("output_gcs_uri", "pubsub_topic"):
            value = _string(_field(config, field))
            if value is not None:
                if not budget.accept(value):
                    raise _CaptureLimit
                result[field] = value
        return result or None, False
    except Exception:
        return None, True


def _wrap_sync_media(
    output_type: str | None,
    tracker: _VideoOperationTracker | None = None,
) -> Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]]:
    mapper = _media_request_fields(output_type)

    def factory(
        original: Callable[..., Any], provider_resolver: ProviderResolver
    ) -> Callable[..., Any]:
        @wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            resource = args[0] if args else None
            contents, truncated = _media_contents(kwargs)
            name, fields = mapper(kwargs.get("model"), contents, kwargs.get("config"))
            if truncated:
                fields["attributes"]["telemetry.dev.capture.truncated"] = True
            handle = telemetry_dev.start_span(
                name, provider=provider_resolver(resource), **_clean_fields(fields)
            )
            end = _end_once(handle)
            try:
                result = original(*args, **kwargs)
            except BaseException as exc:
                end(error=exc)
                raise
            operation_name, operation_done = _video_operation_state(result)
            if tracker is not None and operation_name and operation_done is not True:
                tracker.add(resource, operation_name, "sync", end)
            else:
                end(
                    **_safe_fields(
                        lambda value: _media_response_fields(value, output_type), result, handle
                    )
                )
            return result

        setattr(wrapper, _WRAPPED_ATTR, True)
        setattr(wrapper, _ORIGINAL_ATTR, original)
        return wrapper

    return factory


def _wrap_async_media(
    output_type: str | None,
    tracker: _VideoOperationTracker | None = None,
) -> Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]]:
    mapper = _media_request_fields(output_type)

    def factory(
        original: Callable[..., Any], provider_resolver: ProviderResolver
    ) -> Callable[..., Any]:
        @wraps(original)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            resource = args[0] if args else None
            contents, truncated = _media_contents(kwargs)
            name, fields = mapper(kwargs.get("model"), contents, kwargs.get("config"))
            if truncated:
                fields["attributes"]["telemetry.dev.capture.truncated"] = True
            handle = telemetry_dev.start_span(
                name, provider=provider_resolver(resource), **_clean_fields(fields)
            )
            end = _end_once(handle)
            try:
                result = await original(*args, **kwargs)
            except BaseException as exc:
                end(error=exc)
                raise
            operation_name, operation_done = _video_operation_state(result)
            if tracker is not None and operation_name and operation_done is not True:
                tracker.add(resource, operation_name, "async", end)
            else:
                end(
                    **_safe_fields(
                        lambda value: _media_response_fields(value, output_type), result, handle
                    )
                )
            return result

        setattr(wrapper, _WRAPPED_ATTR, True)
        setattr(wrapper, _ORIGINAL_ATTR, original)
        return wrapper

    return factory


def _operation_arg(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    if "operation" in kwargs:
        return kwargs["operation"]
    return args[-1] if args else None


def _wrap_sync_operation_get(
    tracker: _VideoOperationTracker,
) -> Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]]:
    def factory(
        original: Callable[..., Any], _provider_resolver: ProviderResolver
    ) -> Callable[..., Any]:
        @wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            resource = args[0] if args else None
            name, _done = _video_operation_state(_operation_arg(args, kwargs))
            try:
                result = original(*args, **kwargs)
            except errors.ClientError as exc:
                if name is not None and exc.code not in _RETRYABLE_CLIENT_ERRORS:
                    end = tracker.take(resource, name)
                    if end is not None:
                        end(error=exc)
                raise
            _result_name, result_done = _video_operation_state(result)
            if name is not None and result_done is True:
                end = tracker.take(resource, name)
                if end is not None:
                    end(
                        **_safe_fields(
                            lambda value: _media_response_fields(value, "video"), result, None
                        )
                    )
            return result

        setattr(wrapper, _WRAPPED_ATTR, True)
        setattr(wrapper, _ORIGINAL_ATTR, original)
        return wrapper

    return factory


def _wrap_async_operation_get(
    tracker: _VideoOperationTracker,
) -> Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]]:
    def factory(
        original: Callable[..., Any], _provider_resolver: ProviderResolver
    ) -> Callable[..., Any]:
        @wraps(original)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            resource = args[0] if args else None
            name, _done = _video_operation_state(_operation_arg(args, kwargs))
            try:
                result = await original(*args, **kwargs)
            except errors.ClientError as exc:
                if name is not None and exc.code not in _RETRYABLE_CLIENT_ERRORS:
                    end = tracker.take(resource, name)
                    if end is not None:
                        end(error=exc)
                raise
            _result_name, result_done = _video_operation_state(result)
            if name is not None and result_done is True:
                end = tracker.take(resource, name)
                if end is not None:
                    end(
                        **_safe_fields(
                            lambda value: _media_response_fields(value, "video"), result, None
                        )
                    )
            return result

        setattr(wrapper, _WRAPPED_ATTR, True)
        setattr(wrapper, _ORIGINAL_ATTR, original)
        return wrapper

    return factory


def _wrap_sync_client_close(
    tracker: _VideoOperationTracker, owner: object | None = None
) -> Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]]:
    def factory(
        original: Callable[..., Any], _provider_resolver: ProviderResolver
    ) -> Callable[..., Any]:
        @wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            resource = owner if owner is not None else (args[0] if args else None)
            try:
                return original(*args, **kwargs)
            finally:
                tracker.close_scope(resource, "sync")

        setattr(wrapper, _WRAPPED_ATTR, True)
        setattr(wrapper, _ORIGINAL_ATTR, original)
        return wrapper

    return factory


def _wrap_async_client_close(
    tracker: _VideoOperationTracker, owner: object | None = None
) -> Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]]:
    def factory(
        original: Callable[..., Any], _provider_resolver: ProviderResolver
    ) -> Callable[..., Any]:
        @wraps(original)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            resource = owner if owner is not None else (args[0] if args else None)
            try:
                return await original(*args, **kwargs)
            finally:
                tracker.close_scope(resource, "async")

        setattr(wrapper, _WRAPPED_ATTR, True)
        setattr(wrapper, _ORIGINAL_ATTR, original)
        return wrapper

    return factory


def _patch_instance(
    resource: object,
    method: str,
    wrapper_factory: Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]],
    provider_name: str,
) -> None:
    current = getattr(resource, method)
    if getattr(current, _WRAPPED_ATTR, False):
        if method in vars(resource):
            return
        original = getattr(current, _ORIGINAL_ATTR, None)
        if original is None:
            return
        current = original.__get__(resource, type(resource))
    wrapped = wrapper_factory(current, lambda _: provider_name)
    setattr(resource, method, wrapped)


def _patch_class(
    cls: type[Any],
    method: str,
    wrapper_factory: Callable[[Callable[..., Any], ProviderResolver], Callable[..., Any]],
) -> None:
    original = getattr(cls, method)
    if getattr(original, _WRAPPED_ATTR, False):
        return
    wrapped = wrapper_factory(original, _provider_for_resource)
    _ORIGINALS.append((cls, method, original, wrapped))
    setattr(cls, method, wrapped)


def _patch_models(
    resource: object, provider_name: str, video_tracker: _VideoOperationTracker
) -> None:
    _patch_instance(resource, "_generate_content", _wrap_sync_collect_generate, provider_name)
    _patch_instance(resource, "_generate_content_stream", _wrap_sync_collect_stream, provider_name)
    _patch_instance(resource, "generate_content", _wrap_sync_generate, provider_name)
    _patch_instance(resource, "generate_content_stream", _wrap_sync_stream, provider_name)
    _patch_instance(resource, "embed_content", _wrap_sync_embed, provider_name)
    for method, output_type in (
        ("generate_images", "image"),
        ("edit_image", "image"),
        ("upscale_image", "image"),
    ):
        if hasattr(resource, method):
            _patch_instance(resource, method, _wrap_sync_media(output_type), provider_name)
    if hasattr(resource, "generate_videos"):
        _patch_instance(
            resource, "generate_videos", _wrap_sync_media("video", video_tracker), provider_name
        )


def _patch_async_models(
    resource: object, provider_name: str, video_tracker: _VideoOperationTracker
) -> None:
    _patch_instance(resource, "_generate_content", _wrap_async_collect_generate, provider_name)
    _patch_instance(resource, "_generate_content_stream", _wrap_async_collect_stream, provider_name)
    _patch_instance(resource, "generate_content", _wrap_async_generate, provider_name)
    _patch_instance(resource, "generate_content_stream", _wrap_async_stream, provider_name)
    _patch_instance(resource, "embed_content", _wrap_async_embed, provider_name)
    for method, output_type in (
        ("generate_images", "image"),
        ("edit_image", "image"),
        ("upscale_image", "image"),
    ):
        if hasattr(resource, method):
            _patch_instance(resource, method, _wrap_async_media(output_type), provider_name)
    if hasattr(resource, "generate_videos"):
        _patch_instance(
            resource, "generate_videos", _wrap_async_media("video", video_tracker), provider_name
        )


def wrap_google_genai(client: _T) -> _T:
    if getattr(client, _WRAPPED_ATTR, False):
        return client
    provider_name = _provider_for_client(client)
    video_tracker = _VideoOperationTracker()
    models = getattr(client, "models", None)
    if models is not None:
        _patch_models(models, provider_name, video_tracker)
    aio = getattr(client, "aio", None)
    async_models = getattr(aio, "models", None) if aio is not None else None
    if async_models is not None:
        _patch_async_models(async_models, provider_name, video_tracker)
    operations = getattr(client, "operations", None)
    if operations is not None and hasattr(operations, "get"):
        _patch_instance(operations, "get", _wrap_sync_operation_get(video_tracker), provider_name)
    async_operations = getattr(aio, "operations", None) if aio is not None else None
    if async_operations is not None and hasattr(async_operations, "get"):
        _patch_instance(
            async_operations, "get", _wrap_async_operation_get(video_tracker), provider_name
        )
    if hasattr(client, "close"):
        _patch_instance(
            client, "close", _wrap_sync_client_close(video_tracker, client), provider_name
        )
    if aio is not None and hasattr(aio, "aclose"):
        _patch_instance(aio, "aclose", _wrap_async_client_close(video_tracker, aio), provider_name)
    setattr(client, _WRAPPED_ATTR, True)
    return client


def instrument_google_genai() -> None:
    global _global_video_tracker, _installed
    with _install_lock:
        if _installed:
            return
        video_tracker = _VideoOperationTracker(scoped=True)
        for method, factory in (
            ("_generate_content", _wrap_sync_collect_generate),
            ("_generate_content_stream", _wrap_sync_collect_stream),
            ("generate_content", _wrap_sync_generate),
            ("generate_content_stream", _wrap_sync_stream),
            ("embed_content", _wrap_sync_embed),
        ):
            _patch_class(Models, method, factory)
        for method, output_type in (
            ("generate_images", "image"),
            ("edit_image", "image"),
            ("upscale_image", "image"),
        ):
            if hasattr(Models, method):
                _patch_class(Models, method, _wrap_sync_media(output_type))
        if hasattr(Models, "generate_videos"):
            _patch_class(Models, "generate_videos", _wrap_sync_media("video", video_tracker))
        for method, factory in (
            ("_generate_content", _wrap_async_collect_generate),
            ("_generate_content_stream", _wrap_async_collect_stream),
            ("generate_content", _wrap_async_generate),
            ("generate_content_stream", _wrap_async_stream),
            ("embed_content", _wrap_async_embed),
        ):
            _patch_class(AsyncModels, method, factory)
        for method, output_type in (
            ("generate_images", "image"),
            ("edit_image", "image"),
            ("upscale_image", "image"),
        ):
            if hasattr(AsyncModels, method):
                _patch_class(AsyncModels, method, _wrap_async_media(output_type))
        if hasattr(AsyncModels, "generate_videos"):
            _patch_class(AsyncModels, "generate_videos", _wrap_async_media("video", video_tracker))
        _patch_class(Operations, "get", _wrap_sync_operation_get(video_tracker))
        _patch_class(AsyncOperations, "get", _wrap_async_operation_get(video_tracker))
        _patch_class(Client, "close", _wrap_sync_client_close(video_tracker))
        _patch_class(AsyncClient, "aclose", _wrap_async_client_close(video_tracker))
        _global_video_tracker = video_tracker
        _installed = True


def uninstrument_google_genai() -> None:
    global _global_video_tracker, _installed
    with _install_lock:
        video_tracker = _global_video_tracker
        _global_video_tracker = None
        while _ORIGINALS:
            cls, method, original, wrapped = _ORIGINALS.pop()
            if getattr(cls, method, None) is wrapped:
                setattr(cls, method, original)
        _installed = False
    if video_tracker is not None:
        video_tracker.close()


__all__ = [
    "__version__",
    "instrument_google_genai",
    "uninstrument_google_genai",
    "wrap_google_genai",
]
