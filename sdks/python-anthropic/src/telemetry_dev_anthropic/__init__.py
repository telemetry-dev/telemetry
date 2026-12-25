from __future__ import annotations

import importlib
import json
import os
import re
import threading
import time
import types
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from functools import wraps
from io import IOBase, StringIO
from typing import Any, Final, TypeVar, cast

import anthropic
import telemetry_dev
from anthropic._resource import AsyncAPIResource
from anthropic.resources.beta.messages import AsyncMessages as AsyncBetaMessages
from anthropic.resources.beta.messages import Messages as BetaMessages
from anthropic.resources.messages import AsyncMessages, Messages
from telemetry_dev._serialize import json_dumps

__version__ = "0.2.10"

ProviderResolver = Callable[[object | None], str]

_WRAPPED_ATTR = "_telemetry_dev_anthropic_wrapped"
_ORIGINAL_ATTR = "_telemetry_dev_anthropic_original"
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
_OMIT = object()
# Each of these issues its own request: parse() and stream() do not route through create().
_RESPONSE_METHODS = ("create", "parse")
# Bedrock and Vertex clients expose their own beta resource classes, which copy the
# first-party methods instead of subclassing, so patching BetaMessages misses them. anthropic
# 2.22 moved them to _cloud_clients and left re-exports at the old paths, which are kept for
# older versions.
_PROVIDER_BETA_MODULES = (
    (
        "anthropic._cloud_clients.bedrock._beta_messages",
        "anthropic.lib.bedrock._beta_messages",
    ),
    (
        "anthropic._cloud_clients.vertex._beta_messages",
        "anthropic.lib.vertex._beta_messages",
    ),
)


def _import_first(module_names: tuple[str, ...]) -> types.ModuleType | None:
    for module_name in module_names:
        try:
            return importlib.import_module(module_name)
        except ImportError:
            continue
    return None


def _provider_beta_classes() -> tuple[type[Any], ...]:
    classes: list[type[Any]] = []
    for module_names in _PROVIDER_BETA_MODULES:
        module = _import_first(module_names)
        if module is None:
            continue
        for name in ("Messages", "AsyncMessages"):
            cls = getattr(module, name, None)
            if isinstance(cls, type):
                classes.append(cast(type[Any], cls))
    return tuple(classes)


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, Any], value)
        return mapping.get(name)
    return getattr(value, name, None)


_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_NAMESPACE = type.__dict__["__dict__"]


def _is_storage_descriptor(descriptor: object, name: str) -> bool:
    kind = type(descriptor)
    allowed = kind is types.MemberDescriptorType or (
        name == "__dict__" and kind is types.GetSetDescriptorType
    )
    return allowed and cast(Any, descriptor).__name__ == name


def _stored(value: Any, name: str) -> Any:
    # Read instance storage through C-level slot descriptors only, so a property on a
    # hostile object never runs inside a bounded read.
    cls = type(cast(object, value))
    for klass in _TYPE_MRO.__get__(cls):
        namespace = _TYPE_NAMESPACE.__get__(klass)
        if name not in namespace:
            continue
        descriptor = namespace[name]
        if not _is_storage_descriptor(descriptor, name):
            return None
        try:
            return descriptor.__get__(value, cls)
        except (AttributeError, TypeError):
            return None
    return None


def _field_present(value: Any, name: str) -> bool:
    if isinstance(value, Mapping):
        return name in cast(Mapping[str, Any], value)
    for storage in ("__pydantic_fields_set__", "__fields_set__"):
        fields_set: object = _stored(value, storage)
        if type(fields_set) is set:
            return name in cast(set[str], fields_set)
    namespace = _stored(value, "__dict__")
    return type(namespace) is dict and name in cast(dict[str, Any], namespace)


def _sequence_items(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return list(cast(Sequence[Any], value))
    return []


def _request_iterable(value: Any) -> Any:
    # A file iterates over its lines, but the SDK reads it whole and encodes it as base64.
    if isinstance(value, str | bytes | bytearray | IOBase):
        return value
    if callable(getattr(value, "model_dump", None)):
        return value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(key): _request_iterable(item) for key, item in mapping.items()}
    if isinstance(value, Iterable):
        return [_request_iterable(item) for item in cast(Iterable[Any], value)]
    return value


def _normalize_request_params(params: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(params)
    for key in ("messages", "system", "tools"):
        if key in normalized:
            normalized[key] = _request_iterable(normalized[key])
    return normalized


def _raw_response_requested(params: Mapping[str, Any]) -> bool:
    extra_headers = params.get("extra_headers")
    if not isinstance(extra_headers, Mapping):
        return False
    headers = cast(Mapping[str, Any], extra_headers)
    return headers.get("X-Stainless-Raw-Response") in {"true", "raw", "stream"}


def _native(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(key): _native(item) for key, item in mapping.items() if item is not None}
    sequence = _sequence_items(value)
    if sequence:
        return [_native(item) for item in sequence]
    return value


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return value
    return None


_SURROGATE = re.compile("[\ud800-\udfff]")


def _encodable(value: str) -> str:
    """Match TextEncoder: surrogate pairs combine, lone surrogates become U+FFFD.

    Retained text reaches the OTLP exporter, which cannot encode a lone surrogate,
    and core truncate() raises on one once the output passes its cap.
    """
    if _SURROGATE.search(value) is None:
        return value
    return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _string(value: Any) -> str | None:
    return _encodable(value) if isinstance(value, str) else None


def _usage(fields: dict[str, int | float | None]) -> dict[str, int | float] | None:
    usage = {key: value for key, value in fields.items() if value is not None}
    return usage or None


def _merge_usage(
    current: dict[str, int | float] | None, incoming: dict[str, int | float] | None
) -> dict[str, int | float] | None:
    if incoming is None:
        return current
    merged = dict(current or {})
    merged.update(incoming)
    return merged or None


def _stop_sequences(value: Any) -> list[str] | None:
    if isinstance(value, str):
        return [value]
    strings = [item for item in _sequence_items(value) if isinstance(item, str)]
    return strings or None


def _sent_params(params: Mapping[str, Any]) -> dict[str, Any]:
    # Mirrors the SDK: extra_body overrides kwargs (anthropic 1.x accepts sampling parameters
    # only there), a NotGiven override is ignored, and Omit or NotGiven leaves a field unsent.
    sent = dict(params)
    extra_body = params.get("extra_body")
    if isinstance(extra_body, Mapping):
        overrides = cast(Mapping[str, Any], extra_body)
        sent.update(
            (key, value)
            for key, value in overrides.items()
            if not isinstance(value, anthropic.NotGiven)
        )
    return {
        key: value
        for key, value in sent.items()
        if not isinstance(value, (anthropic.NotGiven, anthropic.Omit))
    }


def _tool_definitions(value: Any) -> Any:
    # anthropic 1.x beta methods send a tool object's to_dict() in place of the object.
    tools = _sequence_items(value)
    if not tools:
        return _native(value)
    return [
        _native(tool.to_dict()) if callable(getattr(tool, "to_dict", None)) else _native(tool)
        for tool in tools
    ]


def _offered_tools(tools: Any) -> dict[str, str] | None:
    """Each request tool as ``gen_ai.tool.definitions``: its type and name, and with input capture
    on a custom tool's description and input schema as ``parameters``. Names are recorded
    regardless of capture flags, as on tool spans. The core SDK also strips the description and
    schema with capture off; this check keeps them out with a core older than that rule."""
    client = telemetry_dev.get_client()
    content = client is not None and client.capture_input
    definitions: list[dict[str, Any]] = []
    for tool in _sequence_items(tools):
        if not isinstance(tool, Mapping):
            continue
        fields = cast(Mapping[str, Any], tool)
        name = _string(fields.get("name"))
        kind = _string(fields.get("type"))
        if name is None:
            continue
        if kind not in (None, "custom"):
            definitions.append({"type": kind, "name": name})
            continue
        definition: dict[str, Any] = {"type": "function", "name": name}
        if content:
            description = _string(fields.get("description"))
            if description is not None:
                definition["description"] = description
            if "input_schema" in fields:
                definition["parameters"] = _native(fields["input_schema"])
        definitions.append(definition)
    return {"gen_ai.tool.definitions": _tools_json(definitions)} if definitions else None


def _add_prompt(fields: Mapping[str, Any], messages: object) -> dict[str, Any]:
    """``fields`` plus the prompt tag of ``messages``, the list that the app passed: the copy that
    ``_normalize_request_params`` makes has no tag. Call it where the span starts, so that a
    ``with_prompt`` scope there wins."""
    # Older cores have no prompt_attributes_for and record a prompt only inside with_prompt.
    read = getattr(telemetry_dev, "prompt_attributes_for", None)
    prompt = cast("dict[str, Any]", read(messages)) if callable(read) else {}
    if not prompt:
        return dict(fields)
    return {**fields, "attributes": {**(fields.get("attributes") or {}), **prompt}}


def _messages_request(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    params = _sent_params(params)
    model = _string(params.get("model"))
    input_value: Any
    tools = _tool_definitions(params.get("tools"))
    if "tools" in params or "tool_choice" in params:
        input_value = {"messages": _native(params.get("messages"))}
        tool_choice = _native(params.get("tool_choice"))
        if tools is not None:
            input_value["tools"] = tools
        if tool_choice is not None:
            input_value["tool_choice"] = tool_choice
    else:
        input_value = _native(params.get("messages"))
    return (
        f"chat {model or 'unknown'}",
        {
            "type": "generation",
            "model": model,
            "input": input_value,
            "attributes": _offered_tools(tools),
            "system_instructions": _native(params.get("system")),
            "temperature": _number(params.get("temperature")),
            "top_p": _number(params.get("top_p")),
            "top_k": _number(params.get("top_k")),
            "max_tokens": _number(params.get("max_tokens")),
            "stop_sequences": _stop_sequences(params.get("stop_sequences")),
        },
    )


def _cache_inclusive_usage(
    usage: dict[str, int | float] | None,
) -> dict[str, int | float] | None:
    # Anthropic's input_tokens leaves out cache reads and writes; span input tokens include them.
    if usage is None or "input_tokens" not in usage:
        return usage
    return {
        **usage,
        "input_tokens": usage["input_tokens"]
        + usage.get("cache_read_input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0),
    }


def _messages_usage(raw: Any) -> dict[str, int | float] | None:
    output_details = _field(raw, "output_tokens_details")
    return _usage(
        {
            "input_tokens": _number(_field(raw, "input_tokens")),
            "output_tokens": _number(_field(raw, "output_tokens")),
            "cache_read_input_tokens": _number(_field(raw, "cache_read_input_tokens")),
            "cache_creation_input_tokens": _number(_field(raw, "cache_creation_input_tokens")),
            "reasoning_output_tokens": _number(_field(output_details, "thinking_tokens")),
        }
    )


def _add_tokens(current: int | float | None, incoming: int | float | None) -> int | float | None:
    if current is None or incoming is None:
        return incoming if current is None else current
    return current + incoming


def _add_usage(
    current: dict[str, int | float] | None, incoming: dict[str, int | float] | None
) -> dict[str, int | float] | None:
    if incoming is None:
        return current
    total = dict(current or {})
    for key, value in incoming.items():
        total[key] = total.get(key, 0) + value
    return total or None


def _one_hour_cache_creation_tokens(raw: Any) -> int | float | None:
    return _number(_field(_field(raw, "cache_creation"), "ephemeral_1h_input_tokens"))


class _IterationsUsage:
    def __init__(self, truncated: bool) -> None:
        self.compaction: dict[str, int | float] | None = None
        self.advisor: dict[str, int | float] | None = None
        self.advisor_model: str | None = None
        self.compaction_one_hour_cache_creation_tokens: int | float | None = None
        self.executor_one_hour_cache_creation_tokens: int | float | None = None
        self.truncated = truncated


def _iterations_usage(usage: Any) -> _IterationsUsage | None:
    # The top-level usage fields sum the executor iterations (message and fallback_message) and
    # leave out compaction, so compaction is added from here. Like the fallback lookup, only the
    # bounded tail of usage.iterations is read.
    value = _field(usage, "iterations")
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    iterations = cast(Sequence[Any], value)
    result = _IterationsUsage(len(iterations) > _STREAM_CAPTURE_MAX_ITEMS)
    first_index = max(0, len(iterations) - _STREAM_CAPTURE_MAX_ITEMS)
    # A stream uses the executor sum in place of message_start, so the sum is kept only when every
    # executor iteration reports the one-hour split. Iterations past the bound go unseen.
    executor_split_complete = not result.truncated
    advisor_model_complete = True
    for index in range(first_index, len(iterations)):
        entry = iterations[index]
        entry_type = _string(_field(entry, "type"))
        if entry_type == "compaction":
            result.compaction = _add_usage(result.compaction, _messages_usage(entry))
            result.compaction_one_hour_cache_creation_tokens = _add_tokens(
                result.compaction_one_hour_cache_creation_tokens,
                _one_hour_cache_creation_tokens(entry),
            )
        elif entry_type == "advisor_message":
            result.advisor = _add_usage(result.advisor, _messages_usage(entry))
            model = _string(_field(entry, "model"))
            if (
                model is None
                or not model.strip()
                or (result.advisor_model is not None and model != result.advisor_model)
            ):
                advisor_model_complete = False
            result.advisor_model = model if model is not None else result.advisor_model
        elif entry_type in ("message", "fallback_message"):
            one_hour = _one_hour_cache_creation_tokens(entry)
            if one_hour is None:
                executor_split_complete = False
            result.executor_one_hour_cache_creation_tokens = _add_tokens(
                result.executor_one_hour_cache_creation_tokens, one_hour
            )
    if not executor_split_complete:
        result.executor_one_hour_cache_creation_tokens = None
    # An aggregate must not be priced at one model's rates when its identity is ambiguous.
    if not advisor_model_complete:
        result.advisor_model = None
        result.truncated = True
    return result


def _usage_attributes(
    one_hour_cache_creation: int | float | None,
    capture_incomplete: bool,
    iterations: _IterationsUsage | None,
) -> dict[str, Any] | None:
    attributes: dict[str, Any] = {}
    if iterations is not None:
        if iterations.advisor_model is not None:
            attributes["anthropic.advisor.model"] = iterations.advisor_model
        for key, value in (iterations.advisor or {}).items():
            attributes[f"anthropic.advisor.usage.{key}"] = value
    if one_hour_cache_creation is not None:
        attributes["anthropic.usage.cache_creation.ephemeral_1h_input_tokens"] = (
            one_hour_cache_creation
        )
    if capture_incomplete:
        attributes["telemetry.dev.capture.truncated"] = True
    return attributes or None


def _messages_response(response: Any) -> dict[str, Any]:
    content = _field(response, "content")
    role = _string(_field(response, "role")) or "assistant"
    usage = _field(response, "usage")
    iterations = _iterations_usage(usage)
    fields: dict[str, Any] = {
        "response_model": _string(_field(response, "model")),
        "response_id": _string(_field(response, "id")),
        "finish_reason": _string(_field(response, "stop_reason")),
        "output": [{"role": role, "content": _native(content)}] if content is not None else None,
        "usage": _cache_inclusive_usage(
            _add_usage(_messages_usage(usage), iterations.compaction if iterations else None)
        ),
    }
    attributes = _usage_attributes(
        _add_tokens(
            _one_hour_cache_creation_tokens(usage),
            iterations.compaction_one_hour_cache_creation_tokens if iterations else None,
        ),
        iterations is not None and iterations.truncated,
        iterations,
    )
    if attributes:
        fields["attributes"] = attributes
    _add_container(fields, _string(_field(_field(response, "container"), "id")))
    return fields


def _add_container(fields: dict[str, Any], container_id: str | None) -> None:
    """The Anthropic-hosted container that ran the code execution tool. Captured or not, the id is
    not content: it joins the requests that reuse one container."""
    if container_id:
        fields["attributes"] = {
            **fields.get("attributes", {}),
            "sandbox.provider": "anthropic",
            "sandbox.id": container_id,
        }


def _is_anthropic_class(client: object | None, name: str) -> bool:
    cls = getattr(anthropic, name, None)
    return isinstance(cls, type) and isinstance(client, cls)


_CLIENT_PROVIDERS = (
    ("AnthropicBedrock", "aws.bedrock"),
    ("AsyncAnthropicBedrock", "aws.bedrock"),
    ("AnthropicBedrockMantle", "aws.bedrock"),
    ("AsyncAnthropicBedrockMantle", "aws.bedrock"),
    ("AnthropicVertex", "gcp.vertex_ai"),
    ("AsyncAnthropicVertex", "gcp.vertex_ai"),
)


def _provider_for_client(client: object | None) -> str:
    for name, provider in _CLIENT_PROVIDERS:
        if _is_anthropic_class(client, name):
            return provider
    return "anthropic"


def _provider_for_resource(resource: object | None) -> str:
    return _provider_for_client(getattr(resource, "_client", None))


def _clean_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


def _end_once(handle: telemetry_dev.SpanHandle) -> Callable[..., None]:
    ended = False

    def end(**fields: Any) -> None:
        nonlocal ended
        if ended:
            return
        ended = True
        handle.end(**_clean_fields(fields))

    return end


def _stream_budget() -> telemetry_dev.CaptureBudget:
    # Older cores have no for_stream and bound each budget at 64 KiB on its own.
    for_stream = getattr(telemetry_dev.CaptureBudget, "for_stream", None)
    budget = for_stream() if callable(for_stream) else telemetry_dev.CaptureBudget()
    return cast(telemetry_dev.CaptureBudget, budget)


def _reserve_bytes(budget: telemetry_dev.CaptureBudget, total: int) -> bool:
    # Older cores have no reserve_bytes; there the caller's check against max_bytes stands.
    reserve = getattr(budget, "reserve_bytes", None)
    if callable(reserve):
        return bool(reserve(total))
    budget.bytes_used = total
    return True


def _release_budget(budget: telemetry_dev.CaptureBudget) -> None:
    release = getattr(budget, "release", None)
    if callable(release):
        release()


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


class _StreamState:
    def __init__(self, capture_output: bool = True) -> None:
        self.capture_output = capture_output
        self.message_stopped = False
        self._blocks: dict[int, dict[str, Any]] = {}
        self._tool_json: dict[int, str] = {}
        # Appended deltas wait here and are joined when the blocks are next read: adding each
        # delta to the string copies all the text before it, which is quadratic in a long
        # stream. Only the appending path reads _blocks and _tool_json directly.
        self._appended_text: dict[tuple[int, str], _DeltaBuffer] = {}
        self._appended_json: dict[int, _DeltaBuffer] = {}
        self.usage: dict[str, int | float] | None = None
        self.one_hour_cache_creation_tokens: int | float | None = None
        self.iterations: _IterationsUsage | None = None
        self.finish_reason: str | None = None
        self.response_model: str | None = None
        self.container_id: str | None = None
        self.metadata_truncated = False
        self.budget = _stream_budget()
        self.block_reservations: dict[int, tuple[int, int]] = {}
        self.unresolved_replacements: set[int] = set()
        self.unresolved_encrypted_content: set[int] = set()
        self.envelope_charged = False
        self.settled_tool_blocks: set[int] = set()

    @property
    def blocks(self) -> dict[int, dict[str, Any]]:
        self._join_appended()
        return self._blocks

    @property
    def tool_json(self) -> dict[int, str]:
        self._join_appended()
        return self._tool_json

    def _join_appended(self) -> None:
        for (index, key), parts in self._appended_text.items():
            block = self._blocks[index]
            block[key] = block[key] + parts.getvalue()
        self._appended_text.clear()
        for index, parts in self._appended_json.items():
            self._tool_json[index] = self._tool_json[index] + parts.getvalue()
        self._appended_json.clear()


# The usage iterations a stream keeps.
_STREAM_CAPTURE_MAX_ITEMS = 1000
_STREAM_CAPTURE_MAX_DEPTH = 32
_MAX_UNRESOLVED_REPLACEMENTS = _STREAM_CAPTURE_MAX_ITEMS


class _StreamCaptureLimit(Exception):
    pass


def _reserve(index: int, value: Any, state: _StreamState) -> bool:
    budget = state.budget
    before_bytes, before_items = budget.bytes_used, budget.items_used
    if not budget.accept(value):
        return False
    held_bytes, held_items = state.block_reservations.get(index, (0, 0))
    state.block_reservations[index] = (
        held_bytes + budget.bytes_used - before_bytes,
        held_items + budget.items_used - before_items,
    )
    return True


_APPENDED_DELTA_FIELDS = {
    "text_delta": "text",
    "thinking_delta": "thinking",
    "input_json_delta": "partial_json",
}


def _reserve_appended_text(index: int, value: Any, state: _StreamState) -> bool:
    budget = state.budget
    if budget.truncated:
        return False
    text = _string(value)
    if not text:
        return True
    size = telemetry_dev.CaptureBudget.json_string_bytes(text, budget.remaining_bytes)
    if size > budget.remaining_bytes:
        budget.truncated = True
        return False
    if not _reserve_bytes(budget, budget.bytes_used + size):
        budget.truncated = True
        return False
    held_bytes, held_items = state.block_reservations.get(index, (0, 0))
    state.block_reservations[index] = (held_bytes + size, held_items)
    return True


# An appended delta is charged only its text bytes, which may be none: the delta, its type
# and text fields are not charged.
_APPENDED_DELTA_ITEMS: Final = 5


def _event_items_bound(
    index: int, state: _StreamState, *, replacing: bool = False, uncharged_items: int = 0
) -> int:
    """The items an event value for block ``index`` may have and still fit in the stream.

    That is the bytes the stream may still keep, plus the bytes a replacement gives back,
    plus the items an appended delta keeps uncharged: every other item the copy keeps is
    charged at least a byte, 16 by CaptureBudget.accept and one in compact JSON. The copy
    also reads two items for each None field it drops; the SDK's appended deltas have none,
    and elsewhere each kept item's 16 bytes leave room for seven.
    """
    room = max(0, state.budget.remaining_bytes)
    if replacing:
        room += state.block_reservations.get(index, (0, 0))[0]
    return room + uncharged_items


def _bounded_native(value: Any, max_items: int) -> Any:
    """Copy an event value, or _OMIT once it passes max_items items or the depth bound, so a
    value whose len() under-reports or that never ends is read only that far."""
    remaining_items = [max_items]
    try:
        return _bounded_stream_native(value, remaining_items, 0, set())
    except _StreamCaptureLimit:
        return _OMIT


def _bounded_stream_native(
    value: Any, remaining_items: list[int], depth: int, seen: set[int]
) -> Any:
    if depth > _STREAM_CAPTURE_MAX_DEPTH or remaining_items[0] <= 0:
        raise _StreamCaptureLimit
    remaining_items[0] -= 1
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        sequence = cast(Sequence[Any], value)
        source_id = id(cast(object, value))
        if len(sequence) > remaining_items[0] or source_id in seen:
            raise _StreamCaptureLimit
        seen.add(source_id)
        try:
            return [
                _bounded_stream_native(sequence[index], remaining_items, depth + 1, seen)
                for index in range(len(sequence))
            ]
        finally:
            seen.remove(source_id)
    if isinstance(value, Mapping):
        return _bounded_stream_mappings(
            (cast(Mapping[Any, Any], value),),
            id(cast(object, value)),
            remaining_items,
            depth,
            seen,
        )
    if isinstance(value, str):
        return _encodable(value)
    namespace = _stored(value, "__dict__")
    if type(namespace) is not dict:
        return value
    extra = _stored(value, "__pydantic_extra__")
    mappings = (
        (cast(Mapping[Any, Any], extra), cast(Mapping[Any, Any], namespace))
        if type(extra) is dict
        else (cast(Mapping[Any, Any], namespace),)
    )
    return _bounded_stream_mappings(
        mappings,
        id(value),
        remaining_items,
        depth,
        seen,
        _model_fields(value),
    )


def _model_fields(value: Any) -> Mapping[str, Any]:
    # Pydantic keeps an aliased field under its Python name (`from_` for the wire key
    # `from`). Read the class's field table directly, so that no property runs.
    for klass in _TYPE_MRO.__get__(type(cast(object, value))):
        namespace = _TYPE_NAMESPACE.__get__(klass)
        fields = namespace.get("__pydantic_fields__", namespace.get("model_fields"))
        if type(fields) is dict:
            return cast(dict[str, Any], fields)
    return {}


def _bounded_stream_mappings(
    mappings: tuple[Mapping[Any, Any], ...],
    source_id: int,
    remaining_items: list[int],
    depth: int,
    seen: set[int],
    fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if sum(len(mapping) for mapping in mappings) * 2 > remaining_items[0] or source_id in seen:
        raise _StreamCaptureLimit
    seen.add(source_id)
    try:
        converted: dict[str, Any] = {}
        seen_keys: set[Any] = set()
        for mapping in mappings:
            for key, item in mapping.items():
                if remaining_items[0] < 2:
                    raise _StreamCaptureLimit
                remaining_items[0] -= 1
                if fields:
                    alias = _stored(fields.get(key), "alias")
                    if type(alias) is str:
                        key = alias
                if key in seen_keys:
                    remaining_items[0] -= 1
                    continue
                seen_keys.add(key)
                if item is not None:
                    converted[_encodable(str(key))] = _bounded_stream_native(
                        item, remaining_items, depth + 1, seen
                    )
                else:
                    remaining_items[0] -= 1
        return converted
    finally:
        seen.remove(source_id)


def _encodable_json(value: Any) -> Any:
    """Normalize the strings and keys json.loads produced from ASCII escapes."""
    if isinstance(value, str):
        return _encodable(value)
    if isinstance(value, list):
        return [_encodable_json(item) for item in cast(list[Any], value)]
    if isinstance(value, dict):
        return {
            _encodable(key): _encodable_json(item)
            for key, item in cast(dict[str, Any], value).items()
        }
    return value


def _parse_tool_input(raw: str) -> Any:
    if raw == "":
        return {}
    try:
        parsed = json.loads(raw)
        # partial_json is ASCII, so a lone surrogate can only appear once an escape decodes.
        return _encodable_json(parsed) if "\\u" in raw else parsed
    except (ValueError, RecursionError):
        return raw


def _finalize_block(index: int, block: Mapping[str, Any], state: _StreamState) -> dict[str, Any]:
    raw_input = state.tool_json.get(index)
    if raw_input is None:
        return dict(block)
    finalized = dict(block)
    if raw_input == "" and "input" in finalized:
        return finalized
    parsed_input = _parse_tool_input(raw_input)
    existing_input = finalized.get("input")
    if isinstance(existing_input, Mapping) and isinstance(parsed_input, Mapping):
        finalized["input"] = {**existing_input, **parsed_input}
    else:
        finalized["input"] = parsed_input
    return finalized


def _stream_output(state: _StreamState) -> list[dict[str, Any]] | None:
    if not state.blocks:
        return None
    return [
        {
            "role": "assistant",
            "content": [
                _finalize_block(index, block, state)
                for index, block in sorted(state.blocks.items())
            ],
        }
    ]


def _json_cost(value: Any) -> tuple[int, int] | None:
    """Compact JSON bytes and items of a retained value, or None if it does not serialize.

    The final bounded check and the settled tool input charge both measure with this, so
    they agree on whether a settled tool block fits. Items count as CaptureBudget counts
    them: each value, and each object key.
    """
    try:
        size = len(json_dumps(value).encode())
    except (TypeError, ValueError, RecursionError):
        return None
    # json_dumps rejects cycles, so the walk ends. It writes other values as one string.
    items = 0
    pending: list[Any] = [value]
    while pending:
        item = pending.pop()
        items += 1
        if isinstance(item, dict):
            mapping = cast(dict[Any, Any], item)
            items += len(mapping)
            pending.extend(mapping.values())
        elif isinstance(item, list | tuple):
            pending.extend(cast(Sequence[Any], item))
    return size, items


def _bounded_stream_output(
    blocks: list[dict[str, Any]], max_bytes: int, max_items: int
) -> tuple[list[dict[str, Any]] | None, bool]:
    kept: list[dict[str, Any]] = []
    size, items = _ENVELOPE_BYTES, _ENVELOPE_ITEMS
    if items > max_items:
        return None, True
    for block in blocks:
        cost = _json_cost(block)
        if cost is None:
            return None, True
        block_size = cost[0] + (_BLOCK_SEPARATOR_BYTES if kept else 0)
        if size + block_size > max_bytes or items + cost[1] > max_items:
            break
        size += block_size
        items += cost[1]
        kept.append(block)
    truncated = len(kept) < len(blocks)
    return ([{"role": "assistant", "content": kept}] if kept else None), truncated


def _stream_partial(
    state: _StreamState, *, mask_output_when_incomplete: bool = False
) -> dict[str, Any]:
    for tool_index in list(state.tool_json):
        _settle_tool_input(tool_index, state)
    output = _stream_output(state) if state.capture_output else None
    output_truncated = False
    if output is not None:
        output, output_truncated = _bounded_stream_output(
            output[0]["content"], state.budget.max_bytes, state.budget.max_items
        )
    output_incomplete = bool(
        state.budget.truncated
        or output_truncated
        or not state.message_stopped
        or state.unresolved_replacements
        or state.unresolved_encrypted_content
    )
    capture_incomplete = output_incomplete or state.metadata_truncated
    iterations = state.iterations
    fields: dict[str, Any] = {
        "output": None if mask_output_when_incomplete and output_incomplete else output,
        "usage": _cache_inclusive_usage(
            _add_usage(state.usage, iterations.compaction if iterations else None)
        ),
        "finish_reason": state.finish_reason,
        "response_model": state.response_model,
    }
    # Only message_start carries the one-hour split, so later turns come from the executor
    # iterations in the final usage when every one reports it.
    executor_one_hour = iterations.executor_one_hour_cache_creation_tokens if iterations else None
    one_hour = (
        state.one_hour_cache_creation_tokens if executor_one_hour is None else executor_one_hour
    )
    attributes = _usage_attributes(
        _add_tokens(
            one_hour, iterations.compaction_one_hour_cache_creation_tokens if iterations else None
        ),
        capture_incomplete or (iterations is not None and iterations.truncated),
        iterations,
    )
    if attributes:
        fields["attributes"] = attributes
    _add_container(fields, state.container_id)
    return fields


# The appending helpers write the buffers of _StreamState directly: its blocks and tool_json
# properties join the buffers, which on every delta would copy all the text before it.
def _append_string(
    index: int, target: dict[str, Any], key: str, value: Any, state: _StreamState
) -> None:
    text = _string(value)
    if text is None:
        return
    parts = state._appended_text.get((index, key))  # pyright: ignore[reportPrivateUsage]
    if parts is None:
        target[key] = _string(target.get(key)) or ""
        parts = state._appended_text[(index, key)] = _DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
    parts.write(text)


def _append_tool_json(index: int, value: Any, state: _StreamState) -> None:
    parts = state._appended_json.get(index)  # pyright: ignore[reportPrivateUsage]
    if parts is None:
        state._tool_json.setdefault(index, "")  # pyright: ignore[reportPrivateUsage]
        parts = state._appended_json[index] = _DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
    parts.write(_string(value) or "")


def _append_item(target: dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        return
    existing = target.get(key)
    if isinstance(existing, list):
        cast(list[Any], existing).append(_native(value))
        return
    items: list[Any] = (
        list(cast(Sequence[Any], existing))
        if isinstance(existing, Sequence) and not isinstance(existing, str)
        else []
    )
    items.append(_native(value))
    target[key] = items


def _record_content_block_start(event: Any, state: _StreamState) -> None:
    if not state.capture_output:
        return
    index = _field(event, "index")
    block_index = index if isinstance(index, int) else len(state.blocks)
    raw_content_block = _field(event, "content_block")
    raw_block_type = _string(_field(raw_content_block, "type"))
    content_block = _bounded_native(
        raw_content_block,
        _event_items_bound(block_index, state, replacing=raw_block_type == "compaction"),
    )
    if content_block is _OMIT:
        if raw_block_type == "compaction":
            _reject_replacement(block_index, state, recover_unseen=True)
            if _field_present(raw_content_block, "encrypted_content"):
                _mark_unresolved_encrypted_content(block_index, state)
        else:
            state.budget.truncated = True
        return
    block_type = _string(_field(content_block, "type"))
    retained_block: dict[str, Any] = (
        cast(dict[str, Any], content_block)
        if isinstance(content_block, dict)
        else {"type": block_type}
    )
    if block_type == "compaction":
        state.settled_tool_blocks.discard(block_index)
        if not _reserve_replacement(block_index, retained_block, state, recover_unseen=True):
            if _field_present(content_block, "encrypted_content"):
                _mark_unresolved_encrypted_content(block_index, state)
            _drop_stale_compaction(block_index, state)
            return
        state.blocks[block_index] = retained_block
        if _field_present(content_block, "encrypted_content"):
            state.unresolved_encrypted_content.discard(block_index)
        return
    if not _reserve(block_index, content_block, state):
        return
    state.settled_tool_blocks.discard(block_index)
    if block_type == "text":
        state.blocks[block_index] = {
            "type": "text",
            "text": _string(_field(content_block, "text")) or "",
        }
        return
    if block_type in {"tool_use", "server_tool_use", "mcp_tool_use"}:
        state.blocks[block_index] = (
            content_block if isinstance(content_block, dict) else {"type": block_type}
        )
        state.tool_json[block_index] = ""
        return
    if block_type == "thinking":
        state.blocks[block_index] = {
            "type": "thinking",
            "thinking": _string(_field(content_block, "thinking")) or "",
        }
        return
    state.blocks[block_index] = retained_block


def _default_block(delta_type: str | None) -> dict[str, Any]:
    if delta_type == "input_json_delta":
        return {"type": "tool_use"}
    if delta_type == "thinking_delta":
        return {"type": "thinking", "thinking": ""}
    if delta_type == "compaction_delta":
        return {"type": "compaction"}
    return {"type": "text", "text": ""}


def _block_for_delta(index: int, delta_type: str | None, state: _StreamState) -> dict[str, Any]:
    # Called for appended deltas, so it must not join the appended text.
    blocks = state._blocks  # pyright: ignore[reportPrivateUsage]
    if index in blocks:
        return blocks[index]
    blocks[index] = _default_block(delta_type)
    if delta_type == "input_json_delta":
        state._tool_json[index] = ""  # pyright: ignore[reportPrivateUsage]
    return blocks[index]


_REPLACEMENT_DELTAS = frozenset({"compaction_delta", "signature_delta"})


def _replaced_block(index: int, delta: Any, state: _StreamState) -> dict[str, Any] | None:
    delta_type = _string(_field(delta, "type"))
    block = dict(state.blocks.get(index) or _default_block(delta_type))
    if delta_type == "compaction_delta":
        block["content"] = _field(delta, "content")
        if _field_present(delta, "encrypted_content"):
            block["encrypted_content"] = _field(delta, "encrypted_content")
    elif _field(delta, "signature") is not None:
        block["signature"] = _field(delta, "signature")
    else:
        return None
    return block


def _release(index: int, state: _StreamState) -> None:
    held_bytes, held_items = state.block_reservations.pop(index, (0, 0))
    state.budget.bytes_used -= held_bytes
    state.budget.items_used -= held_items


def _can_reserve_replacement(index: int, state: _StreamState, recover_unseen: bool) -> bool:
    return not state.budget.truncated or (
        recover_unseen and (index in state.blocks or index in state.unresolved_replacements)
    )


def _reserve_replacement(
    index: int, block: dict[str, Any], state: _StreamState, *, recover_unseen: bool
) -> bool:
    budget = state.budget
    if not _can_reserve_replacement(index, state, recover_unseen):
        return False
    held_bytes, held_items = state.block_reservations.get(index, (0, 0))
    base_bytes = budget.bytes_used - held_bytes
    base_items = budget.items_used - held_items
    if index in state.settled_tool_blocks:
        cost = _settled_replacement_cost(index, block, state)
        if (
            cost is None
            or base_bytes + cost[0] > budget.max_bytes
            or base_items + cost[1] > budget.max_items
        ):
            _reject_replacement(index, state, recover_unseen=recover_unseen)
            return False
        measured_bytes, measured_items = cost
    else:
        raw_input = state.tool_json.get(index)
        retained = block if raw_input is None else (block, raw_input)
        candidate = telemetry_dev.CaptureBudget(budget.max_bytes, budget.max_items)
        candidate.bytes_used = base_bytes
        candidate.items_used = base_items
        if not candidate.accept(retained):
            _reject_replacement(index, state, recover_unseen=recover_unseen)
            return False
        measured_bytes = candidate.bytes_used - base_bytes
        measured_items = candidate.items_used - base_items
    if not _reserve_bytes(budget, base_bytes + measured_bytes):
        _reject_replacement(index, state, recover_unseen=recover_unseen)
        return False
    budget.items_used = base_items + measured_items
    state.block_reservations[index] = (measured_bytes, measured_items)
    state.unresolved_replacements.discard(index)
    return True


def _reject_replacement(index: int, state: _StreamState, *, recover_unseen: bool) -> None:
    if not (recover_unseen or index in state.blocks or index in state.unresolved_replacements):
        state.budget.truncated = True
    elif (
        index in state.unresolved_replacements
        or len(state.unresolved_replacements) < _MAX_UNRESOLVED_REPLACEMENTS
    ):
        state.unresolved_replacements.add(index)
    else:
        state.budget.truncated = True


def _mark_unresolved_encrypted_content(index: int, state: _StreamState) -> None:
    if (
        index not in state.unresolved_encrypted_content
        and len(state.unresolved_encrypted_content) >= _MAX_UNRESOLVED_REPLACEMENTS
    ):
        state.budget.truncated = True
    else:
        state.unresolved_encrypted_content.add(index)


def _drop_rejected_replacement(
    index: int, delta_type: str, encrypted_content_present: bool, state: _StreamState
) -> None:
    recover_unseen = delta_type == "compaction_delta"
    if _can_reserve_replacement(index, state, recover_unseen):
        _reject_replacement(index, state, recover_unseen=recover_unseen)
    if delta_type == "compaction_delta":
        if encrypted_content_present:
            _mark_unresolved_encrypted_content(index, state)
        _drop_stale_compaction(index, state)
    else:
        _drop_stale_signature(index, state)


def _drop_stale_signature(index: int, state: _StreamState) -> None:
    block = state.blocks.get(index)
    if block is None or "signature" not in block:
        return
    stripped = {key: value for key, value in block.items() if key != "signature"}
    held_bytes, held_items = state.block_reservations.get(index, (0, 0))
    base_bytes = state.budget.bytes_used - held_bytes
    base_items = state.budget.items_used - held_items
    measured: tuple[int, int] | None = None
    if index in state.settled_tool_blocks:
        cost = _settled_replacement_cost(index, stripped, state)
        if (
            cost is not None
            and base_bytes + cost[0] <= state.budget.max_bytes
            and base_items + cost[1] <= state.budget.max_items
        ):
            measured = cost
    else:
        raw_input = state.tool_json.get(index)
        retained = stripped if raw_input is None else (stripped, raw_input)
        candidate = telemetry_dev.CaptureBudget(state.budget.max_bytes, state.budget.max_items)
        candidate.bytes_used = base_bytes
        candidate.items_used = base_items
        if candidate.accept(retained):
            measured = (candidate.bytes_used - base_bytes, candidate.items_used - base_items)
    if measured is not None and _reserve_bytes(state.budget, base_bytes + measured[0]):
        state.budget.items_used = base_items + measured[1]
        state.block_reservations[index] = measured
    state.blocks[index] = stripped
    state.unresolved_replacements.add(index)


def _drop_stale_compaction(index: int, state: _StreamState) -> None:
    state.blocks.pop(index, None)
    state.tool_json.pop(index, None)
    state.settled_tool_blocks.discard(index)
    _release(index, state)


def _record_content_block_delta(event: Any, state: _StreamState) -> None:
    if not state.capture_output:
        return
    index = _field(event, "index")
    block_index = index if isinstance(index, int) else 0
    raw_delta = _field(event, "delta")
    raw_delta_type = _string(_field(raw_delta, "type"))
    replacing = raw_delta_type in _REPLACEMENT_DELTAS
    delta = _bounded_native(
        raw_delta,
        _event_items_bound(
            block_index,
            state,
            replacing=replacing,
            uncharged_items=_APPENDED_DELTA_ITEMS
            if raw_delta_type in _APPENDED_DELTA_FIELDS
            else 0,
        ),
    )
    if delta is _OMIT:
        if replacing:
            _drop_rejected_replacement(
                block_index,
                raw_delta_type,
                _field_present(raw_delta, "encrypted_content")
                or _field_present(state.blocks.get(block_index), "encrypted_content"),
                state,
            )
        else:
            state.budget.truncated = True
        return
    if isinstance(delta, dict) and _field_present(raw_delta, "encrypted_content"):
        raw_encrypted = _field(raw_delta, "encrypted_content")
        delta["encrypted_content"] = (
            _encodable(raw_encrypted) if isinstance(raw_encrypted, str) else raw_encrypted
        )
    delta_type = _string(_field(delta, "type"))
    if delta_type in _REPLACEMENT_DELTAS:
        replaced = _replaced_block(block_index, delta, state)
        if replaced is None:
            return
        if _reserve_replacement(
            block_index,
            replaced,
            state,
            recover_unseen=delta_type == "compaction_delta",
        ):
            state.blocks[block_index] = replaced
            if delta_type == "compaction_delta" and _field_present(delta, "encrypted_content"):
                state.unresolved_encrypted_content.discard(block_index)
        else:
            if delta_type == "compaction_delta" and "encrypted_content" in replaced:
                _mark_unresolved_encrypted_content(block_index, state)
                _drop_stale_compaction(block_index, state)
            elif delta_type == "compaction_delta":
                _drop_stale_compaction(block_index, state)
            else:
                _drop_stale_signature(block_index, state)
        return
    appended_field = _APPENDED_DELTA_FIELDS.get(delta_type or "")
    if appended_field is not None:
        if block_index not in state._blocks and not _reserve(  # pyright: ignore[reportPrivateUsage]
            block_index, _default_block(delta_type), state
        ):
            return
        if not _reserve_appended_text(block_index, _field(delta, appended_field), state):
            return
    elif not _reserve(block_index, delta, state):
        return
    block = _block_for_delta(block_index, delta_type, state)
    if delta_type == "input_json_delta":
        _append_tool_json(block_index, _field(delta, "partial_json"), state)
    elif delta_type == "text_delta":
        _append_string(block_index, block, "text", _field(delta, "text"), state)
    elif delta_type == "citations_delta":
        _append_item(block, "citations", _field(delta, "citation"))
    elif delta_type == "thinking_delta":
        _append_string(block_index, block, "thinking", _field(delta, "thinking"), state)


def _fallback_serving_model(usage: Any, state: _StreamState) -> str | None:
    value = _field(usage, "iterations")
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    iterations = cast(Sequence[Any], value)
    if len(iterations) > _STREAM_CAPTURE_MAX_ITEMS:
        state.metadata_truncated = True
    first_index = max(0, len(iterations) - _STREAM_CAPTURE_MAX_ITEMS)
    for index in range(len(iterations) - 1, first_index - 1, -1):
        entry = iterations[index]
        if _string(_field(entry, "type")) == "fallback_message":
            return _string(_field(entry, "model"))
    return None


def _record_one_hour_cache_creation(usage: Any, state: _StreamState) -> None:
    one_hour = _one_hour_cache_creation_tokens(usage)
    if one_hour is not None:
        state.one_hour_cache_creation_tokens = one_hour


def _record_stream_event(event: Any, state: _StreamState) -> dict[str, Any]:
    event_type = _string(_field(event, "type"))
    update: dict[str, Any] = {}
    if event_type == "message_start":
        message = _field(event, "message")
        update["response_id"] = _string(_field(message, "id"))
        update["response_model"] = _string(_field(message, "model"))
        state.container_id = _string(_field(_field(message, "container"), "id"))
        state.usage = _merge_usage(state.usage, _messages_usage(_field(message, "usage")))
        _record_one_hour_cache_creation(_field(message, "usage"), state)
        # A stream interrupted before message_delta keeps the iterations message_start reported.
        iterations = _iterations_usage(_field(message, "usage"))
        if iterations is not None:
            state.iterations = iterations
    elif event_type == "content_block_start":
        _record_content_block_start(event, state)
    elif event_type == "content_block_delta":
        _record_content_block_delta(event, state)
    elif event_type == "message_delta":
        delta = _field(event, "delta")
        state.finish_reason = _string(_field(delta, "stop_reason")) or state.finish_reason
        state.container_id = _string(_field(_field(delta, "container"), "id")) or state.container_id
        state.usage = _merge_usage(state.usage, _messages_usage(_field(event, "usage")))
        _record_one_hour_cache_creation(_field(event, "usage"), state)
        state.response_model = (
            _fallback_serving_model(_field(event, "usage"), state) or state.response_model
        )
        iterations = _iterations_usage(_field(event, "usage"))
        if iterations is not None:
            state.iterations = iterations
    elif event_type == "content_block_stop":
        stop_index = _field(event, "index")
        if isinstance(stop_index, int):
            _settle_tool_input(stop_index, state)
    elif event_type == "message_stop":
        state.message_stopped = True
    return update


_STREAM_OUTPUT_ENVELOPE: Final[list[dict[str, Any]]] = [{"role": "assistant", "content": []}]
_BLOCK_SEPARATOR_BYTES: Final = 1


_ENVELOPE_COST = _json_cost(_STREAM_OUTPUT_ENVELOPE)
assert _ENVELOPE_COST is not None
_ENVELOPE_BYTES, _ENVELOPE_ITEMS = _ENVELOPE_COST


def _settled_cost(
    index: int, block: Mapping[str, Any], state: _StreamState
) -> tuple[int, int] | None:
    """Bytes and items the final bounded check counts for a block, or None if it cannot."""
    cost = _json_cost(block)
    if cost is None:
        return None
    size, items = cost
    if any(other < index for other in state.blocks):
        size += _BLOCK_SEPARATOR_BYTES
    return size, items


def _settled_replacement_cost(
    index: int, block: Mapping[str, Any], state: _StreamState
) -> tuple[int, int] | None:
    """Settled cost plus any raw input that arrived again, charged as it was while streaming."""
    cost = _settled_cost(index, block, state)
    raw_input = state.tool_json.get(index)
    if cost is None or not raw_input:
        return cost
    return cost[0] + telemetry_dev.CaptureBudget.json_string_bytes(raw_input), cost[1]


def _settle_tool_input(index: int, state: _StreamState) -> None:
    """Recharge a finished tool input at what the final bounded check will measure.

    Fragments are charged as escaped source while they stream, but the input is parsed
    before serialization, so separators and item counts can push the finished block past
    the bound. Like the final check, the envelope is counted once per stream and the
    separator only after the first block. A settled block keeps only its finalized form,
    so the charge covers everything still held for it.
    """
    budget = state.budget
    block = state.blocks.get(index)
    if budget.truncated or block is None or state.tool_json.get(index) is None:
        return
    held_bytes, held_items = state.block_reservations.get(index, (0, 0))
    try:
        finalized = _finalize_block(index, block, state)
    except (TypeError, ValueError, RecursionError):
        budget.truncated = True
        return
    cost = _settled_cost(index, finalized, state)
    if cost is None:
        budget.truncated = True
        return
    size, items = cost
    envelope_bytes, envelope_items = (
        (0, 0) if state.envelope_charged else (_ENVELOPE_BYTES, _ENVELOPE_ITEMS)
    )
    base_bytes = budget.bytes_used - held_bytes + envelope_bytes
    base_items = budget.items_used - held_items + envelope_items
    if base_bytes + size > budget.max_bytes or base_items + items > budget.max_items:
        budget.truncated = True
        return
    if not _reserve_bytes(budget, base_bytes + size):
        budget.truncated = True
        return
    budget.items_used = base_items + items
    state.envelope_charged = True
    state.block_reservations[index] = (size, items)
    state.blocks[index] = finalized
    del state.tool_json[index]
    state.settled_tool_blocks.add(index)


def _stream_event_has_output(event: Any) -> bool:
    event_type = _string(_field(event, "type"))
    value = (
        _field(event, "delta")
        if event_type == "content_block_delta"
        else _field(event, "content_block")
    )
    if event_type not in ("content_block_start", "content_block_delta"):
        return False
    if any(
        isinstance(_field(value, key), str) and bool(_field(value, key))
        for key in ("text", "thinking", "partial_json")
    ):
        return True
    if _string(_field(value, "type")) in ("compaction", "compaction_delta"):
        return bool(_string(_field(value, "content")))
    input_value = _field(value, "input")
    return input_value not in (None, "", [], {})


def _stream_span_reporter(
    handle: telemetry_dev.SpanHandle,
) -> Callable[[BaseException], None]:
    reported = False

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


def _end_mapped_response(
    handle: telemetry_dev.SpanHandle, end: Callable[..., None], response: Any
) -> None:
    try:
        fields = _messages_response(response)
    except Exception as exc:
        _stream_span_reporter(handle)(exc)
        end(attributes={"telemetry.dev.capture.truncated": True})
        return
    end(**fields)


class _InstrumentedStream:
    def __init__(self, inner: Any, handle: telemetry_dev.SpanHandle, started_at: float) -> None:
        self._inner = inner
        self._handle = handle
        self._end = _end_once(handle)
        self._started_at = started_at
        self._mask_output_when_incomplete = handle.capture_masked
        self._state = _StreamState(handle.capture_output)
        self._report_error = _stream_span_reporter(handle)
        self._saw_first = False
        self._consume: Iterator[Any] | None = None

    def _update_first(self, update: Mapping[str, Any]) -> None:
        if self._saw_first:
            return
        self._saw_first = True
        self._handle.update(
            time_to_first_chunk_ms=(time.perf_counter() - self._started_at) * 1000,
            response_id=update.get("response_id"),
            response_model=update.get("response_model"),
        )

    def finish(self, error: BaseException | None = None) -> None:
        # The output is read before the release, which fixes the stream's bound.
        try:
            fields = _stream_partial(
                self._state, mask_output_when_incomplete=self._mask_output_when_incomplete
            )
            if error is not None:
                fields["error"] = error
            self._end(**fields)
        finally:
            _release_budget(self._state.budget)

    def _iterate(self) -> Iterator[Any]:
        try:
            while True:
                try:
                    event = next(self._inner)
                    received_at = time.perf_counter()
                except StopIteration:
                    break
                except BaseException as exc:
                    self.finish(exc)
                    raise
                try:
                    update = _record_stream_event(event, self._state)
                    has_output = _stream_event_has_output(event)
                except Exception as exc:
                    self._state.budget.truncated = True
                    self._report_error(exc)
                    update = {}
                    has_output = False
                if has_output:
                    self._handle.record_output_chunk(received_at * 1000)
                self._update_first(update)
                yield event
        finally:
            # A loop that breaks drops this generator, and the caller can still read the stream.
            self.finish()

    def __iter__(self) -> Iterator[Any]:
        return self._iterate()

    def __next__(self) -> Any:
        if self._consume is None:
            self._consume = self._iterate()
        return next(self._consume)

    def __enter__(self) -> _InstrumentedStream:
        enter = getattr(self._inner, "__enter__", None)
        if enter is not None:
            enter()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> None:
        if exc is not None:
            self.finish(exc)
        self.close()

    def close(self) -> None:
        self.finish()
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _InstrumentedAsyncStream:
    def __init__(self, inner: Any, handle: telemetry_dev.SpanHandle, started_at: float) -> None:
        self._inner = inner
        self._handle = handle
        self._end = _end_once(handle)
        self._started_at = started_at
        self._mask_output_when_incomplete = handle.capture_masked
        self._state = _StreamState(handle.capture_output)
        self._report_error = _stream_span_reporter(handle)
        self._saw_first = False
        self._consume: AsyncIterator[Any] | None = None

    def _update_first(self, update: Mapping[str, Any]) -> None:
        if self._saw_first:
            return
        self._saw_first = True
        self._handle.update(
            time_to_first_chunk_ms=(time.perf_counter() - self._started_at) * 1000,
            response_id=update.get("response_id"),
            response_model=update.get("response_model"),
        )

    def finish(self, error: BaseException | None = None) -> None:
        # The output is read before the release, which fixes the stream's bound.
        try:
            fields = _stream_partial(
                self._state, mask_output_when_incomplete=self._mask_output_when_incomplete
            )
            if error is not None:
                fields["error"] = error
            self._end(**fields)
        finally:
            _release_budget(self._state.budget)

    async def _aiterate(self) -> AsyncIterator[Any]:
        try:
            while True:
                try:
                    event = await self._inner.__anext__()
                    received_at = time.perf_counter()
                except StopAsyncIteration:
                    break
                except BaseException as exc:
                    self.finish(exc)
                    raise
                try:
                    update = _record_stream_event(event, self._state)
                    has_output = _stream_event_has_output(event)
                except Exception as exc:
                    self._state.budget.truncated = True
                    self._report_error(exc)
                    update = {}
                    has_output = False
                if has_output:
                    self._handle.record_output_chunk(received_at * 1000)
                self._update_first(update)
                yield event
        finally:
            # A loop that breaks drops this generator, and the caller can still read the stream.
            self.finish()

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._aiterate()

    async def __anext__(self) -> Any:
        if self._consume is None:
            self._consume = self._aiterate()
        return await self._consume.__anext__()

    async def __aenter__(self) -> _InstrumentedAsyncStream:
        enter = getattr(self._inner, "__aenter__", None)
        if enter is not None:
            await enter()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        if exc is not None:
            self.finish(exc)
        await self.close()

    async def close(self) -> None:
        self.finish()
        close = getattr(self._inner, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _InstrumentedMessageStreamManager:
    def __init__(
        self, inner: Any, name: str, fields: Mapping[str, Any], messages: object, provider: str
    ) -> None:
        self._inner = inner
        self._name = name
        self._fields = fields
        self._messages = messages
        self._provider = provider
        self._proxy: _InstrumentedStream | None = None

    def __enter__(self) -> Any:
        handle = telemetry_dev.start_span(
            self._name,
            provider=self._provider,
            **_clean_fields(_add_prompt(self._fields, self._messages)),
        )
        end = _end_once(handle)
        started_at = time.perf_counter()
        try:
            message_stream = self._inner.__enter__()
        except BaseException as exc:
            end(error=exc)
            raise
        raw_stream = getattr(message_stream, "_raw_stream", None)
        proxy = _InstrumentedStream(raw_stream, handle, started_at)
        message_stream._raw_stream = proxy
        self._proxy = proxy
        return message_stream

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> Any:
        if exc is not None and self._proxy is not None:
            self._proxy.finish(exc)
        result = self._inner.__exit__(exc_type, exc, tb)
        if exc is None and self._proxy is not None:
            self._proxy.finish()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _InstrumentedAsyncMessageStreamManager:
    def __init__(
        self, inner: Any, name: str, fields: Mapping[str, Any], messages: object, provider: str
    ) -> None:
        self._inner = inner
        self._name = name
        self._fields = fields
        self._messages = messages
        self._provider = provider
        self._proxy: _InstrumentedAsyncStream | None = None

    async def __aenter__(self) -> Any:
        handle = telemetry_dev.start_span(
            self._name,
            provider=self._provider,
            **_clean_fields(_add_prompt(self._fields, self._messages)),
        )
        end = _end_once(handle)
        started_at = time.perf_counter()
        try:
            message_stream = await self._inner.__aenter__()
        except BaseException as exc:
            end(error=exc)
            raise
        raw_stream = getattr(message_stream, "_raw_stream", None)
        proxy = _InstrumentedAsyncStream(raw_stream, handle, started_at)
        message_stream._raw_stream = proxy
        self._proxy = proxy
        return message_stream

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> Any:
        if exc is not None and self._proxy is not None:
            self._proxy.finish(exc)
        result = await self._inner.__aexit__(exc_type, exc, tb)
        if exc is None and self._proxy is not None:
            self._proxy.finish()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _start_span(
    params: Mapping[str, Any], messages: object, provider: str
) -> tuple[telemetry_dev.SpanHandle, Callable[..., None], float]:
    name, fields = _messages_request(params)
    fields = _add_prompt(fields, messages)
    handle = telemetry_dev.start_span(name, provider=provider, **_clean_fields(fields))
    return handle, _end_once(handle), time.perf_counter()


def _wrap_sync(original: Callable[..., Any], provider: ProviderResolver) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        call_kwargs = _normalize_request_params(kwargs)
        if _raw_response_requested(call_kwargs):
            return original(*args, **call_kwargs)
        streaming = call_kwargs.get("stream") is True
        handle, end, started_at = _start_span(
            call_kwargs, _sent_params(kwargs).get("messages"), provider(resource)
        )
        try:
            result = original(*args, **call_kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        if streaming:
            return _InstrumentedStream(result, handle, started_at)
        _end_mapped_response(handle, end, result)
        return result

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_async(original: Callable[..., Any], provider: ProviderResolver) -> Callable[..., Any]:
    @wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        call_kwargs = _normalize_request_params(kwargs)
        if _raw_response_requested(call_kwargs):
            return await original(*args, **call_kwargs)
        streaming = call_kwargs.get("stream") is True
        handle, end, started_at = _start_span(
            call_kwargs, _sent_params(kwargs).get("messages"), provider(resource)
        )
        try:
            result = await original(*args, **call_kwargs)
        except BaseException as exc:
            end(error=exc)
            raise
        if streaming:
            return _InstrumentedAsyncStream(result, handle, started_at)
        _end_mapped_response(handle, end, result)
        return result

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_stream_manager_sync(
    original: Callable[..., Any], provider: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        call_kwargs = _normalize_request_params(kwargs)
        name, fields = _messages_request(call_kwargs)
        messages = _sent_params(kwargs).get("messages")
        manager = original(*args, **call_kwargs)
        return _InstrumentedMessageStreamManager(
            manager, name, fields, messages, provider(resource)
        )

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_stream_manager_async(
    original: Callable[..., Any], provider: ProviderResolver
) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        resource = args[0] if args else None
        call_kwargs = _normalize_request_params(kwargs)
        name, fields = _messages_request(call_kwargs)
        messages = _sent_params(kwargs).get("messages")
        manager = original(*args, **call_kwargs)
        return _InstrumentedAsyncMessageStreamManager(
            manager, name, fields, messages, provider(resource)
        )

    setattr(wrapper, _WRAPPED_ATTR, True)
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _own_method(resource: object, name: str) -> bool:
    namespace = getattr(resource, "__dict__", {})
    return isinstance(namespace, Mapping) and name in namespace


def _original_method(current: Any, resource: object) -> Any:
    function = getattr(current, "__func__", current)
    original = getattr(function, _ORIGINAL_ATTR, None)
    if original is None:
        return current
    bind = getattr(original, "__get__", None)
    return bind(resource, type(resource)) if bind is not None else original


def _wrap_method(
    original: Callable[..., Any], name: str, async_resource: bool, provider: ProviderResolver
) -> Callable[..., Any]:
    if name == "stream":
        factory = _wrap_stream_manager_async if async_resource else _wrap_stream_manager_sync
    else:
        factory = _wrap_async if async_resource else _wrap_sync
    return factory(original, provider)


def _patch_instance_method(
    resource: object, name: str, async_resource: bool, provider_name: str
) -> None:
    current = getattr(resource, name, None)
    if current is None:
        return
    if getattr(current, _WRAPPED_ATTR, False) and _own_method(resource, name):
        return
    original = _original_method(current, resource)
    setattr(resource, name, _wrap_method(original, name, async_resource, lambda _: provider_name))


def _patch_class_method(cls: type[Any], name: str, async_resource: bool) -> None:
    original = getattr(cls, name, None)
    if original is None or getattr(original, _WRAPPED_ATTR, False):
        return
    wrapped = _wrap_method(original, name, async_resource, _provider_for_resource)
    _ORIGINALS.append((cls, name, original, wrapped))
    setattr(cls, name, wrapped)


def _beta_messages(client: object) -> object | None:
    return getattr(getattr(client, "beta", None), "messages", None)


def wrap_anthropic(client: _T) -> _T:
    if getattr(client, _WRAPPED_ATTR, False):
        return client
    client_any: Any = client
    provider_name = _provider_for_client(cast(object, client))
    for messages in (client_any.messages, _beta_messages(cast(object, client))):
        if messages is None:
            continue
        # Every async resource, including provider beta classes, derives from AsyncAPIResource.
        async_resource = isinstance(messages, AsyncAPIResource)
        for name in (*_RESPONSE_METHODS, "stream"):
            _patch_instance_method(messages, name, async_resource, provider_name)
    setattr(client, _WRAPPED_ATTR, True)
    return client


def instrument_anthropic() -> None:
    global _installed
    with _install_lock:
        if _installed:
            return
        classes = (Messages, AsyncMessages, BetaMessages, AsyncBetaMessages)
        for cls in (*classes, *_provider_beta_classes()):
            async_resource = issubclass(cls, AsyncAPIResource)
            for name in (*_RESPONSE_METHODS, "stream"):
                _patch_class_method(cls, name, async_resource)
        _installed = True


def uninstrument_anthropic() -> None:
    global _installed
    with _install_lock:
        while _ORIGINALS:
            cls, method, original, wrapped = _ORIGINALS.pop()
            if vars(cls).get(method, _OMIT) is wrapped:
                setattr(cls, method, original)
        _installed = False


__all__ = ["__version__", "instrument_anthropic", "uninstrument_anthropic", "wrap_anthropic"]


def _tools_json(definitions: list[dict[str, Any]]) -> str:
    """The definitions as JSON, or only their types and names when a schema cannot be
    serialized, such as one holding a cycle: the wrapper maps the request outside any catch."""
    try:
        return json_dumps(definitions)
    except (TypeError, ValueError):
        return json_dumps(
            [{key: tool[key] for key in ("type", "name") if key in tool} for tool in definitions]
        )
