from __future__ import annotations

import codecs
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from typing import Any, cast

import telemetry_dev

from ._fields import clean, error_fields, merge_fields, usage_from_converse
from ._invoke_model import claude_usage_fields, usage_number
from ._messages import normalize_content_block

# The core applies max_attribute_length after the mask.
_CAPTURE_TRUNCATED_ATTRIBUTE = "telemetry.dev.capture.truncated"


def stream_capture_budget() -> telemetry_dev.CaptureBudget:
    # Older cores have no for_stream and bound each budget at 64 KiB on its own.
    for_stream = getattr(telemetry_dev.CaptureBudget, "for_stream", None)
    budget = for_stream() if callable(for_stream) else telemetry_dev.CaptureBudget()
    return cast(telemetry_dev.CaptureBudget, budget)


def release_budget(budget: telemetry_dev.CaptureBudget) -> None:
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


def mark_capture_incomplete(fields: dict[str, Any], mask_output: bool) -> dict[str, Any]:
    marked = merge_fields(fields, {"attributes": {_CAPTURE_TRUNCATED_ATTRIBUTE: True}})
    if mask_output:
        marked.pop("output", None)
    return marked


def stream_span_reporter(handle: Any) -> Callable[[BaseException], None]:
    reported = False

    # One report per stream: a mapper that fails on one event likely fails on each one after it.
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


class StreamState:
    budget: telemetry_dev.CaptureBudget
    # feed() sets it once the output of the event is kept, so a failure after it loses only
    # metadata. A state that does not set it has every failure count as lost output.
    output_recorded = False
    # Set when kept metadata is lost: it flags the capture without cutting the output.
    metadata_lost = False
    # The stream that feeds the state sets it, for failures that feed() handles itself.
    report_error: Callable[[BaseException], None]

    def feed(self, event: Any) -> bool | None:
        raise NotImplementedError

    def finish(self, *, partial: bool) -> dict[str, Any]:
        raise NotImplementedError

    def output_truncated(self) -> bool:
        return self.budget.truncated


def _event_has_output(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    output = event.get("output") if isinstance(event.get("output"), dict) else {}
    if isinstance(output.get("text"), str) and output["text"]:
        return True
    block = (
        event.get("contentBlockDelta") if isinstance(event.get("contentBlockDelta"), dict) else {}
    )
    delta = block.get("delta") if isinstance(block.get("delta"), dict) else {}
    reasoning = (
        delta.get("reasoningContent") if isinstance(delta.get("reasoningContent"), dict) else {}
    )
    tool_use = delta.get("toolUse") if isinstance(delta.get("toolUse"), dict) else {}
    if any(
        isinstance(value, str) and bool(value)
        for value in (delta.get("text"), reasoning.get("text"), tool_use.get("input"))
    ):
        return True
    chunk = event.get("chunk") if isinstance(event.get("chunk"), dict) else {}
    raw = chunk.get("bytes")
    if isinstance(raw, bytes | bytearray):
        text = bytes(raw).decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        text = raw
    else:
        return False
    if not text:
        return False
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return True
    if isinstance(parsed, dict) and isinstance(parsed.get("delta"), dict):
        if any(
            isinstance(value, str) and bool(value)
            for value in (parsed["delta"].get("thinking"), parsed["delta"].get("partial_json"))
        ):
            return True
    return bool(_text_from_provider_chunk(parsed))


class ConverseStreamState(StreamState):
    def __init__(self) -> None:
        self.budget = stream_capture_budget()
        self.role = "assistant"
        self._blocks: dict[int, dict[str, Any]] = {}
        # Appended text waits here and is joined when the blocks are read: adding each delta
        # to the string copies all the text before it, which is quadratic in a long stream.
        self._appended: dict[tuple[int, str], _DeltaBuffer] = {}
        self.stop_reason: str | None = None
        self.usage: dict[str, int] | None = None
        self.metadata: dict[str, Any] = {}
        self.response_model: str | None = None

    @property
    def blocks(self) -> dict[int, dict[str, Any]]:
        for (index, key), parts in self._appended.items():
            block = self._blocks[index]
            block[key] = block[key] + parts.getvalue()
        self._appended.clear()
        return self._blocks

    def _append(self, index: int, block: dict[str, Any], key: str, text: str) -> None:
        parts = self._appended.get((index, key))
        if parts is None:
            block.setdefault(key, "")
            parts = self._appended[(index, key)] = _DeltaBuffer()
        parts.write(text)

    def feed(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        start = event.get("messageStart")
        if isinstance(start, dict) and isinstance(start.get("role"), str):
            self.role = start["role"]
        block_start = event.get("contentBlockStart")
        if isinstance(block_start, dict):
            index = block_start.get("contentBlockIndex")
            idx = index if isinstance(index, int) else len(self.blocks)
            start_payload = (
                block_start.get("start") if isinstance(block_start.get("start"), dict) else {}
            )
            if self.budget.accept(start_payload):
                tool_use = (
                    start_payload.get("toolUse")
                    if isinstance(start_payload.get("toolUse"), dict)
                    else None
                )
                tool_result = (
                    start_payload.get("toolResult")
                    if isinstance(start_payload.get("toolResult"), dict)
                    else None
                )
                image = (
                    start_payload.get("image")
                    if isinstance(start_payload.get("image"), dict)
                    else None
                )
                if tool_use:
                    self.blocks[idx] = {
                        "kind": "tool",
                        "id": tool_use.get("toolUseId"),
                        "name": tool_use.get("name"),
                        "input": "",
                    }
                elif tool_result:
                    self.blocks[idx] = {
                        "kind": "content",
                        "content": {
                            "toolResult": {
                                "toolUseId": tool_result.get("toolUseId"),
                                "status": tool_result.get("status"),
                                "content": [],
                            }
                        },
                    }
                elif image:
                    self.blocks[idx] = {"kind": "content", "content": {"image": image}}
                else:
                    self.blocks[idx] = {"kind": "text", "text": ""}
        delta_event = event.get("contentBlockDelta")
        if isinstance(delta_event, dict):
            index = delta_event.get("contentBlockIndex")
            idx = index if isinstance(index, int) else 0
            delta = delta_event.get("delta") if isinstance(delta_event.get("delta"), dict) else {}
            if self.budget.accept(delta):
                block = self._blocks.setdefault(idx, {"kind": "text", "text": ""})
                if isinstance(delta.get("text"), str):
                    block["kind"] = "text"
                    self._append(idx, block, "text", delta["text"])
                tool_delta = (
                    delta.get("toolUse") if isinstance(delta.get("toolUse"), dict) else None
                )
                if tool_delta and isinstance(tool_delta.get("input"), str):
                    block["kind"] = "tool"
                    self._append(idx, block, "input", tool_delta["input"])
                reasoning = (
                    delta.get("reasoningContent")
                    if isinstance(delta.get("reasoningContent"), dict)
                    else None
                )
                if reasoning:
                    block["kind"] = "reasoning"
                    text = reasoning.get("text") if isinstance(reasoning.get("text"), str) else ""
                    if not text and reasoning.get("redactedContent") is not None:
                        text = "[redacted]"
                    self._append(idx, block, "text", text)
                image = delta.get("image")
                if isinstance(image, dict):
                    content_value = block.get("content")
                    content: dict[str, Any] = (
                        content_value if isinstance(content_value, dict) else {}
                    )
                    current_value = content.get("image")
                    current: dict[str, Any] = (
                        current_value if isinstance(current_value, dict) else {}
                    )
                    block["kind"] = "content"
                    block["content"] = {"image": {**current, **image}}
                tool_result_value = delta.get("toolResult")
                tool_result: list[Any] | None = (
                    tool_result_value if isinstance(tool_result_value, list) else None
                )
                if tool_result:
                    content_value = block.get("content")
                    content = content_value if isinstance(content_value, dict) else {}
                    current_value = content.get("toolResult")
                    current = current_value if isinstance(current_value, dict) else {}
                    current_content_value = current.get("content")
                    current_content: list[Any] = (
                        current_content_value if isinstance(current_content_value, list) else []
                    )
                    current_content.extend(tool_result)
                    block["kind"] = "content"
                    block["content"] = {"toolResult": {**current, "content": current_content}}
                citation = delta.get("citation")
                if isinstance(citation, dict):
                    citations_value = block.get("citations")
                    if isinstance(citations_value, list):
                        cast(list[Any], citations_value).append(citation)
                    else:
                        block["citations"] = [citation]
        self.output_recorded = True
        stop = event.get("messageStop")
        if isinstance(stop, dict) and isinstance(stop.get("stopReason"), str):
            self.stop_reason = stop["stopReason"]
        metadata = event.get("metadata")
        if isinstance(metadata, dict):
            self.usage = usage_from_converse(metadata.get("usage")) or self.usage
            metrics = metadata.get("metrics") if isinstance(metadata.get("metrics"), dict) else {}
            trace = metadata.get("trace") if isinstance(metadata.get("trace"), dict) else {}
            router = (
                trace.get("promptRouter") if isinstance(trace.get("promptRouter"), dict) else {}
            )
            guard = trace.get("guardrail") if isinstance(trace.get("guardrail"), dict) else {}
            if isinstance(router.get("invokedModelId"), str):
                self.response_model = router["invokedModelId"]
            self.metadata.update(
                clean(
                    {
                        "server_latency_ms": metrics.get("latencyMs"),
                        "guardrail_action": guard.get("action"),
                        "guardrail_action_reason": guard.get("actionReason"),
                    }
                )
            )

    def finish(self, *, partial: bool) -> dict[str, Any]:
        parts = [self._part_for(self.blocks[index]) for index in sorted(self.blocks)]
        message = {"role": self.role, "parts": parts}
        if not partial and self.stop_reason is not None:
            message["finish_reason"] = self.stop_reason
        return clean(
            {
                "output": [message] if parts else None,
                "finish_reason": None if partial else self.stop_reason,
                "usage": self.usage,
                "response_model": self.response_model,
                "metadata": self.metadata or None,
            }
        )

    def _part_for(self, block: dict[str, Any]) -> dict[str, Any]:
        if block.get("kind") == "tool":
            raw = block.get("input") if isinstance(block.get("input"), str) else ""
            try:
                arguments: Any = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                arguments = raw
            return clean(
                {
                    "type": "tool_call",
                    "id": block.get("id"),
                    "name": block.get("name"),
                    "arguments": arguments,
                }
            )
        if block.get("kind") == "reasoning":
            return {"type": "reasoning", "content": block.get("text", "")}
        if block.get("kind") == "content" and isinstance(block.get("content"), dict):
            parts = normalize_content_block(block["content"])
            return parts[0] if parts else {}
        part = {"type": "text", "content": block.get("text", "")}
        if isinstance(block.get("citations"), list) and block["citations"]:
            part["citations"] = block["citations"]
        return part


class InvokeModelStreamState(StreamState):
    def __init__(self) -> None:
        self.budget = stream_capture_budget()
        self.chunks: list[Any] = []
        self.usage: dict[str, int] = {}
        self.final_usage: dict[str, int] = {}
        # message_start counts exclude compaction like message_delta counts; metrics may not.
        self.start_usage: dict[str, int] = {}
        self.compaction: dict[str, Any] = {}
        self.finish_reason: str | None = None

    def feed(self, event: Any) -> bool:
        if not isinstance(event, dict):
            return False
        chunk = event.get("chunk") if isinstance(event.get("chunk"), dict) else {}
        raw = chunk.get("bytes")
        if isinstance(raw, bytes | bytearray):
            text = bytes(raw).decode("utf-8")
        elif isinstance(raw, str):
            text = raw
        else:
            return False
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            # A blank chunk carries no output.
            if not text.strip():
                return False
            # The chunk's output is lost. Handled here, not raised, so the chunk-timing fallback
            # does not decode it again; the truncated budget keeps no later chunk.
            self.budget.truncated = True
            self.report_error(exc)
            return True
        if self.budget.accept(parsed):
            self.chunks.append(parsed)
        self.output_recorded = True
        if isinstance(parsed, dict):
            self._collect_anthropic_usage(parsed)
            if isinstance(parsed.get("amazon-bedrock-invocationMetrics"), dict):
                metrics = parsed["amazon-bedrock-invocationMetrics"]
                self.usage.update(
                    clean(
                        {
                            "input_tokens": metrics.get("inputTokenCount"),
                            "output_tokens": metrics.get("outputTokenCount"),
                        }
                    )
                )
            billed_units = (
                parsed.get("meta", {}).get("billed_units")
                if isinstance(parsed.get("meta"), dict)
                and isinstance(parsed.get("meta", {}).get("billed_units"), dict)
                else {}
            )
            self.finish_reason = (
                parsed.get("stop_reason")
                or parsed.get("finish_reason")
                or (
                    parsed.get("outputs", [{}])[0].get("stop_reason")
                    if isinstance(parsed.get("outputs"), list)
                    and parsed.get("outputs")
                    and isinstance(parsed.get("outputs", [None])[0], dict)
                    else None
                )
                or (
                    parsed.get("generations", [{}])[0].get("finish_reason")
                    if isinstance(parsed.get("generations"), list)
                    and parsed.get("generations")
                    and isinstance(parsed.get("generations", [None])[0], dict)
                    else None
                )
                or parsed.get("completionReason")
                or self.finish_reason
            )
            self.usage.update(
                clean(
                    {
                        "input_tokens": parsed.get("inputTextTokenCount")
                        or parsed.get("prompt_token_count")
                        or billed_units.get("input_tokens"),
                        "output_tokens": parsed.get("totalOutputTextTokenCount")
                        or parsed.get("generation_token_count")
                        or billed_units.get("output_tokens"),
                    }
                )
            )
        if isinstance(parsed, dict):
            delta = _dict(parsed.get("delta"))
            nova_delta = _dict(_dict(parsed.get("contentBlockDelta")).get("delta"))
            if any(
                isinstance(value, str) and bool(value)
                for value in (
                    delta.get("thinking"),
                    delta.get("partial_json"),
                    _dict(nova_delta.get("toolUse")).get("input"),
                )
            ):
                return True
        return bool(_text_from_provider_chunk(parsed))

    def finish(self, *, partial: bool) -> dict[str, Any]:
        del partial
        text = "".join(_text_from_provider_chunk(chunk) for chunk in self.chunks)
        usage = {**self.start_usage, **self.usage, **self.final_usage}
        for key, value in self.compaction.get("usage", {}).items():
            base_key = "output_tokens" if key == "output_tokens" else "input_tokens"
            # Invocation metrics have no documented compaction exclusion.
            if base_key in self.final_usage or base_key not in self.usage:
                usage[key] = usage.get(key, 0) + value
        tool_calls = _tool_calls_from_provider_chunks(self.chunks)
        output: Any = self.chunks
        if text or tool_calls:
            output = [
                clean(
                    {
                        "role": "assistant",
                        "parts": ([{"type": "text", "content": text}] if text else []) + tool_calls,
                        "finish_reason": self.finish_reason,
                    }
                )
            ]
        return clean(
            {
                "output": output if output else None,
                "usage": usage or None,
                "attributes": self.compaction.get("attributes"),
                "finish_reason": self.finish_reason,
            }
        )

    def _collect_anthropic_usage(self, parsed: dict[str, Any]) -> None:
        message = parsed.get("message") if isinstance(parsed.get("message"), dict) else {}
        delta = parsed.get("delta") if isinstance(parsed.get("delta"), dict) else {}
        usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
        message_usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
        self.finish_reason = delta.get("stop_reason") or self.finish_reason
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            value = usage_number(usage.get(key))
            if value is not None:
                self.final_usage[key] = value
            start_value = usage_number(message_usage.get(key))
            if start_value is not None:
                self.start_usage[key] = start_value
        # An interrupted stream keeps message_start's iterations until a cumulative delta
        # replaces them.
        if isinstance(usage.get("iterations"), list):
            self.compaction = claude_usage_fields({"iterations": usage["iterations"]})
        elif isinstance(message_usage.get("iterations"), list):
            self.compaction = claude_usage_fields({"iterations": message_usage["iterations"]})


class AgentStreamState(StreamState):
    def __init__(self, *, capture_trace: bool = False) -> None:
        self.budget = stream_capture_budget()
        self.capture_trace = capture_trace
        self.text_fragments = _DeltaBuffer()
        # AWS does not document that a chunk ends on a character boundary, so the text is
        # decoded as one stream. Bytes that are not UTF-8 still raise.
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        # Trace metadata shares the budget but does not make the text incomplete.
        self.text_rejected = False
        self.usage: dict[str, int] = {}
        self.trace_count = 0
        self.failed = False
        self.failure_code: int | None = None
        self.failure_reason: str | None = None
        self.guardrail_action: str | None = None
        self.return_control: Any = None
        self.saw_return_control = False
        self.return_control_rejected = False
        self.traces: list[Any] = []
        self.traces_cut = False
        self.metadata_bytes = 0
        self.metadata_items = 0
        # Metadata bypasses the capture flags and the mask, so trace content is filtered here,
        # and a mask that cannot see it withholds it.
        client = telemetry_dev.get_client()
        masked = client is None or client.mask is not None
        self.trace_capture = {
            "input": client is not None and client.capture_input and not masked,
            "output": client is not None and client.capture_output and not masked,
        }

    def feed(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        chunk = event.get("chunk") if isinstance(event.get("chunk"), dict) else {}
        raw = chunk.get("bytes")
        piece = self._decoder.decode(bytes(raw)) if isinstance(raw, bytes | bytearray) else raw
        if isinstance(piece, str) and piece:
            if self.budget.accept(piece):
                self.text_fragments.write(piece)
            else:
                self.text_rejected = True
        return_control = (
            event.get("returnControl") if isinstance(event.get("returnControl"), dict) else None
        )
        if return_control is not None:
            self.saw_return_control = True
            # Return control replaces the text output, so it gets its own record-sized bound
            # and survives text that already spent the stream budget; it is the decoded event
            # itself, not a copy, so it is not counted there. One that alone does not fit is
            # dropped and the capture is marked incomplete.
            if telemetry_dev.CaptureBudget().accept(return_control):
                self.return_control = return_control
            else:
                self.return_control = None
                self.return_control_rejected = True
                self.budget.truncated = True
        self.output_recorded = True
        trace = event.get("trace") if isinstance(event.get("trace"), dict) else None
        if trace:
            self.trace_count += 1
            if self.capture_trace and not self.traces_cut:
                try:
                    retained = _project_trace(trace, _TRACE_PART, self.trace_capture)
                except Exception:
                    # The trace content is lost, as a trace dropped by the bound is, but no
                    # text is, so later text is still kept.
                    self.metadata_lost = True
                    raise
                # Once one trace is dropped, later ones are too, so the kept traces are a prefix.
                if self._accept_metadata(retained):
                    self.traces.append(retained)
                else:
                    self.traces_cut = True
                    self.metadata_lost = True
            self._collect_trace(trace)

    def _accept_metadata(self, value: Any) -> bool:
        """As ``budget.accept``, for agent traces: they may use at most half of the bound's bytes
        and items, and a value that does not fit is dropped without marking the budget
        truncated, so the text that comes later still fits."""
        budget = self.budget
        if budget.truncated:
            return False
        room = min(
            budget.max_bytes - budget.bytes_used, budget.max_bytes // 2 - self.metadata_bytes
        )
        # Older cores also bound a stream budget's items.
        item_room = min(
            budget.max_items - budget.items_used, budget.max_items // 2 - self.metadata_items
        )
        if room <= 0 or item_room <= 0:
            return False
        measure = telemetry_dev.CaptureBudget(max_bytes=room, max_items=item_room)
        if not measure.accept(value):
            return False
        total = budget.bytes_used + measure.bytes_used
        # Older cores have no reserve_bytes and bound each budget on its own.
        reserve = getattr(budget, "reserve_bytes", None)
        if callable(reserve):
            if not reserve(total):
                return False
        elif total > budget.max_bytes:
            return False
        else:
            budget.bytes_used = total
        budget.items_used += measure.items_used
        self.metadata_bytes += measure.bytes_used
        self.metadata_items += measure.items_used
        return True

    def finish(self, *, partial: bool) -> dict[str, Any]:
        # A stream cut short may stop inside a character; that is already an incomplete capture.
        if not partial:
            try:
                self._decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                # The stream ended inside a character, so its last text is lost.
                self.report_error(exc)
                self.text_rejected = True
                self.budget.truncated = True
        metadata = clean(
            {
                "trace_event_count": self.trace_count or None,
                "failure": True if self.failed else None,
                "failure_code": self.failure_code,
                "failure_reason": self.failure_reason,
                "guardrail_action": self.guardrail_action,
                "return_control": True if self.saw_return_control else None,
                "agent_trace": self.traces if self.capture_trace and self.traces else None,
            }
        )
        output: Any = None
        text = self.text_fragments.getvalue()
        if self.return_control is not None:
            output = {"returnControl": self.return_control}
        elif text:
            output = [{"role": "assistant", "parts": [{"type": "text", "content": text}]}]
        return clean({"output": output, "usage": self.usage or None, "metadata": metadata or None})

    def output_truncated(self) -> bool:
        # Return control replaces the text output and is retained whole when it fits its bound.
        if self.return_control is not None:
            return False
        return self.text_rejected or self.return_control_rejected

    def _collect_trace(self, value: dict[str, Any]) -> None:
        # Summaries are read only where the API puts them, so content and unknown branches can't
        # feed them.
        trace_value = value.get("trace")
        trace = cast(dict[str, Any], trace_value) if isinstance(trace_value, dict) else {}
        for step in _MODEL_INVOCATION_STEPS:
            member = trace.get(step) if isinstance(trace.get(step), dict) else {}
            output = (
                member.get("modelInvocationOutput")
                if isinstance(member.get("modelInvocationOutput"), dict)
                else {}
            )
            metadata = output.get("metadata") if isinstance(output.get("metadata"), dict) else {}
            usage = metadata.get("usage") if isinstance(metadata.get("usage"), dict) else None
            if usage:
                self._add_usage(usage)
        failure = trace.get("failureTrace")
        if isinstance(failure, dict):
            self.failed = True
            code = failure.get("failureCode")
            if isinstance(code, int) and not isinstance(code, bool):
                self.failure_code = code
            reason = failure.get("failureReason")
            # The reason is free-form text that can quote the prompt or a tool result.
            if isinstance(reason, str) and all(self.trace_capture.values()):
                self.failure_reason = reason
        guard = trace.get("guardrailTrace")
        if isinstance(guard, dict) and isinstance(guard.get("action"), str):
            self.guardrail_action = guard["action"]

    def _add_usage(self, usage: dict[str, Any]) -> None:
        input_tokens = _int_value(usage.get("inputTokens"))
        output_tokens = _int_value(usage.get("outputTokens"))
        total_tokens = _int_value(usage.get("totalTokens"))
        if input_tokens is not None:
            self.usage["input_tokens"] = self.usage.get("input_tokens", 0) + input_tokens
        if output_tokens is not None:
            self.usage["output_tokens"] = self.usage.get("output_tokens", 0) + output_tokens
        if total_tokens is not None:
            self.usage["total_tokens"] = self.usage.get("total_tokens", 0) + total_tokens
        elif input_tokens is not None or output_tokens is not None:
            self.usage["total_tokens"] = self.usage.get("input_tokens", 0) + self.usage.get(
                "output_tokens", 0
            )


class RagStreamState(StreamState):
    def __init__(self) -> None:
        self.budget = stream_capture_budget()
        self.text_fragments = _DeltaBuffer()
        self.citation_count = 0
        self.guardrail_action: str | None = None

    def feed(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        output = event.get("output") if isinstance(event.get("output"), dict) else {}
        if isinstance(output.get("text"), str) and self.budget.accept(output["text"]):
            self.text_fragments.write(output["text"])
        if "citation" in event:
            self.citation_count += 1
        guard = event.get("guardrail") if isinstance(event.get("guardrail"), dict) else {}
        if isinstance(guard.get("action"), str):
            self.guardrail_action = guard["action"]

    def finish(self, *, partial: bool) -> dict[str, Any]:
        del partial
        text = self.text_fragments.getvalue()
        return clean(
            {
                "output": [{"role": "assistant", "parts": [{"type": "text", "content": text}]}]
                if text
                else None,
                "metadata": clean(
                    {
                        "citation_count": self.citation_count or None,
                        "guardrail_action": self.guardrail_action,
                    }
                )
                or None,
            }
        )


class FlowStreamState(StreamState):
    def __init__(self) -> None:
        self.budget = stream_capture_budget()
        self.outputs: list[Any] = []
        self.completion_reason: str | None = None

    def feed(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        output = (
            event.get("flowOutputEvent") if isinstance(event.get("flowOutputEvent"), dict) else None
        )
        if output:
            content = output.get("content")
            if self.budget.accept(content):
                self.outputs.append(content)
        input_request = (
            event.get("flowMultiTurnInputRequestEvent")
            if isinstance(event.get("flowMultiTurnInputRequestEvent"), dict)
            else None
        )
        if input_request:
            content = input_request.get("content")
            if self.budget.accept(content):
                self.outputs.append(content)
        completion = (
            event.get("flowCompletionEvent")
            if isinstance(event.get("flowCompletionEvent"), dict)
            else None
        )
        if completion and isinstance(completion.get("completionReason"), str):
            self.completion_reason = completion["completionReason"]

    def finish(self, *, partial: bool) -> dict[str, Any]:
        del partial
        return clean({"output": self.outputs or None, "finish_reason": self.completion_reason})


class InstrumentedEventStream:
    def __init__(
        self,
        stream: Any,
        state: StreamState,
        finish: Callable[[dict[str, Any]], None],
        started_at: float,
        handle: telemetry_dev.SpanHandle,
        report_error: Callable[[BaseException], None],
    ) -> None:
        self._stream = stream
        self._state = state
        self._finish_callback = finish
        self._started_at = started_at
        self._handle = handle
        self._ended = False
        self._first = False
        self._track_output_chunks = isinstance(state, ConverseStreamState | InvokeModelStreamState)
        self._mask_output_when_incomplete = handle.capture_masked
        self._report_error = report_error
        state.report_error = self._report_error

    def __iter__(self) -> Iterator[Any]:
        completed = False
        try:
            for event in self._stream:
                received_at = time.perf_counter()
                if not self._first:
                    self._first = True
                    self._finish_callback(
                        {"time_to_first_chunk_ms": (received_at - self._started_at) * 1000}
                    )
                self._state.output_recorded = False
                try:
                    state_has_output = self._state.feed(event)
                except Exception as exc:
                    self._report_error(exc)
                    if not self._state.output_recorded:
                        # The event may have carried output that is now lost. The truncated
                        # budget keeps no later output, so the output stays a prefix.
                        self._state.budget.truncated = True
                        if isinstance(self._state, AgentStreamState):
                            # The lost event may have carried text. Return control still
                            # replaces it.
                            self._state.text_rejected = True
                    state_has_output = None
                if self._track_output_chunks:
                    # Chunk timing must not reach the caller. A failure loses only the timing;
                    # when feed() already failed, the fallback can fail the same way and the
                    # reporter drops the repeat.
                    try:
                        if (
                            state_has_output
                            if state_has_output is not None
                            else _event_has_output(event)
                        ):
                            self._handle.record_output_chunk(received_at * 1000)
                    except Exception as exc:
                        self._report_error(exc)
                yield event
            completed = True
        except GeneratorExit:
            self._finish(partial=True)
            raise
        except BaseException as exc:
            self._finish(partial=True, error=exc)
            raise
        finally:
            if completed:
                self._finish(partial=False)

    def close(self) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()
        self._finish(partial=True)

    def __del__(self) -> None:
        self._finish(partial=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def _finish(self, *, partial: bool, error: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        # The output is read before the release, which fixes the stream's bound.
        try:
            try:
                fields = self._state.finish(partial=partial)
            except Exception as exc:
                # The output that the stream kept is lost.
                self._report_error(exc)
                self._state.budget.truncated = True
                fields = {}
            if partial or self._state.budget.truncated or self._state.metadata_lost:
                fields = mark_capture_incomplete(
                    fields,
                    self._mask_output_when_incomplete
                    and (partial or self._state.output_truncated()),
                )
            if error is not None:
                fields = merge_fields(fields, error_fields(error))
            self._finish_callback(fields)
        finally:
            release_budget(self._state.budget)


@dataclass(frozen=True)
class _TraceContent:
    """Content kept as received when every listed capture is on; otherwise reduced to `withheld`."""

    needs: tuple[str, ...]
    withheld: Any = None


_SCALAR = "scalar"

# A dict shape lists the only fields kept; a one-item list shape is a list of that shape.
_TRACE_METADATA: dict[str, Any] = {
    "usage": {"inputTokens": _SCALAR, "outputTokens": _SCALAR},
    "startTime": _SCALAR,
    "endTime": _SCALAR,
    "totalTimeMs": _SCALAR,
    "operationTotalTimeMs": _SCALAR,
    "clientRequestId": _SCALAR,
}

# What the agent sends to a model, tool, or guardrail is input content; what comes back is output.
_MODEL_INVOCATION_INPUT = _TraceContent(
    ("input",), {"traceId": _SCALAR, "type": _SCALAR, "foundationModel": _SCALAR}
)
_INVOCATION_INPUT = _TraceContent(("input",), {"traceId": _SCALAR, "invocationType": _SCALAR})
_MODEL_INVOCATION_OUTPUT = _TraceContent(
    ("output",), {"traceId": _SCALAR, "metadata": _TRACE_METADATA}
)
_OBSERVATION = _TraceContent(("output",), {"traceId": _SCALAR, "type": _SCALAR})
_MODEL_INVOCATION_STEPS = (
    "preProcessingTrace",
    "orchestrationTrace",
    "postProcessingTrace",
    "routingClassifierTrace",
)
_PROCESSING_TRACE: dict[str, Any] = {
    "modelInvocationInput": _MODEL_INVOCATION_INPUT,
    "modelInvocationOutput": _MODEL_INVOCATION_OUTPUT,
}

# Mirrors TracePart and the Trace union in the Bedrock Agent Runtime API; anything else is dropped
# because nothing says what it holds.
_TRACE_PART: dict[str, Any] = {
    "agentId": _SCALAR,
    "agentAliasId": _SCALAR,
    "agentVersion": _SCALAR,
    "sessionId": _SCALAR,
    "collaboratorName": _SCALAR,
    "eventTime": _SCALAR,
    "callerChain": [{"agentAliasArn": _SCALAR}],
    "trace": {
        "preProcessingTrace": _PROCESSING_TRACE,
        "postProcessingTrace": _PROCESSING_TRACE,
        "orchestrationTrace": {
            "modelInvocationInput": _MODEL_INVOCATION_INPUT,
            "invocationInput": _INVOCATION_INPUT,
            "modelInvocationOutput": _MODEL_INVOCATION_OUTPUT,
            "rationale": _TraceContent(("output",), {"traceId": _SCALAR}),
            "observation": _OBSERVATION,
        },
        "routingClassifierTrace": {
            "modelInvocationInput": _MODEL_INVOCATION_INPUT,
            "invocationInput": _INVOCATION_INPUT,
            "modelInvocationOutput": _MODEL_INVOCATION_OUTPUT,
            "observation": _OBSERVATION,
        },
        "customOrchestrationTrace": {"traceId": _SCALAR, "event": _TraceContent(("output",))},
        "guardrailTrace": {
            "traceId": _SCALAR,
            "action": _SCALAR,
            "metadata": _TRACE_METADATA,
            "inputAssessments": _TraceContent(("input",)),
            "outputAssessments": _TraceContent(("output",)),
        },
        "failureTrace": {
            "traceId": _SCALAR,
            "failureCode": _SCALAR,
            "metadata": _TRACE_METADATA,
            # Free-form text that can quote either the prompt or a tool result.
            "failureReason": _TraceContent(("input", "output")),
        },
    },
}


def _project_trace(value: Any, shape: Any, capture: dict[str, bool]) -> Any:
    if isinstance(shape, _TraceContent):
        if all(capture[kind] for kind in shape.needs):
            return value
        return None if shape.withheld is None else _project_trace(value, shape.withheld, capture)
    if shape == _SCALAR:
        return value if isinstance(value, str | int | float | bool | datetime) else None
    if isinstance(shape, list):
        if not isinstance(value, list):
            return None
        items = (_project_trace(item, shape[0], capture) for item in cast(list[Any], value))
        return [item for item in items if item is not None]
    if not isinstance(value, dict):
        return None
    record = cast(dict[str, Any], value)
    projected = {
        field: _project_trace(record.get(field), child, capture)
        for field, child in cast(dict[str, Any], shape).items()
    }
    return {field: item for field, item in projected.items() if item is not None}


def _int_value(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _tool_calls_from_provider_chunks(chunks: list[Any]) -> list[dict[str, Any]]:
    """The streamed tool calls, by content block: Anthropic Claude ``content_block_start`` with a
    ``tool_use`` block and ``input_json_delta``, or Amazon Nova ``contentBlockStart.start.toolUse``
    and ``contentBlockDelta.delta.toolUse.input``. The arguments arrive as JSON text in pieces."""
    calls: dict[int, dict[str, Any]] = {}
    for value in chunks:
        if not isinstance(value, dict):
            continue
        nova_start = _dict(value.get("contentBlockStart"))
        nova_delta = _dict(value.get("contentBlockDelta"))
        index = value.get("index")
        if not isinstance(index, int):
            index = nova_start.get("contentBlockIndex", nova_delta.get("contentBlockIndex"))
        if not isinstance(index, int):
            continue
        block = _dict(value.get("content_block"))
        nova_tool = _dict(_dict(nova_start.get("start")).get("toolUse"))
        if value.get("type") == "content_block_start" and block.get("type") == "tool_use":
            calls[index] = {"id": block.get("id"), "name": block.get("name"), "pieces": []}
        elif nova_tool:
            calls[index] = {
                "id": nova_tool.get("toolUseId"),
                "name": nova_tool.get("name"),
                "pieces": [],
            }
        elif index in calls:
            delta = _dict(value.get("delta"))
            nova_piece = _dict(_dict(nova_delta.get("delta")).get("toolUse")).get("input")
            piece = (
                delta.get("partial_json")
                if value.get("type") == "content_block_delta"
                and delta.get("type") == "input_json_delta"
                else nova_piece
            )
            if isinstance(piece, str):
                calls[index]["pieces"].append(piece)
    parts: list[dict[str, Any]] = []
    for call in calls.values():
        arguments: Any = {}
        # Joined once: appending to the stored string would copy it for every piece.
        raw = "".join(call["pieces"])
        if raw:
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                arguments = raw
        parts.append(
            clean(
                {
                    "type": "tool_call",
                    "id": call["id"],
                    "name": call["name"],
                    "arguments": arguments,
                }
            )
        )
    return parts


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text_from_provider_chunk(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    delta = value.get("delta") if isinstance(value.get("delta"), dict) else {}
    # Amazon Nova nests its text delta under contentBlockDelta.
    block_delta = _dict(value.get("content_block_delta")) or _dict(value.get("contentBlockDelta"))
    nested = block_delta.get("delta") if isinstance(block_delta.get("delta"), dict) else {}
    for candidate in (
        value.get("outputText"),
        value.get("generation"),
        value.get("completion"),
        value.get("text"),
        delta.get("text"),
        nested.get("text"),
        (
            value.get("outputs", [{}])[0].get("text")
            if isinstance(value.get("outputs"), list)
            and value.get("outputs")
            and isinstance(value.get("outputs", [None])[0], dict)
            else None
        ),
        (
            value.get("generations", [{}])[0].get("text")
            if isinstance(value.get("generations"), list)
            and value.get("generations")
            and isinstance(value.get("generations", [None])[0], dict)
            else None
        ),
    ):
        if isinstance(candidate, str):
            return candidate
    return ""
