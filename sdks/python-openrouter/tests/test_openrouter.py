from __future__ import annotations

import asyncio
import gc
import json
import os
import signal
import threading
import time
import tracemalloc
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from io import StringIO
from types import SimpleNamespace
from typing import Any, cast

import conftest
import httpx
import pytest
import telemetry_dev
from conftest import STREAM_LIMIT
from openrouter import OpenRouter
from openrouter.chat import Chat
from openrouter.components import (
    ChatMessagesTypedDict,
    ChatSystemMessage,
    ChatUserMessage,
    EasyInputMessage,
)
from openrouter.embeddings import Embeddings
from openrouter.operations.createembeddings import ContentText, Input
from openrouter.responses import Responses
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode

import telemetry_dev_openrouter
from telemetry_dev_openrouter import (
    instrument_openrouter,
    uninstrument_openrouter,
    wrap_open_router,
)

SyncHandler = Callable[[httpx.Request], httpx.Response]
AsyncHandler = Callable[[httpx.Request], Coroutine[Any, Any, httpx.Response]]

CHAT_MESSAGES: list[ChatMessagesTypedDict] = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Say hi"},
]


def identity_mask(value: Any, _context: Any) -> Any:
    return value


def only_span(env: SimpleNamespace) -> ReadableSpan:
    spans = env.span_exporter.get_finished_spans()
    assert len(spans) == 1
    return spans[0]


def attrs(span: ReadableSpan) -> dict[str, object]:
    return dict(span.attributes or {})


def json_response(data: Mapping[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=data, headers={"Content-Type": "application/json"})


def sse_response(events: Sequence[Mapping[str, Any]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    body += "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})


def sync_client(handler: SyncHandler) -> OpenRouter:
    return OpenRouter(
        api_key="test",
        server_url="https://api.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def async_client(handler: AsyncHandler) -> OpenRouter:
    return OpenRouter(
        api_key="test",
        server_url="https://api.test",
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def chat_payload(*, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": "gen_123",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-4o-mini-2024-07-18",
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Telemetry works."},
                "finish_reason": "stop",
            }
        ],
        "usage": usage
        or {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "prompt_tokens_details": {
                "cached_tokens": 3,
                "cache_write_tokens": 6,
                "audio_tokens": 1,
            },
            "completion_tokens_details": {"reasoning_tokens": 2, "audio_tokens": 4},
            "cost": 0.0012,
        },
    }


def chat_chunk(
    delta: dict[str, Any],
    *,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "id": "gen_stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "openai/gpt-4o-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage
    if error is not None:
        chunk["error"] = error
    return chunk


def chat_stream_events(*, usage: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    events = [
        chat_chunk({"role": "assistant", "content": "Hello"}),
        chat_chunk({"content": " world"}),
        chat_chunk({}, finish_reason="stop"),
    ]
    terminal_usage = (
        usage
        if usage is not None
        else {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7, "cost": 0.0004}
    )
    events.append(
        {
            "id": "gen_stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            "choices": [],
            "usage": terminal_usage,
        }
    )
    return events


def responses_payload(
    *,
    response_id: str = "resp_123",
    text: str = "No jokes.",
    status: str = "completed",
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "completed_at": 2,
        "status": status,
        "model": "openai/gpt-4o-2024-08-06",
        "error": error,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "frequency_penalty": None,
        "presence_penalty": None,
        "temperature": None,
        "top_p": None,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 13,
            "output_tokens": 4,
            "total_tokens": 17,
            "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 5},
            "output_tokens_details": {"reasoning_tokens": 1},
            "cost": 0.002,
        },
    }


def completed_without_output(sequence_number: int) -> dict[str, Any]:
    """A terminal event whose null output fails SDK validation, so it arrives raw and ends the
    stream without replacing the reconstructed output."""
    response = responses_payload()
    response["output"] = None
    return {"type": "response.completed", "sequence_number": sequence_number, "response": response}


def embeddings_payload() -> dict[str, Any]:
    return {
        "id": "embed_123",
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "openai/text-embedding-3-small",
        "usage": {
            "prompt_tokens": 6,
            "total_tokens": 6,
            "prompt_tokens_details": {"text_tokens": 1, "image_tokens": 2, "audio_tokens": 3},
            "cost": 0.0001,
        },
    }


SUPPORT_PROMPT = telemetry_dev.ChatPrompt(
    name="support/reply",
    version=12,
    label="production",
    messages=[
        {"role": "system", "content": "You answer for the {{team}} desk."},
        {"role": "user", "content": "Where is order {{order}}?"},
    ],
    model=None,
    parameters={},
    tools=[],
    response_format={"type": "text"},
    is_fallback=False,
)


@pytest.mark.parametrize(
    ("api", "messages", "capture_input", "older_core"),
    [
        ("chat", "compiled", False, False),
        ("responses", "compiled", True, False),
        ("chat", "copied", True, False),
        ("chat", "compiled", True, True),
    ],
)
def test_calls_outside_with_prompt_record_the_prompt_of_compiled_messages(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    api: str,
    messages: str,
    capture_input: bool,
    older_core: bool,
) -> None:
    memory = make(capture_input=capture_input)
    if older_core:
        monkeypatch.delattr(telemetry_dev, "prompt_attributes_for")
    compiled = SUPPORT_PROMPT.compile(team="billing", order="#4")
    sent = compiled if messages == "compiled" else [dict(message) for message in compiled]

    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload() if api == "chat" else responses_payload())

    client = wrap_open_router(sync_client(handler))
    if api == "chat":
        client.chat.send(model="openai/gpt-4o-mini", messages=cast(Any, sent))
    else:
        client.responses.send(model="openai/gpt-4o-mini", input=cast(Any, sent))

    a = attrs(only_span(memory))
    assert a["gen_ai.request.model"] == "openai/gpt-4o-mini"
    assert {key: value for key, value in a.items() if key.startswith("td.prompt.")} == (
        {}
        if older_core or messages == "copied"
        else {
            "td.prompt.name": "support/reply",
            "td.prompt.version": 12,
            "td.prompt.label": "production",
            **({"td.prompt.variables": '{"team":"billing","order":"#4"}'} if capture_input else {}),
        }
    )


def test_chat_send_maps_messages_usage_cost_and_sampling(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    client = wrap_open_router(sync_client(handler))
    result = client.chat.send(
        model="openai/gpt-4o-mini",
        messages=CHAT_MESSAGES,
        temperature=0.2,
        top_p=0.9,
        top_k=40,
        max_completion_tokens=64,
        stop=["END"],
        seed=7,
        frequency_penalty=0.1,
        presence_penalty=0.2,
    )

    assert result.id == "gen_123"
    span = only_span(memory)
    assert span.name == "chat openai/gpt-4o-mini"
    a = attrs(span)
    assert span.status.status_code == StatusCode.UNSET
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.request.model"] == "openai/gpt-4o-mini"
    assert a["gen_ai.response.model"] == "openai/gpt-4o-mini-2024-07-18"
    assert a["gen_ai.response.id"] == "gen_123"
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]
    assert a["gen_ai.request.temperature"] == 0.2
    assert a["gen_ai.request.top_p"] == 0.9
    assert a["gen_ai.request.top_k"] == 40
    assert a["gen_ai.request.max_tokens"] == 64
    assert list(cast(Any, a["gen_ai.request.stop_sequences"])) == ["END"]
    assert a["gen_ai.request.seed"] == 7
    assert a["gen_ai.request.frequency_penalty"] == 0.1
    assert a["gen_ai.request.presence_penalty"] == 0.2
    assert a["gen_ai.usage.input_tokens"] == 11
    assert a["gen_ai.usage.output_tokens"] == 7
    assert a["gen_ai.usage.total_tokens"] == 18
    assert a["gen_ai.usage.cache_read.input_tokens"] == 3
    assert a["gen_ai.usage.cache_creation.input_tokens"] == 6
    assert a["gen_ai.usage.reasoning.output_tokens"] == 2
    assert a["gen_ai.usage.audio.input_tokens"] == 1
    assert a["gen_ai.usage.audio.output_tokens"] == 4
    assert a["gen_ai.usage.cost"] == 0.0012
    assert json.loads(str(a["gen_ai.input.messages"])) == CHAT_MESSAGES
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Telemetry works."}
    ]


async def test_chat_send_async_maps_like_sync(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    client = wrap_open_router(async_client(handler))
    result = await client.chat.send_async(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert result.id == "gen_123"
    span = only_span(memory)
    assert span.name == "chat openai/gpt-4o-mini"
    a = attrs(span)
    assert a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.usage.cost"] == 0.0012
    assert a["gen_ai.usage.cache_read.input_tokens"] == 3
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Telemetry works."}
    ]


def test_model_backed_requests_capture_serialized_input(memory: SimpleNamespace) -> None:
    def chat_handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    def responses_handler(request: httpx.Request) -> httpx.Response:
        return json_response(responses_payload())

    def embeddings_handler(request: httpx.Request) -> httpx.Response:
        return json_response(embeddings_payload())

    chat_client = wrap_open_router(sync_client(chat_handler))
    chat_client.chat.send(
        model="openai/gpt-4o-mini",
        messages=[
            ChatSystemMessage(role="system", content="You are helpful."),
            ChatUserMessage(role="user", content="Say hi"),
        ],
    )
    responses_client = wrap_open_router(sync_client(responses_handler))
    responses_client.responses.send(
        model="openai/gpt-4o-mini",
        input=[EasyInputMessage(role="user", content="Tell me a joke")],
        instructions="be terse",
    )
    embeddings_client = wrap_open_router(sync_client(embeddings_handler))
    embeddings_client.embeddings.generate(
        model="openai/text-embedding-3-small",
        input=[Input(content=[ContentText(type="text", text="embed me")])],
    )

    chat_span, responses_span, embeddings_span = memory.span_exporter.get_finished_spans()
    assert json.loads(str(attrs(chat_span)["gen_ai.input.messages"])) == [
        {"content": "You are helpful.", "role": "system"},
        {"content": "Say hi", "role": "user"},
    ]
    responses_attrs = attrs(responses_span)
    assert json.loads(str(responses_attrs["gen_ai.input.messages"])) == [
        {"role": "user", "content": "Tell me a joke"}
    ]
    assert responses_attrs["gen_ai.system_instructions"] == "be terse"
    assert json.loads(str(attrs(embeddings_span)["gen_ai.input.messages"])) == [
        {"content": [{"text": "embed me", "type": "text"}]}
    ]


def _cost_details(upstream_inference_cost: float) -> dict[str, float]:
    return {
        "upstream_inference_prompt_cost": 0.0003,
        "upstream_inference_completions_cost": 0.0006,
        "upstream_inference_cost": upstream_inference_cost,
    }


# For a request with the user's own provider key (BYOK), the provider bills the inference,
# and `cost` is only the OpenRouter fee.
@pytest.mark.parametrize(
    ("cost_fields", "expected"),
    [
        pytest.param({"cost_details": _cost_details(0.0009)}, 0.0009, id="upstream without cost"),
        pytest.param(
            {"cost": 0.0005, "is_byok": True, "cost_details": _cost_details(0.01)},
            0.0105,
            id="BYOK fee and upstream",
        ),
        pytest.param({"cost": 0.0005, "is_byok": True}, None, id="BYOK fee without upstream"),
        pytest.param(
            {"cost": 0.012, "is_byok": False, "cost_details": _cost_details(0.011)},
            0.012,
            id="cost and upstream without BYOK",
        ),
    ],
)
def test_chat_cost(
    memory: SimpleNamespace, cost_fields: dict[str, Any], expected: float | None
) -> None:
    usage = {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6, **cost_fields}

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload(usage=usage))

    client = wrap_open_router(sync_client(handler))
    client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert attrs(only_span(memory)).get("gen_ai.usage.cost") == expected


def test_chat_explicit_zero_max_completion_tokens_takes_precedence(
    memory: SimpleNamespace,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    client = wrap_open_router(sync_client(handler))
    client.chat.send(
        model="openai/gpt-4o-mini",
        messages=CHAT_MESSAGES,
        max_completion_tokens=0,
        max_tokens=99,
    )

    assert attrs(only_span(memory))["gen_ai.request.max_tokens"] == 0


def test_chat_without_cost_omits_cost_attribute(memory: SimpleNamespace) -> None:
    usage = {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload(usage=usage))

    client = wrap_open_router(sync_client(handler))
    client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert "gen_ai.usage.cost" not in attrs(only_span(memory))


def test_chat_streaming_accumulates_output_usage_and_ttft(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events())

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    first = next(stream)
    chunks = [first, *stream]

    assert len(chunks) == 4
    span = only_span(memory)
    a = attrs(span)
    assert span.name == "chat openai/gpt-4o-mini"
    assert span.status.status_code == StatusCode.UNSET
    assert a["gen_ai.response.id"] == "gen_stream"
    assert a["gen_ai.response.model"] == "openai/gpt-4o-mini"
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello world"}
    ]
    assert a["gen_ai.usage.input_tokens"] == 5
    assert a["gen_ai.usage.output_tokens"] == 2
    assert a["gen_ai.usage.total_tokens"] == 7
    assert a["gen_ai.usage.cost"] == 0.0004
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]


async def test_chat_streaming_async_accumulates_output(memory: SimpleNamespace) -> None:
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    async def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events(usage=usage))

    client = wrap_open_router(async_client(handler))
    stream = await cast(Any, client.chat.send_async)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    first = await stream.__anext__()
    chunks = [first, *[chunk async for chunk in stream]]

    assert len(chunks) == 4
    a = attrs(only_span(memory))
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello world"}
    ]
    assert a["gen_ai.usage.total_tokens"] == 7
    assert "gen_ai.usage.cost" not in a


def test_chat_streaming_captures_reasoning_details_and_refusal(memory: SimpleNamespace) -> None:
    events = [
        chat_chunk(
            {
                "role": "assistant",
                "reasoning": "Because ",
                "reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "Because "}],
                "refusal": "I cannot ",
            }
        ),
        chat_chunk(
            {
                "reasoning": "safety.",
                "reasoning_details": [
                    {"type": "reasoning.summary", "index": 1, "summary": "Safety"}
                ],
                "refusal": "help.",
            },
            finish_reason="stop",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    list(stream)

    assert json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "reasoning": "Because safety.",
            "reasoning_details": [
                {"type": "reasoning.text", "index": 0, "text": "Because "},
                {"type": "reasoning.summary", "index": 1, "summary": "Safety"},
            ],
            "refusal": "I cannot help.",
        }
    ]


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_output_timing_decodes_reasoning_details_once_per_chunk(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    calls: list[telemetry_dev.SpanHandle] = []
    original = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        assert timestamp_ms is not None
        calls.append(handle)
        return original(handle, timestamp_ms)

    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    events = [
        chat_chunk({"role": "assistant", "content": ""}),
        chat_chunk({"reasoning_details": [{"type": "reasoning.text", "text": "Inspect"}]}),
        chat_chunk(
            {
                "content": "once",
                "reasoning_details": [{"type": "reasoning.summary", "summary": "Summary"}],
            }
        ),
        chat_chunk(
            {"reasoning_details": [{"type": "reasoning.summary", "summary": "Summary only"}]}
        ),
        chat_chunk({"reasoning_details": [{"type": "reasoning.summary", "summary": ""}]}),
        chat_chunk(
            {
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "opaque"},
                    {"type": "reasoning.text", "signature": "signed", "text": ""},
                ]
            }
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    if async_mode:
        client = wrap_open_router(async_client(async_handler))
        stream = await cast(Any, client.chat.send_async)(
            model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        assert len([chunk async for chunk in stream]) == len(events)
    else:
        client = wrap_open_router(sync_client(handler))
        stream = cast(Any, client.chat.send)(
            model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        assert len(list(stream)) == len(events)

    assert len(calls) == 3
    assert len(memory.span_exporter.get_finished_spans()) == 1


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_output_timing_accepts_code_and_mcp_deltas_until_stream_end(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    calls: list[telemetry_dev.SpanHandle] = []
    original = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        assert timestamp_ms is not None
        calls.append(handle)
        return original(handle, timestamp_ms)

    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    events = [
        {"type": "response.code_interpreter_call_code.delta", "delta": "print(1)"},
        {"type": "response.code_interpreter_call_code.done", "code": "print(1)"},
        {"type": "response.mcp_call_arguments.delta", "delta": '{"city":"Paris"}'},
        {"type": "response.mcp_call_arguments.delta", "delta": ""},
        {"type": "response.mcp_call_arguments.done", "arguments": '{"city":"Paris"}'},
        {"type": "response.audio.transcript.delta", "delta": "hello"},
        {"type": "response.audio.transcript.delta", "delta": ""},
        {"type": "response.audio.transcript.done", "transcript": "hello"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    if async_mode:
        client = wrap_open_router(async_client(async_handler))
        stream = await cast(Any, client.responses.send_async)(
            model="openai/gpt-4o-mini", input="Run", stream=True
        )
        iterator = stream.__aiter__()
        for _ in events:
            await iterator.__anext__()
        await stream.close()
    else:
        client = wrap_open_router(sync_client(handler))
        stream = cast(Any, client.responses.send)(
            model="openai/gpt-4o-mini", input="Run", stream=True
        )
        for _ in events:
            next(stream)
        stream.close()

    assert len(calls) == 3
    assert len(memory.span_exporter.get_finished_spans()) == 1


def test_chat_stream_capture_is_bounded_without_losing_terminal_metadata(
    memory: SimpleNamespace,
) -> None:
    content = "x" * 1024
    deltas = [
        chat_chunk({**({"role": "assistant"} if index == 0 else {}), "content": content})
        for index in range(70)
    ]
    usage = {"prompt_tokens": 3, "completion_tokens": 70, "total_tokens": 73, "cost": 0.04}
    events = [*deltas, chat_chunk({}, finish_reason="stop", usage=usage)]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    chunks = list(stream)

    assert len(chunks) == len(events)
    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    assert 0 < len(output[0]["content"]) < len(content) * len(deltas)
    assert a["telemetry.dev.capture.truncated"] is True
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]
    assert a["gen_ai.usage.total_tokens"] == 73
    assert a["gen_ai.usage.cost"] == 0.04


ONE_MIB = 1024 * 1024
ONE_MIB_TEXT = "x" * ONE_MIB


@pytest.mark.parametrize(
    ("length", "cut"), [(64 * 1024, False), (telemetry_dev.MAX_RECORD_BYTES, True)]
)
def test_with_the_default_bounds_a_chat_stream_is_cut_only_at_the_record_bound(
    make: Any, length: int, cut: bool
) -> None:
    assert conftest.other_stream is not None
    conftest.other_stream.release()
    memory = make(max_stream_bytes=64 * 1024 * 1024)
    pieces = [ONE_MIB_TEXT[: min(ONE_MIB, length - start)] for start in range(0, length, ONE_MIB)]
    events = [
        *(chat_chunk({"role": "assistant", "content": piece}) for piece in pieces),
        chat_chunk({}, finish_reason="stop"),
    ]

    a = _streamed_chat(memory, events)

    content = json.loads(str(a["gen_ai.output.messages"]))[0]["content"]
    # A chunk that does not fit is rejected whole, so the cut stream keeps 15 of 16 MiB.
    assert len(content) == (length - ONE_MIB if cut else length)
    assert set(content) == {"x"}
    assert a.get("telemetry.dev.capture.truncated") is (True if cut else None)


def test_a_chat_stream_of_small_deltas_holds_about_the_bytes_it_is_charged(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert conftest.other_stream is not None
    conftest.other_stream.release()
    memory = make(max_stream_bytes=64 * 1024 * 1024)
    # Reads at which memory is measured, after the memory a stream takes once. No multiple of
    # 1,000, 1,024, 2,000, 2,048, 4,096, 5,000, 8,192 or 10,000 lies between them, so with
    # batches of any of these sizes, or none, the 650 deltas read between them stay separate
    # strings; with batches of 256 they are joined.
    checkpoints = (7_325, 7_975)

    def delta(index: int) -> str:
        return f"{index % 10_000:04d}"

    # The SDK's decoder hands back one shared string for each repeated short text, so the chunks
    # come from here instead. Built while the stream is read, so that each delta is a new string
    # and tracemalloc sees it.
    def send(**_kwargs: Any) -> Iterator[dict[str, Any]]:
        for index in range(checkpoints[-1]):
            yield chat_chunk({"content": delta(index)})

    client = sync_client(lambda _request: sse_response([]))
    monkeypatch.setattr(client.chat, "send", send)
    stream = wrap_open_router(client).chat.send(
        model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "Say hi"}], stream=True
    )

    held: list[int] = []
    tracemalloc.start()
    try:
        for read, _chunk in enumerate(stream, 1):
            if read in checkpoints:
                # What the stream does not hold, such as garbage in reference cycles, is freed
                # first.
                gc.collect()
                held.append(tracemalloc.get_traced_memory()[0])
    finally:
        tracemalloc.stop()

    # Each delta is a new string, charged at least its 4 bytes.
    # Before Python 3.12, StringIO keeps each written string apart, about 15 times that, unless
    # the deltas are joined first. Measured between two reads, so that what the stream holds
    # whatever its length does not count. The allowance covers the spare room of a StringIO
    # from Python 3.12 and the memory the core's accounting keeps, and what 256 waiting deltas
    # hold, about 16 KB, but not 650 more.
    charged = 4 * (checkpoints[1] - checkpoints[0])
    assert held[1] - held[0] < 1.3 * charged + 16 * 1024
    output = json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"]))
    assert output[0]["content"] == "".join(delta(index) for index in range(checkpoints[-1]))


@pytest.mark.parametrize("handler", ["read", "interrupt"])
@pytest.mark.parametrize("step", ["append", "join", "write"])
def test_a_signal_handler_inside_a_delta_buffer_write_keeps_each_delta_once(
    step: str, handler: str
) -> None:
    # A signal handler runs on the thread it interrupts, so one that closes the stream reads
    # the buffer inside a write, and SIGINT raises KeyboardInterrupt there: here right after a
    # delta is appended, right after the waiting deltas are read to be joined onto the tail,
    # and right after text is written to the StringIO.
    buffer = telemetry_dev_openrouter._DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
    reads: list[str] = []
    fired = False

    def run_handler() -> None:
        nonlocal fired
        if not fired:
            fired = True
            if handler == "interrupt":
                raise KeyboardInterrupt
            reads.append(buffer.getvalue())

    class Pending(list[str]):
        def append(self, text: str, /) -> None:
            super().append(text)
            if step == "append":
                run_handler()

        def __iter__(self) -> Iterator[str]:
            yield from super().__iter__()
            if step == "join":
                run_handler()

    class Written(StringIO):
        def write(self, text: str, /) -> int:
            count = super().write(text)
            if step == "write":
                run_handler()
            return count

    buffer._buffer = Written()  # pyright: ignore[reportPrivateUsage]
    # Distinct deltas, so that a delta written twice shows; 10 characters, so that the first
    # batch of 256 waits as the tail and the second is written to the StringIO with it.
    deltas = [f"{index:010d}" for index in range(600)]
    interrupted: list[tuple[int, str]] = []

    def write_all() -> None:
        for index, delta in enumerate(deltas):
            if index == 256:
                # Hooked once the tail holds the first batch, which a join must not lose or
                # leave for a read to write as well.
                buffer._pending = Pending()  # pyright: ignore[reportPrivateUsage]
            try:
                buffer.write(delta)
            except KeyboardInterrupt:
                interrupted.append((index, buffer.getvalue()))

    # Without a reentrant lock the read waits forever for its own thread.
    writer = threading.Thread(target=write_all, daemon=True)
    writer.start()
    writer.join(10)
    assert not writer.is_alive(), "the read inside the write waited for the lock it holds"

    text = "".join(deltas)
    assert buffer.getvalue() == text
    if handler == "interrupt":
        # The write that the exception came in had taken its delta.
        [(index, value)] = interrupted
        assert value == "".join(deltas[: index + 1])
    else:
        assert reads
        assert all(text.startswith(value) for value in reads)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
@pytest.mark.parametrize("read_first", [False, True])
def test_a_delta_buffer_locked_by_another_thread_at_a_fork_works_in_the_child(
    read_first: bool,
) -> None:
    buffer = telemetry_dev_openrouter._DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
    buffer.write("ab")
    locked = threading.Event()
    release = threading.Event()

    def hold_lock() -> None:
        with buffer._lock:  # pyright: ignore[reportPrivateUsage]
            locked.set()
            release.wait()

    holder = threading.Thread(target=hold_lock)
    holder.start()
    try:
        assert locked.wait(10)
        pid = os.fork()
        if pid == 0:
            # The thread that holds the lock does not run in the child, so it never releases it.
            code = 1
            try:
                if read_first:
                    buffer.getvalue()
                buffer.write("cd")
                code = 0 if buffer.getvalue() == "abcd" else 1
            finally:
                os._exit(code)
    finally:
        release.set()
        holder.join()

    deadline = time.monotonic() + 10
    waited, status = os.waitpid(pid, os.WNOHANG)
    while waited == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
        waited, status = os.waitpid(pid, os.WNOHANG)
    if waited == 0:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    assert waited == pid, "the child waited on the lock it copied held"
    assert os.waitstatus_to_exitcode(status) == 0


def _streamed_chat(memory: SimpleNamespace, events: list[dict[str, Any]]) -> dict[str, object]:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    assert len(list(stream)) == len(events)
    return attrs(only_span(memory))


@pytest.mark.parametrize(
    ("max_attribute_length", "redact", "expected"),
    [
        (1_000, False, "東" * 400),
        (1_000, True, "[redacted]"),
        (0, False, None),
    ],
)
def test_configured_cap_applies_after_the_mask_not_to_stream_retention(
    make: Any, max_attribute_length: int, redact: bool, expected: str | None
) -> None:
    seen: list[Any] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(value)
        if not redact:
            return value
        return [{"role": "assistant", "content": "[redacted]"}]

    memory = make(max_attribute_length=max_attribute_length, mask=mask)
    text = ("東" * 400) if not redact else ("x" * 5_000)
    events = [
        chat_chunk({"role": "assistant", "content": text}),
        chat_chunk({}, finish_reason="stop"),
    ]

    a = _streamed_chat(memory, events)

    assert "telemetry.dev.capture.truncated" not in a
    if redact:
        assert [{"role": "assistant", "content": text}] in seen
    if expected is None:
        assert a.get("gen_ai.output.messages", "") == ""
    else:
        assert json.loads(str(a["gen_ai.output.messages"]))[0]["content"] == expected


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("max_attribute_length", [0, 100, 1024 * 1024])
def test_stream_beyond_the_stream_bound_is_flagged_and_withheld_from_a_mask(
    make: Any, masked: bool, max_attribute_length: int
) -> None:
    seen: list[str] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(json.dumps(value, default=str))
        return value

    options: dict[str, Any] = {"max_attribute_length": max_attribute_length}
    if masked:
        options["mask"] = mask
    memory = make(**options)
    events = [
        *[chat_chunk({"role": "assistant", "content": "x" * 100}) for _ in range(1_100)],
        chat_chunk({}, finish_reason="stop"),
    ]

    a = _streamed_chat(memory, events)

    assert a["telemetry.dev.capture.truncated"] is True
    if masked:
        assert "gen_ai.output.messages" not in a
        assert not any("x" * 100 in value for value in seen)
    elif max_attribute_length == 1024 * 1024:
        # The stream bound, not the 1 MiB cap, cuts the stream at a chunk boundary.
        content = json.loads(str(a["gen_ai.output.messages"]))[0]["content"]
        assert set(content) == {"x"}
        assert 0 < len(content) <= STREAM_LIMIT
        assert len(content) % 100 == 0
    else:
        assert len(str(a.get("gen_ai.output.messages", ""))) <= max_attribute_length


def test_masked_chat_stream_closed_early_withholds_partial_output(make: Any) -> None:
    memory = make(mask=identity_mask)
    events = chat_stream_events()

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    next(stream)
    stream.close()

    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("max_attribute_length", [0, 100, 1024 * 1024])
def test_masked_responses_stream_beyond_the_stream_bound_is_withheld(
    make: Any, max_attribute_length: int
) -> None:
    seen: list[str] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(json.dumps(value, default=str))
        return value

    memory = make(mask=mask, max_attribute_length=max_attribute_length)
    events: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": index,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "retained" if index == 0 else "x" * 1_024,
            "logprobs": [],
        }
        for index in range(70)
    ]
    events.append(
        {
            "type": "response.completed",
            "sequence_number": 70,
            "response": responses_payload(text="y" * (70 * 1024)),
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    assert len(list(stream)) == len(events)

    a = attrs(only_span(memory))
    assert a["telemetry.dev.capture.truncated"] is True
    assert "gen_ai.output.messages" not in a
    assert not any("retained" in value for value in seen)


def test_chat_stream_choice_states_are_bounded(memory: SimpleNamespace) -> None:
    choices = [
        {
            "index": index,
            "delta": {"role": "assistant", "content": "Hi"} if index == 0 else {},
            "finish_reason": None,
        }
        for index in range(1200)
    ]
    event = {
        "id": "gen_stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "openai/gpt-4o-mini",
        "choices": choices,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response([event])

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    chunks = list(stream)

    assert len(chunks) == 1
    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    assert len(output) == 1024
    assert output[0] == {"role": "assistant", "content": "Hi"}
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("spent", [False, True], ids=["within-budget", "budget-spent"])
def test_chat_stream_finish_reasons_are_capped_at_a_fixed_length(
    memory: SimpleNamespace, spent: bool
) -> None:
    max_length = 128
    content = "x" * 1024 if spent else "Hi"
    events: list[dict[str, Any]] = [
        *(chat_chunk({"role": "assistant", "content": content}) for _ in range(70 if spent else 1)),
        {
            **chat_chunk({}),
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "r" * 10_000},
                {"index": 1, "delta": {}, "finish_reason": "stop"},
            ],
        },
    ]

    a = _streamed_chat(memory, events)

    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["r" * max_length, "stop"]
    assert (a.get("telemetry.dev.capture.truncated") is True) is spent


def test_chat_stream_chunk_error_sets_error_status(memory: SimpleNamespace) -> None:
    events = [
        chat_chunk(
            {"role": "assistant", "content": "Hel"},
            error={"code": 502, "message": "upstream blew up"},
        )
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    chunks = list(stream)

    assert len(chunks) == 1
    assert chunks[0].error is not None
    span = only_span(memory)
    a = attrs(span)
    assert span.status.status_code == StatusCode.ERROR
    assert a["error.type"] == "502"
    events_recorded = list(span.events)
    assert len(events_recorded) == 1
    assert events_recorded[0].name == "exception"
    event_attrs = dict(events_recorded[0].attributes or {})
    assert event_attrs["exception.type"] == "502"
    assert event_attrs["exception.message"] == "stream error 502: upstream blew up"
    assert json.loads(str(a["gen_ai.output.messages"])) == [{"role": "assistant", "content": "Hel"}]


def test_chat_stream_early_close_ends_span_once(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events())

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.chat.send)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    first = next(stream)
    stream.close()
    stream.close()

    assert first.choices[0].delta.content == "Hello"
    span = only_span(memory)
    assert span.status.status_code == StatusCode.UNSET
    assert json.loads(str(attrs(span)["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert "gen_ai.usage.total_tokens" not in attrs(span)


async def test_chat_stream_async_early_close_ends_span_once(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events())

    client = wrap_open_router(async_client(handler))
    stream = await cast(Any, client.chat.send_async)(
        model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    first = await stream.__anext__()
    await stream.close()

    assert first.choices[0].delta.content == "Hello"
    assert only_span(memory).status.status_code == StatusCode.UNSET


async def test_async_stream_close_completes_under_cancellation(memory: SimpleNamespace) -> None:
    responses = [sse_response(chat_stream_events()), sse_response([])]

    async def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client = wrap_open_router(async_client(handler))
    streams = [
        await cast(Any, client.chat.send_async)(
            model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        ),
        await cast(Any, client.responses.send_async)(
            model="openai/gpt-4o-mini", input="close", stream=True
        ),
    ]

    async def close_under_cancellation(stream: Any) -> None:
        inner = stream._inner
        original_close = inner.close
        release_started = asyncio.Event()
        release_allowed = asyncio.Event()
        released = False

        async def slow_close() -> None:
            nonlocal released
            release_started.set()
            await release_allowed.wait()
            result = original_close()
            if hasattr(result, "__await__"):
                await result
            released = True

        inner.close = slow_close
        close_task = asyncio.create_task(stream.close())
        await asyncio.wait_for(release_started.wait(), timeout=5)
        close_task.cancel()
        await asyncio.sleep(0)
        assert not close_task.done()
        release_allowed.set()
        try:
            await asyncio.wait_for(asyncio.shield(close_task), timeout=5)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("close should preserve cancellation")
        assert released

    for stream in streams:
        await close_under_cancellation(stream)

    assert len(memory.span_exporter.get_finished_spans()) == 2


def stream_room() -> int:
    """The bytes a new stream may keep now; STREAM_LIMIT while only conftest.other_stream holds
    stream bytes."""
    probe = telemetry_dev.CaptureBudget.for_stream()
    room = probe.max_bytes
    probe.release()
    return room


def completed_response_event() -> dict[str, Any]:
    return {"type": "response.completed", "sequence_number": 0, "response": responses_payload()}


def text_delta_event(delta: str) -> dict[str, Any]:
    return {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": delta,
        "logprobs": [],
    }


def open_stream(kind: str, events: list[dict[str, Any]]) -> Any:
    client = wrap_open_router(sync_client(lambda _request: sse_response(events)))
    if kind == "chat":
        return cast(Any, client.chat.send)(
            model="openai/gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
    return cast(Any, client.responses.send)(model="openai/gpt-4o-mini", input="hi", stream=True)


def first_events(kind: str) -> list[dict[str, Any]]:
    """Events whose first one keeps output and whose last one ends the span."""
    if kind == "chat":
        return chat_stream_events()
    return [text_delta_event("Hello"), completed_response_event()]


@pytest.mark.parametrize("kind", ["chat", "responses"])
def test_a_stream_whose_span_ended_returns_its_bytes(memory: SimpleNamespace, kind: str) -> None:
    stream = open_stream(kind, first_events(kind))
    next(stream)
    assert stream_room() < STREAM_LIMIT

    list(stream)

    # The stream is still referenced, so only the span end can have returned its bytes, and the
    # next stream gets the whole room again.
    assert len(memory.span_exporter.get_finished_spans()) == 1
    assert stream_room() == STREAM_LIMIT


@pytest.mark.parametrize("kind", ["chat", "responses"])
def test_a_dropped_stream_returns_its_bytes_without_the_cycle_collector(
    memory: SimpleNamespace, kind: str
) -> None:
    stream = open_stream(kind, first_events(kind))
    # Consuming would keep the stream in a cycle with its own generator, so the bytes a consumed
    # stream would keep are reserved directly.
    budget = stream._budget if kind == "chat" else stream._state._budget
    assert budget.accept("x" * 100)
    del budget
    assert stream_room() < STREAM_LIMIT

    gc.disable()
    try:
        del stream
        assert stream_room() == STREAM_LIMIT
    finally:
        gc.enable()


def test_chat_chunks_after_an_ending_chunk_error_are_not_kept(memory: SimpleNamespace) -> None:
    events = [
        chat_chunk({"role": "assistant", "content": "Hel"}, error={"code": 502, "message": "x"}),
        chat_chunk({"content": "y" * 1_000}),
    ]
    stream = open_stream("chat", events)
    next(stream)
    assert len(memory.span_exporter.get_finished_spans()) == 1
    kept = stream._budget.bytes_used

    next(stream)

    assert stream._states[0].content == "Hel"
    assert stream._budget.bytes_used == kept


def test_responses_events_after_a_terminal_event_are_not_kept(memory: SimpleNamespace) -> None:
    stream = open_stream("responses", [completed_response_event(), text_delta_event("y" * 1_000)])
    next(stream)
    assert len(memory.span_exporter.get_finished_spans()) == 1
    kept = stream._state._budget.bytes_used
    output = stream._state._output()

    next(stream)

    assert stream._state._output() == output
    assert stream._state._budget.bytes_used == kept


def test_responses_send_maps_fields(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(responses_payload())

    client = wrap_open_router(sync_client(handler))
    result = client.responses.send(
        model="openai/gpt-4o-mini",
        input="Tell me a joke",
        instructions="You must never tell jokes",
        max_output_tokens=50,
        temperature=0.3,
        top_p=0.8,
        top_k=20,
        frequency_penalty=0.1,
        presence_penalty=0.2,
    )

    assert result.id == "resp_123"
    span = only_span(memory)
    assert span.name == "chat openai/gpt-4o-mini"
    a = attrs(span)
    assert a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.system_instructions"] == "You must never tell jokes"
    assert a["gen_ai.request.max_tokens"] == 50
    assert a["gen_ai.request.temperature"] == 0.3
    assert a["gen_ai.request.top_p"] == 0.8
    assert a["gen_ai.request.top_k"] == 20
    assert a["gen_ai.request.frequency_penalty"] == 0.1
    assert a["gen_ai.request.presence_penalty"] == 0.2
    assert a["gen_ai.response.id"] == "resp_123"
    assert a["gen_ai.response.model"] == "openai/gpt-4o-2024-08-06"
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]
    assert a["gen_ai.usage.input_tokens"] == 13
    assert a["gen_ai.usage.output_tokens"] == 4
    assert a["gen_ai.usage.total_tokens"] == 17
    assert a["gen_ai.usage.cache_read.input_tokens"] == 2
    assert a["gen_ai.usage.cache_creation.input_tokens"] == 5
    assert a["gen_ai.usage.reasoning.output_tokens"] == 1
    assert a["gen_ai.usage.cost"] == 0.002
    assert json.loads(str(a["gen_ai.output.messages"])) == responses_payload()["output"]


async def test_responses_send_async_maps_like_sync(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return json_response(responses_payload(response_id="resp_async"))

    client = wrap_open_router(async_client(handler))
    result = await client.responses.send_async(
        model="openai/gpt-4o-mini",
        input="Tell me a joke",
    )

    assert result.id == "resp_async"
    a = attrs(only_span(memory))
    assert a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.response.id"] == "resp_async"
    assert a["gen_ai.usage.total_tokens"] == 17
    assert (
        json.loads(str(a["gen_ai.output.messages"]))
        == responses_payload(response_id="resp_async")["output"]
    )


def test_responses_failed_status_sets_error(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            responses_payload(
                status="failed", error={"code": "server_error", "message": "model blew up"}
            )
        )

    client = wrap_open_router(sync_client(handler))
    result = client.responses.send(model="openai/gpt-4o-mini", input="fail")

    assert result.status == "failed"
    span = only_span(memory)
    a = attrs(span)
    assert span.status.status_code == StatusCode.ERROR
    assert a["error.type"] == "server_error"
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["failed"]


def test_responses_stream_completed_event_ends_span(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "type": "response.completed",
            "sequence_number": 0,
            "response": responses_payload(response_id="resp_stream", text="Streamed."),
        }
        return sse_response([event])

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.responses.send)(
        model="openai/gpt-4o-mini", input="stream", stream=True
    )
    events = list(stream)

    assert [event.type for event in events] == ["response.completed"]
    a = attrs(only_span(memory))
    assert a["gen_ai.response.id"] == "resp_stream"
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)
    assert a["gen_ai.usage.total_tokens"] == 17
    assert a["gen_ai.usage.cost"] == 0.002
    assert (
        json.loads(str(a["gen_ai.output.messages"]))
        == responses_payload(response_id="resp_stream", text="Streamed.")["output"]
    )


@pytest.mark.parametrize(
    "code",
    [
        # Fails SDK validation, so it arrives as a raw unknown event.
        pytest.param(502, id="numeric-code"),
        # Parses as the typed failed event.
        pytest.param("server_error", id="string-code"),
    ],
)
def test_responses_stream_failed_event_retains_error_code(
    memory: SimpleNamespace, code: int | str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "type": "response.failed",
            "sequence_number": 0,
            "response": responses_payload(
                response_id="resp_failed",
                status="failed",
                error={"code": code, "message": "model blew up"},
            ),
        }
        return sse_response([event])

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.responses.send)(model="openai/gpt-4o-mini", input="fail", stream=True)
    list(stream)

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    assert attrs(span)["error.type"] == str(code)
    events_recorded = list(span.events)
    assert len(events_recorded) == 1
    assert events_recorded[0].name == "exception"
    event_attrs = dict(events_recorded[0].attributes or {})
    assert event_attrs["exception.type"] == str(code)
    assert event_attrs["exception.message"] == f"response.failed: {code}: model blew up"


def test_responses_stream_error_event_retains_numeric_code(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "type": "error",
            "sequence_number": 0,
            "code": 502,
            "message": "provider disconnected",
        }
        return sse_response([event])

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.responses.send)(model="openai/gpt-4o-mini", input="fail", stream=True)
    list(stream)

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    events_recorded = list(span.events)
    assert len(events_recorded) == 1
    event_attrs = dict(events_recorded[0].attributes or {})
    assert event_attrs["exception.type"] == "502"
    assert event_attrs["exception.message"] == "response.error: 502: provider disconnected"


async def test_responses_stream_async_completed_event_ends_span(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "type": "response.completed",
            "sequence_number": 0,
            "response": responses_payload(response_id="resp_async_stream", text="Streamed."),
        }
        return sse_response([event])

    client = wrap_open_router(async_client(handler))
    stream = await cast(Any, client.responses.send_async)(
        model="openai/gpt-4o-mini", input="stream", stream=True
    )
    events = [event async for event in stream]

    assert [event.type for event in events] == ["response.completed"]
    a = attrs(only_span(memory))
    assert a["gen_ai.response.id"] == "resp_async_stream"
    assert a["gen_ai.usage.total_tokens"] == 17
    assert (
        json.loads(str(a["gen_ai.output.messages"]))
        == responses_payload(response_id="resp_async_stream", text="Streamed.")["output"]
    )


def test_responses_stream_early_close_captures_final_text_events(memory: SimpleNamespace) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_partial",
            "output_index": 0,
            "content_index": 0,
            "delta": "Partial",
            "logprobs": [],
        },
        {
            "type": "response.refusal.delta",
            "sequence_number": 2,
            "item_id": "msg_partial",
            "output_index": 0,
            "content_index": 1,
            "delta": "No",
        },
        {
            "type": "response.reasoning_text.delta",
            "sequence_number": 3,
            "item_id": "reason_partial",
            "output_index": 1,
            "content_index": 0,
            "delta": "Thinking",
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 4,
            "item_id": "reason_partial",
            "output_index": 1,
            "summary_index": 0,
            "delta": "Summary",
        },
        {
            "type": "response.output_text.done",
            "sequence_number": 5,
            "item_id": "msg_partial",
            "output_index": 0,
            "content_index": 0,
            "text": "Final answer",
            "logprobs": [],
        },
        {
            "type": "response.refusal.done",
            "sequence_number": 6,
            "item_id": "msg_partial",
            "output_index": 0,
            "content_index": 1,
            "refusal": "Final refusal",
        },
        {
            "type": "response.reasoning_text.done",
            "sequence_number": 7,
            "item_id": "reason_partial",
            "output_index": 1,
            "content_index": 0,
            "text": "Final reasoning",
        },
        {
            "type": "response.reasoning_summary_text.done",
            "sequence_number": 8,
            "item_id": "reason_partial",
            "output_index": 1,
            "summary_index": 0,
            "text": "Final summary",
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.responses.send)(
        model="openai/gpt-4o-mini", input="cancel", stream=True
    )
    for _ in events:
        next(stream)
    stream.close()
    stream.close()

    assert json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"])) == [
        {
            "id": "msg_partial",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "Final answer", "annotations": []},
                {"type": "refusal", "refusal": "Final refusal"},
            ],
        },
        {
            "id": "reason_partial",
            "type": "reasoning",
            "status": "in_progress",
            "summary": [{"type": "summary_text", "text": "Final summary"}],
            "content": [{"type": "reasoning_text", "text": "Final reasoning"}],
        },
    ]


def test_responses_stream_early_close_retains_partial_text_events(
    memory: SimpleNamespace,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_partial_only",
            "output_index": 0,
            "content_index": 0,
            "delta": "Partial",
            "logprobs": [],
        },
        {
            "type": "response.refusal.delta",
            "sequence_number": 2,
            "item_id": "msg_partial_only",
            "output_index": 0,
            "content_index": 1,
            "delta": "No",
        },
        {
            "type": "response.reasoning_text.delta",
            "sequence_number": 3,
            "item_id": "reason_partial_only",
            "output_index": 1,
            "content_index": 0,
            "delta": "Thinking",
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 4,
            "item_id": "reason_partial_only",
            "output_index": 1,
            "summary_index": 0,
            "delta": "Summary",
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="cancel", stream=True
    )
    for _ in events:
        next(stream)
    stream.close()

    assert json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"])) == [
        {
            "id": "msg_partial_only",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "Partial", "annotations": []},
                {"type": "refusal", "refusal": "No"},
            ],
        },
        {
            "id": "reason_partial_only",
            "type": "reasoning",
            "status": "in_progress",
            "summary": [{"type": "summary_text", "text": "Summary"}],
            "content": [{"type": "reasoning_text", "text": "Thinking"}],
        },
    ]


@pytest.mark.parametrize("event_type", ["response.created", "response.in_progress"])
def test_response_event_output_survives_responses_stream_early_close(
    memory: SimpleNamespace,
    event_type: str,
) -> None:
    response = responses_payload(response_id=f"resp_{event_type}", status="in_progress")
    response["completed_at"] = None
    response["output"] = [
        {
            "id": "msg_response_event",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Retained output", "annotations": []}],
        }
    ]
    events = [
        {"type": event_type, "sequence_number": 1, "response": response},
        {
            "type": "response.debug",
            "sequence_number": 2,
            "debug": {
                "timings": {"epoch_ms": 10, "event": "adapter_request", "start_ms": 2},
                "echo_upstream_body": {"prompt": "Sensitive prompt"},
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="cancel", stream=True
    )
    for _ in events:
        next(stream)
    stream.close()

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        *cast(list[Any], response["output"]),
        {
            "type": "telemetry.dev.response_stream_event",
            "event_type": "response.debug",
            "payload": {
                "type": "response.debug",
                "sequence_number": 2,
                "debug": {"timings": {"epoch_ms": 10, "event": "adapter_request", "start_ms": 2}},
            },
        },
    ]
    # Closed before a terminal response, so the reconstructed output is incomplete.
    assert a["telemetry.dev.capture.truncated"] is True


def test_terminal_responses_output_retains_consumed_provider_events(
    memory: SimpleNamespace,
) -> None:
    terminal = responses_payload(response_id="resp_provider_terminal")
    terminal["output"] = [
        {
            "id": "msg_terminal_provider",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Terminal output", "annotations": []}],
        }
    ]
    provider_event = {
        "type": "response.image_generation_call.completed",
        "sequence_number": 1,
        "item_id": "image_terminal",
        "output_index": 1,
    }
    events = [
        provider_event,
        {"type": "response.completed", "sequence_number": 2, "response": terminal},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="complete", stream=True
    )
    list(stream)

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        *cast(list[Any], terminal["output"]),
        {
            "type": "telemetry.dev.response_stream_event",
            "event_type": provider_event["type"],
            "payload": provider_event,
        },
    ]
    assert "telemetry.dev.capture.truncated" not in a


def test_terminal_responses_output_preserves_provider_event_truncation(
    memory: SimpleNamespace,
) -> None:
    terminal = responses_payload(response_id="resp_provider_truncated")
    terminal["output"] = [
        {
            "id": "msg_terminal_after_provider_truncation",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Terminal output", "annotations": []}],
        }
    ]
    events: list[dict[str, Any]] = [
        {
            "type": "response.image_generation_call.partial_image",
            "sequence_number": 1,
            "item_id": "image_oversized",
            "output_index": 1,
            "partial_image_index": 0,
            "partial_image_b64": "x" * (70 * 1024),
        },
        {"type": "response.completed", "sequence_number": 2, "response": terminal},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="complete", stream=True
    )
    list(stream)

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == terminal["output"]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_early_close_retains_items_content_annotations_and_arguments(
    memory: SimpleNamespace,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "function_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "weather",
                "arguments": "",
                "status": "in_progress",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 2,
            "item_id": "function_1",
            "output_index": 0,
            "delta": '{"city":"Par',
        },
        {
            "type": "response.function_call_arguments.done",
            "sequence_number": 3,
            "item_id": "function_1",
            "output_index": 0,
            "name": "weather",
            "arguments": '{"city":"Paris"}',
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 4,
            "output_index": 1,
            "item": {
                "id": "message_1",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 5,
            "item_id": "message_1",
            "output_index": 1,
            "content_index": 0,
            "part": {"type": "output_text", "text": "Forecast", "annotations": []},
        },
        {
            "type": "response.output_text.annotation.added",
            "sequence_number": 6,
            "item_id": "message_1",
            "output_index": 1,
            "content_index": 0,
            "annotation_index": 0,
            "annotation": {
                "type": "url_citation",
                "start_index": 0,
                "end_index": 8,
                "title": "Forecast",
                "url": "https://example.test/forecast",
            },
        },
        {
            "type": "response.content_part.done",
            "sequence_number": 7,
            "item_id": "message_1",
            "output_index": 1,
            "content_index": 0,
            "part": {
                "type": "output_text",
                "text": "Forecast ready",
                "annotations": [
                    {
                        "type": "url_citation",
                        "start_index": 0,
                        "end_index": 8,
                        "title": "Forecast",
                        "url": "https://example.test/forecast",
                    }
                ],
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="weather", stream=True
    )
    for _ in events:
        next(stream)
    stream.close()

    output = json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"]))
    # openrouter 1.3 serializes every URL citation with the constant "uncited": true; the
    # integration keeps the SDK's own objects, so the field comes and goes with the SDK version.
    for annotation in output[1]["content"][0]["annotations"]:
        assert annotation.pop("uncited", True) is True
    assert output == [
        {
            "id": "function_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "weather",
            "arguments": '{"city":"Paris"}',
            "status": "completed",
        },
        {
            "id": "message_1",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [
                {
                    "type": "output_text",
                    "text": "Forecast ready",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "start_index": 0,
                            "end_index": 8,
                            "title": "Forecast",
                            "url": "https://example.test/forecast",
                        }
                    ],
                }
            ],
        },
    ]


def test_responses_stream_capture_rejects_sparse_annotation_indexes(
    memory: SimpleNamespace,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "response.content_part.added",
            "sequence_number": 1,
            "item_id": "message_sparse_annotation",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "Retained", "annotations": []},
        },
        {
            "type": "response.output_text.annotation.added",
            "sequence_number": 2,
            "item_id": "message_sparse_annotation",
            "output_index": 0,
            "content_index": 0,
            "annotation_index": 1_000_000_000,
            "annotation": {
                "type": "url_citation",
                "start_index": 0,
                "end_index": 8,
                "title": "Unsafe",
                "url": "https://example.test/unsafe",
            },
        },
        completed_without_output(3),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="annotate", stream=True
    )
    list(stream)

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {
            "id": "message_sparse_annotation",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Retained", "annotations": []}],
        }
    ]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_boolean_indexes_do_not_collide_with_index_one(
    memory: SimpleNamespace,
) -> None:
    # The SDK coerces a JSON true index to 1 on events that validate, so the boolean-index
    # events below omit item_id: they fail validation and arrive raw.
    events: list[dict[str, Any]] = [
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 1,
            "item": {
                "id": "message_one",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Output one", "annotations": []}],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 2,
            "item_id": "message_zero",
            "output_index": 0,
            "content_index": 1,
            "part": {"type": "output_text", "text": "Content one", "annotations": []},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 3,
            "output_index": True,
            "content_index": True,
            "delta": "Content zero",
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 4,
            "item_id": "reasoning_two",
            "output_index": 2,
            "summary_index": 1,
            "part": {"type": "summary_text", "text": "Summary one"},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 5,
            "output_index": 2,
            "summary_index": True,
            "delta": "Summary zero",
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="indexes", stream=True
    )
    list(stream)

    assert json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"])) == [
        {
            "id": "message_zero",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "Content zero", "annotations": []},
                {"type": "output_text", "text": "Content one", "annotations": []},
            ],
        },
        {
            "id": "message_one",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Output one", "annotations": []}],
        },
        {
            "id": "reasoning_two",
            "type": "reasoning",
            "status": "in_progress",
            "summary": [
                {"type": "summary_text", "text": "Summary zero"},
                {"type": "summary_text", "text": "Summary one"},
            ],
            "content": [],
        },
    ]


def test_responses_stream_early_close_retains_custom_tools_and_provider_payloads(
    memory: SimpleNamespace,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "custom_1",
                "type": "custom_tool_call",
                "call_id": "call_custom",
                "name": "patch",
                "input": "",
            },
        },
        {
            "type": "response.custom_tool_call_input.delta",
            "sequence_number": 2,
            "item_id": "custom_1",
            "output_index": 0,
            "delta": "*** Begin",
        },
        {
            "type": "response.custom_tool_call_input.done",
            "sequence_number": 3,
            "item_id": "custom_1",
            "output_index": 0,
            "input": "*** Begin Patch",
        },
        {
            "type": "response.image_generation_call.partial_image",
            "sequence_number": 4,
            "item_id": "image_1",
            "output_index": 1,
            "partial_image_index": 0,
            "partial_image_b64": "aW1hZ2U=",
        },
        {
            "type": "response.apply_patch_call_operation_diff.delta",
            "sequence_number": 5,
            "item_id": "patch_1",
            "output_index": 2,
            "delta": "*** Begin",
        },
        {
            "type": "response.apply_patch_call_operation_diff.done",
            "sequence_number": 6,
            "item_id": "patch_1",
            "output_index": 2,
            "diff": "*** Begin Patch",
        },
        {
            "type": "response.fusion_call.panel.added",
            "sequence_number": 7,
            "item_id": "fusion_1",
            "output_index": 3,
            "model": "openai/gpt-4o",
        },
        {
            "type": "response.fusion_call.panel.delta",
            "sequence_number": 8,
            "item_id": "fusion_1",
            "output_index": 3,
            "model": "openai/gpt-4o",
            "delta": "Panel",
        },
        {
            "type": "response.fusion_call.panel.reasoning.delta",
            "sequence_number": 9,
            "item_id": "fusion_1",
            "output_index": 3,
            "model": "openai/gpt-4o",
            "delta": "Reasoning",
        },
        {
            "type": "response.fusion_call.panel.completed",
            "sequence_number": 10,
            "item_id": "fusion_1",
            "output_index": 3,
            "model": "openai/gpt-4o",
            "content": "Panel complete",
        },
        {
            "type": "response.fusion_call.panel.failed",
            "sequence_number": 11,
            "item_id": "fusion_2",
            "output_index": 3,
            "model": "anthropic/claude-sonnet-4",
            "error": "provider failed",
            "status_code": 502,
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 12,
            "item_id": "reason_1",
            "output_index": 4,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "Initial summary"},
        },
        {
            "type": "response.reasoning_summary_part.done",
            "sequence_number": 13,
            "item_id": "reason_1",
            "output_index": 4,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "Final summary"},
        },
        {
            "type": "response.image_generation_call.in_progress",
            "sequence_number": 14,
            "item_id": "image_1",
            "output_index": 1,
        },
        {
            "type": "response.image_generation_call.generating",
            "sequence_number": 15,
            "item_id": "image_1",
            "output_index": 1,
        },
        {
            "type": "response.image_generation_call.completed",
            "sequence_number": 16,
            "item_id": "image_1",
            "output_index": 1,
        },
        {
            "type": "response.fusion_call.in_progress",
            "sequence_number": 17,
            "item_id": "fusion_1",
            "output_index": 3,
        },
        {
            "type": "response.fusion_call.analysis.in_progress",
            "sequence_number": 18,
            "item_id": "fusion_1",
            "output_index": 3,
            "judge_model": "openai/gpt-4o",
        },
        {
            "type": "response.fusion_call.analysis.completed",
            "sequence_number": 19,
            "item_id": "fusion_1",
            "output_index": 3,
            "analysis": {
                "blind_spots": [],
                "consensus": ["agreed"],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
            },
        },
        {
            "type": "response.fusion_call.completed",
            "sequence_number": 20,
            "item_id": "fusion_1",
            "output_index": 3,
        },
        {
            "type": "response.web_search_call.in_progress",
            "sequence_number": 21,
            "item_id": "search_1",
            "output_index": 5,
        },
        {
            "type": "response.web_search_call.searching",
            "sequence_number": 22,
            "item_id": "search_1",
            "output_index": 5,
        },
        {
            "type": "response.web_search_call.completed",
            "sequence_number": 23,
            "item_id": "search_1",
            "output_index": 5,
        },
        {
            "type": "response.debug",
            "sequence_number": 24,
            "debug": {
                "timings": {"epoch_ms": 10, "event": "adapter_request", "start_ms": 2},
                "echo_upstream_body": {"prompt": "Sensitive prompt"},
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="tools", stream=True
    )
    for _ in events:
        next(stream)
    stream.close()

    output = json.loads(str(attrs(only_span(memory))["gen_ai.output.messages"]))
    assert {
        "id": output[0]["id"],
        "type": output[0]["type"],
        "input": output[0]["input"],
    } == {
        "id": "custom_1",
        "type": "custom_tool_call",
        "input": "*** Begin Patch",
    }
    assert output[1]["id"] == "reason_1"
    assert output[1]["type"] == "reasoning"
    assert output[1]["summary"] == [{"type": "summary_text", "text": "Final summary"}]
    payload_events = output[2:]
    assert [event["event_type"] for event in payload_events] == [
        "response.image_generation_call.partial_image",
        "response.apply_patch_call_operation_diff.delta",
        "response.apply_patch_call_operation_diff.done",
        "response.fusion_call.panel.added",
        "response.fusion_call.panel.delta",
        "response.fusion_call.panel.reasoning.delta",
        "response.fusion_call.panel.completed",
        "response.fusion_call.panel.failed",
        "response.image_generation_call.in_progress",
        "response.image_generation_call.generating",
        "response.image_generation_call.completed",
        "response.fusion_call.in_progress",
        "response.fusion_call.analysis.in_progress",
        "response.fusion_call.analysis.completed",
        "response.fusion_call.completed",
        "response.web_search_call.in_progress",
        "response.web_search_call.searching",
        "response.web_search_call.completed",
        "response.debug",
    ]
    assert payload_events[0]["payload"]["partial_image_b64"] == "aW1hZ2U="
    assert payload_events[0]["payload"]["partial_image_index"] == 0
    assert payload_events[-1]["payload"] == {
        "type": "response.debug",
        "sequence_number": 24,
        "debug": {"timings": {"epoch_ms": 10, "event": "adapter_request", "start_ms": 2}},
    }


def test_final_responses_text_replaces_delta_truncated_output_with_fresh_budget(
    memory: SimpleNamespace,
) -> None:
    delta = "y" * 1024
    deltas: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": index,
            "item_id": "msg_done",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
            "logprobs": [],
        }
        for index in range(70)
    ]
    events: list[dict[str, Any]] = [
        *deltas,
        {
            "type": "response.output_text.done",
            "sequence_number": len(deltas),
            "item_id": "msg_done",
            "output_index": 0,
            "content_index": 0,
            "text": "Final answer",
            "logprobs": [],
        },
        completed_without_output(len(deltas) + 1),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    assert len(list(stream)) == len(events)

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {
            "id": "msg_done",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Final answer", "annotations": []}],
        }
    ]
    assert "telemetry.dev.capture.truncated" not in a


def summary_text_done(output_index: int, summary_index: int) -> dict[str, Any]:
    return {
        "type": "response.reasoning_summary_text.done",
        "item_id": f"rs_{output_index}",
        "output_index": output_index,
        "summary_index": summary_index,
        "text": "Final",
    }


@pytest.mark.parametrize(
    ("done_events", "texts", "truncated"),
    [
        ([summary_text_done(1, 0)], ["Start", "Final"], True),
        ([summary_text_done(0, 1)], ["Start", "Final"], True),
        ([summary_text_done(1, 0), summary_text_done(0, 0)], ["Final", "Final"], None),
        (
            [
                summary_text_done(1, 0),
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "id": "rs_0",
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Final"}],
                    },
                },
            ],
            ["Final", "Final"],
            None,
        ),
    ],
    ids=["another item", "another part", "the cut part", "the cut item"],
)
def test_a_done_event_clears_the_truncated_flag_only_for_what_it_replaces(
    memory: SimpleNamespace,
    done_events: list[dict[str, Any]],
    texts: list[str],
    truncated: bool | None,
) -> None:
    def delta(text: str) -> dict[str, Any]:
        return {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_0",
            "output_index": 0,
            "summary_index": 0,
            "delta": text,
        }

    events = [
        delta("Start"),
        delta("y" * (70 * 1024)),
        # The integration does not record this event, so it cuts nothing.
        {
            "type": "response.mcp_call_arguments.delta",
            "item_id": "mcp_2",
            "output_index": 2,
            "delta": "{}",
        },
        done_events[0],
        delta("end"),
        {"type": "response.web_search_call.completed", "item_id": "ws_3", "output_index": 3},
        *done_events[1:],
    ]
    events = [{**event, "sequence_number": index} for index, event in enumerate(events)]
    events.append(completed_without_output(len(events)))

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    assert len(list(stream)) == len(events)

    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    assert [part["text"] for item in output for part in item.get("summary", [])] == texts
    assert output[-1]["event_type"] == "response.web_search_call.completed"
    assert a.get("telemetry.dev.capture.truncated") is truncated


def test_final_responses_text_preserves_provider_event_truncation(
    memory: SimpleNamespace,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "response.image_generation_call.partial_image",
            "sequence_number": 1,
            "item_id": "image_oversized_before_done",
            "output_index": 1,
            "partial_image_index": 0,
            "partial_image_b64": "x" * (70 * 1024),
        },
        {
            "type": "response.output_text.done",
            "sequence_number": 2,
            "item_id": "msg_done_after_provider_truncation",
            "output_index": 0,
            "content_index": 0,
            "text": "Final answer",
            "logprobs": [],
        },
        completed_without_output(3),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    assert len(list(stream)) == len(events)

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {
            "id": "msg_done_after_provider_truncation",
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Final answer", "annotations": []}],
        }
    ]
    assert a["telemetry.dev.capture.truncated"] is True


def test_oversized_final_responses_text_preserves_bounded_partial(
    memory: SimpleNamespace,
) -> None:
    delta = "y" * 1024
    deltas: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": index,
            "item_id": "msg_done_oversized",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
            "logprobs": [],
        }
        for index in range(20)
    ]
    events: list[dict[str, Any]] = [
        *deltas,
        {
            "type": "response.output_text.done",
            "sequence_number": len(deltas),
            "item_id": "msg_done_oversized",
            "output_index": 0,
            "content_index": 0,
            "text": "z" * (70 * 1024),
            "logprobs": [],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    list(stream)

    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    assert output[0]["content"][0]["text"] == delta * len(deltas)
    assert "z" not in output[0]["content"][0]["text"]
    assert a["telemetry.dev.capture.truncated"] is True


def test_small_terminal_responses_output_replaces_delta_truncated_output(
    memory: SimpleNamespace,
) -> None:
    delta = "y" * 1024
    deltas: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": index,
            "item_id": "msg_bounded",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
            "logprobs": [],
        }
        for index in range(70)
    ]
    events: list[dict[str, Any]] = [
        *deltas,
        {
            "type": "response.completed",
            "sequence_number": len(deltas),
            "response": responses_payload(response_id="resp_bounded"),
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    client = wrap_open_router(sync_client(handler))
    stream = cast(Any, client.responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    received = list(stream)

    assert len(received) == len(events)
    a = attrs(only_span(memory))
    assert (
        json.loads(str(a["gen_ai.output.messages"]))
        == responses_payload(response_id="resp_bounded")["output"]
    )
    assert "telemetry.dev.capture.truncated" not in a
    assert a["gen_ai.response.id"] == "resp_bounded"
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]
    assert a["gen_ai.usage.total_tokens"] == 17
    assert a["gen_ai.usage.cost"] == 0.002


def test_oversized_terminal_responses_output_preserves_bounded_partial(
    memory: SimpleNamespace,
) -> None:
    delta = "y" * 1024
    deltas: list[dict[str, Any]] = [
        {
            "type": "response.output_text.delta",
            "sequence_number": index,
            "item_id": "msg_oversized",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
            "logprobs": [],
        }
        for index in range(20)
    ]
    terminal = responses_payload(response_id="resp_oversized")
    terminal["output"] = [
        {
            "id": "msg_terminal",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "z" * (70 * 1024), "annotations": []}],
        }
    ]
    events: list[dict[str, Any]] = [
        *deltas,
        {
            "type": "response.completed",
            "sequence_number": len(deltas),
            "response": terminal,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    stream = cast(Any, wrap_open_router(sync_client(handler)).responses.send)(
        model="openai/gpt-4o-mini", input="long answer", stream=True
    )
    list(stream)

    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    assert output[0]["content"][0]["text"] == delta * len(deltas)
    assert "z" not in output[0]["content"][0]["text"]
    assert a["telemetry.dev.capture.truncated"] is True
    assert a["gen_ai.response.id"] == "resp_oversized"


def test_embeddings_generate_maps_usage_without_output(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(embeddings_payload())

    client = wrap_open_router(sync_client(handler))
    result = client.embeddings.generate(model="openai/text-embedding-3-small", input="embed me")

    assert not isinstance(result, str)
    assert result.data[0].embedding == [0.1, 0.2]
    span = only_span(memory)
    assert span.name == "embeddings openai/text-embedding-3-small"
    a = attrs(span)
    assert a["gen_ai.operation.name"] == "embeddings"
    assert a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.request.model"] == "openai/text-embedding-3-small"
    assert a["gen_ai.response.model"] == "openai/text-embedding-3-small"
    assert a["gen_ai.response.id"] == "embed_123"
    assert a["gen_ai.input.messages"] == "embed me"
    assert a["gen_ai.usage.input_tokens"] == 6
    assert a["gen_ai.usage.total_tokens"] == 6
    assert a["gen_ai.usage.text.input_tokens"] == 1
    assert a["gen_ai.usage.image.input_tokens"] == 2
    assert a["gen_ai.usage.audio.input_tokens"] == 3
    assert a["gen_ai.usage.cost"] == 0.0001
    assert "gen_ai.output.messages" not in a


async def test_embeddings_generate_async_maps_usage(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return json_response(embeddings_payload())

    client = wrap_open_router(async_client(handler))
    result = await client.embeddings.generate_async(
        model="openai/text-embedding-3-small", input="embed me"
    )

    assert not isinstance(result, str)
    assert result.data[0].embedding == [0.1, 0.2]
    a = attrs(only_span(memory))
    assert a["gen_ai.operation.name"] == "embeddings"
    assert a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.response.id"] == "embed_123"
    assert a["gen_ai.usage.total_tokens"] == 6
    assert "gen_ai.output.messages" not in a


def transport_failure_client() -> OpenRouter:
    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("transport exploded")

    return wrap_open_router(
        OpenRouter(
            api_key="test",
            server_url="https://api.test",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
    )


@pytest.mark.parametrize(
    ("operation", "span_name"),
    [
        ("chat", "chat openai/gpt-4o-mini"),
        ("responses", "chat openai/gpt-4o-mini"),
        ("embeddings", "embeddings openai/text-embedding-3-small"),
    ],
)
def test_request_failure_records_error_span(
    memory: SimpleNamespace, operation: str, span_name: str
) -> None:
    client = transport_failure_client()
    calls: dict[str, Callable[[], Any]] = {
        "chat": lambda: client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES),
        "responses": lambda: client.responses.send(model="openai/gpt-4o-mini", input="fail"),
        "embeddings": lambda: client.embeddings.generate(
            model="openai/text-embedding-3-small", input="embed me"
        ),
    }

    with pytest.raises(RuntimeError, match="transport exploded"):
        calls[operation]()

    span = only_span(memory)
    assert span.name == span_name
    assert span.status.status_code == StatusCode.ERROR
    assert attrs(span)["error.type"] == "RuntimeError"
    event_attrs = dict(next(iter(span.events)).attributes or {})
    assert event_attrs["exception.message"] == "transport exploded"


@pytest.mark.parametrize(
    ("operation", "span_name"),
    [
        ("chat", "chat openai/gpt-4o-mini"),
        ("responses", "chat openai/gpt-4o-mini"),
        ("embeddings", "embeddings openai/text-embedding-3-small"),
    ],
)
async def test_async_request_failure_records_error_span(
    memory: SimpleNamespace, operation: str, span_name: str
) -> None:
    client = transport_failure_client()
    calls: dict[str, Callable[[], Coroutine[Any, Any, Any]]] = {
        "chat": lambda: client.chat.send_async(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES),
        "responses": lambda: client.responses.send_async(model="openai/gpt-4o-mini", input="fail"),
        "embeddings": lambda: client.embeddings.generate_async(
            model="openai/text-embedding-3-small", input="embed me"
        ),
    }

    with pytest.raises(RuntimeError, match="transport exploded"):
        await calls[operation]()

    span = only_span(memory)
    assert span.name == span_name
    assert span.status.status_code == StatusCode.ERROR
    assert attrs(span)["error.type"] == "RuntimeError"


def test_wrap_open_router_and_instrument_openrouter_parity(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    wrapped = wrap_open_router(sync_client(handler))
    wrapped.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    instrument_openrouter()
    global_client = sync_client(handler)
    global_client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    wrapped_span, global_span = memory.span_exporter.get_finished_spans()
    assert wrapped_span.name == global_span.name == "chat openai/gpt-4o-mini"
    assert attrs(wrapped_span) == attrs(global_span)


def test_wrap_open_router_is_idempotent(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    client = sync_client(handler)
    wrap_open_router(client)
    wrap_open_router(client)
    client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert len(memory.span_exporter.get_finished_spans()) == 1


def test_instrument_openrouter_is_idempotent(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    instrument_openrouter()
    instrument_openrouter()
    client = sync_client(handler)
    client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert len(memory.span_exporter.get_finished_spans()) == 1


def test_uninstrument_openrouter_restores_originals(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    originals = [
        (Chat, "send"),
        (Chat, "send_async"),
        (Responses, "send"),
        (Responses, "send_async"),
        (Embeddings, "generate"),
        (Embeddings, "generate_async"),
    ]
    before = {target: getattr(cls, name) for cls, name in originals for target in [(cls, name)]}

    instrument_openrouter()
    uninstrument_openrouter()

    for cls, name in originals:
        assert getattr(cls, name) is before[(cls, name)]
    client = sync_client(handler)
    result = client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert result.id == "gen_123"
    assert len(memory.span_exporter.get_finished_spans()) == 0


def test_fail_open_without_telemetry_init() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_payload())

    client = wrap_open_router(sync_client(handler))
    result = client.chat.send(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    assert result.id == "gen_123"
    assert telemetry_dev.get_client() is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_does_not_wait_for_an_install_lock_that_a_thread_of_the_parent_held() -> (
    None
):
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        # A private name: the test must hold the real install lock across the fork.
        with telemetry_dev_openrouter._install_lock:  # pyright: ignore[reportPrivateUsage]
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(10)
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                # The holder thread does not exist here, so this must not wait for it.
                uninstrument_openrouter()
                code = 0
            finally:
                # The child must not return into pytest.
                os._exit(code)
    finally:
        release.set()
    holder.join(10)
    # A child that waits for the lock fails the test instead of hanging the suite.
    deadline = time.monotonic() + 10
    while (waited := os.waitpid(pid, os.WNOHANG)) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("The forked process did not end in 10 s")
        time.sleep(0.01)
    assert os.waitstatus_to_exitcode(waited[1]) == 0


def test_chat_send_records_the_offered_tools(memory: SimpleNamespace) -> None:
    parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
    client = wrap_open_router(sync_client(lambda _request: json_response(chat_payload())))
    client.chat.send(
        model="openai/gpt-4o-mini",
        messages=CHAT_MESSAGES,
        tools=cast(
            Any,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Weather",
                        "parameters": parameters,
                    },
                }
            ],
        ),
    )

    assert json.loads(str(attrs(only_span(memory))["gen_ai.tool.definitions"])) == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Weather",
            "parameters": parameters,
        }
    ]
