from __future__ import annotations

import asyncio
import gc
import importlib
import json
import os
import signal
import threading
import time
import tracemalloc
import types
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping, Sequence
from io import StringIO
from operator import attrgetter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import conftest
import openai
import pytest
import telemetry_dev
from conftest import STREAM_LIMIT
from openai import AsyncOpenAI, OpenAI
from openai._legacy_response import LegacyAPIResponse
from openai.resources.audio.speech import AsyncSpeech, Speech
from openai.resources.audio.transcriptions import AsyncTranscriptions, Transcriptions
from openai.resources.audio.translations import AsyncTranslations, Translations
from openai.resources.batches import AsyncBatches, Batches
from openai.resources.chat.completions.completions import AsyncCompletions, Completions
from openai.resources.embeddings import AsyncEmbeddings, Embeddings
from openai.resources.images import AsyncImages, Images
from openai.resources.responses.responses import AsyncResponses, Responses
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

import telemetry_dev_openai
from telemetry_dev_openai import instrument_openai, uninstrument_openai, wrap_openai

if TYPE_CHECKING:
    import httpx2 as httpx
else:
    # openai 3.x is built on httpx2 and rejects httpx clients; 2.x uses httpx.
    _sdk_http = importlib.import_module("openai._base_client")
    httpx = getattr(_sdk_http, "httpx2", None) or _sdk_http.httpx

SyncHandler = Callable[[httpx.Request], httpx.Response]
AsyncHandler = Callable[[httpx.Request], Coroutine[Any, Any, httpx.Response]]


def assert_stream_transport_error(error: BaseException, message: str) -> None:
    # openai 3.x wraps a mid-stream transport failure in APIConnectionError; 2.x re-raises it.
    if openai.__version__.startswith("2."):
        transport = error
    else:
        assert type(error) is openai.APIConnectionError
        transport = error.__cause__
    assert type(transport) is httpx.ReadError
    assert str(transport) == message


# A value that no capture keeps whole; built once, since it is 16 MiB.
OVERSIZED_TEXT = "x" * (telemetry_dev.MAX_RECORD_BYTES + 1)

CHAT_MESSAGES: list[dict[str, str]] = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Say hi"},
]


def only_span(env: SimpleNamespace) -> ReadableSpan:
    spans = env.span_exporter.get_finished_spans()
    assert len(spans) == 1
    return spans[0]


def attrs(span: ReadableSpan) -> dict[str, object]:
    return dict(span.attributes or {})


@pytest.mark.parametrize("async_mode", [False, True])
async def test_response_mapping_failure_returns_provider_result_and_marks_capture(
    make: Any, async_mode: bool
) -> None:
    errors: list[BaseException] = []
    memory = make(on_error=errors.append)
    mapping_error = RuntimeError("mapping failed")
    provider_result = object()

    def request_mapper(_params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        return "chat gpt-4o", {"type": "generation", "model": "gpt-4o"}

    def response_mapper(_response: Any) -> dict[str, Any]:
        raise mapping_error

    def provider(_resource: object | None) -> str:
        return "openai"

    if async_mode:

        async def async_original(**_kwargs: Any) -> object:
            return provider_result

        wrapper = vars(telemetry_dev_openai)["_wrap_async"](
            async_original, "chat", request_mapper, response_mapper, provider, False
        )
        result = await wrapper(model="gpt-4o")
    else:

        def sync_original(**_kwargs: Any) -> object:
            return provider_result

        wrapper = vars(telemetry_dev_openai)["_wrap_sync"](
            sync_original, "chat", request_mapper, response_mapper, provider, False
        )
        result = wrapper(model="gpt-4o")

    assert result is provider_result
    assert errors == [mapping_error]
    assert attrs(only_span(memory))["telemetry.dev.capture.truncated"] is True


def small_chat_budget(max_bytes: int, reserve_output_list: bool = False) -> Any:
    budget = telemetry_dev.CaptureBudget(max_bytes, 1_000)
    if reserve_output_list:
        budget.accept([])
    return budget


def request_json(request: httpx.Request) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(request.content.decode("utf-8")))


def json_response(data: Mapping[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=data, headers={"Content-Type": "application/json"})


def sse_response(events: Sequence[Mapping[str, Any]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    body += "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})


def named_sse_response(events: Sequence[tuple[str, Mapping[str, Any]]]) -> httpx.Response:
    body = "".join(f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in events)
    body += "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})


class FailingSyncByteStream(httpx.SyncByteStream):
    def __init__(self, first_chunk: bytes, message: str) -> None:
        self._first_chunk = first_chunk
        self._message = message

    def __iter__(self) -> Iterator[bytes]:
        yield self._first_chunk
        raise httpx.ReadError(self._message)


class FailingAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, first_chunk: bytes, message: str) -> None:
        self._first_chunk = first_chunk
        self._message = message

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first_chunk
        raise httpx.ReadError(self._message)


class CloseFailingSyncByteStream(httpx.SyncByteStream):
    def __init__(self, body: bytes, error: Exception) -> None:
        self._body = body
        self._error = error

    def __iter__(self) -> Iterator[bytes]:
        yield self._body

    def close(self) -> None:
        raise self._error


class CloseFailingAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes, error: Exception) -> None:
        self._body = body
        self._error = error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._body

    async def aclose(self) -> None:
        raise self._error


class UnencodableText(str):
    def encode(self, encoding: str = "utf-8", errors: str = "strict") -> bytes:
        raise AssertionError("capture must not encode the complete transcript")


def failing_sync_sse_response(event: Mapping[str, Any], message: str) -> httpx.Response:
    first_chunk = f"data: {json.dumps(event)}\n\n".encode()
    return httpx.Response(
        200,
        stream=FailingSyncByteStream(first_chunk, message),
        headers={"Content-Type": "text/event-stream"},
    )


def failing_async_sse_response(event: Mapping[str, Any], message: str) -> httpx.Response:
    first_chunk = f"data: {json.dumps(event)}\n\n".encode()
    return httpx.Response(
        200,
        stream=FailingAsyncByteStream(first_chunk, message),
        headers={"Content-Type": "text/event-stream"},
    )


def sync_client(handler: SyncHandler) -> OpenAI:
    return OpenAI(
        api_key="test",
        base_url="https://api.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def async_client(handler: AsyncHandler) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test",
        base_url="https://api.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def chat_completion(
    *,
    choices: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl_123",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-2024-08-06",
        "choices": choices
        or [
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
                "cached_tokens": 6,
                "cached_tokens_details": {
                    "text_tokens": 1,
                    "image_tokens": 2,
                    "audio_tokens": 3,
                },
            },
            "completion_tokens_details": {
                "reasoning_tokens": 2,
                "text_tokens": 5,
                "audio_tokens": 2,
            },
        },
    }


def chat_stream_events() -> list[dict[str, Any]]:
    return [
        {
            "id": "chatcmpl_stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}}],
        },
        {
            "id": "chatcmpl_stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [{"index": 0, "delta": {"content": " world"}}],
        },
        {
            "id": "chatcmpl_stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl_stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    ]


def terminal_chat_stream_event() -> dict[str, Any]:
    event = chat_stream_events()[0]
    event["choices"][0]["finish_reason"] = "stop"
    return event


def oversized_chat_stream_events() -> list[dict[str, Any]]:
    return [
        {
            "id": "chatcmpl_bounded",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "x" * 100}}],
        }
        for _ in range(1100)
    ] + [
        {
            "id": "chatcmpl_bounded",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "not-retained"},
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "chatcmpl_bounded",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    ]


def response_payload(*, response_id: str = "resp_123", text: str = "No jokes.") -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-2024-08-06",
        "output": [
            {
                "id": "msg_123",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 13,
            "output_tokens": 4,
            "total_tokens": 17,
            "input_tokens_details": {
                "cached_tokens": 6,
                "cached_tokens_details": {
                    "text_tokens": 1,
                    "image_tokens": 2,
                    "audio_tokens": 3,
                },
            },
            "output_tokens_details": {"reasoning_tokens": 1},
        },
    }


def embeddings_payload() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 6, "total_tokens": 6},
    }


class ParsedAnswer(BaseModel):
    answer: str


def test_image_generation_is_media_span_without_binary_capture(memory: SimpleNamespace) -> None:
    client = wrap_openai(
        sync_client(lambda _request: json_response({"created": 1, "data": [{"b64_json": "AAAA"}]}))
    )

    response = client.images.generate(model="gpt-image-1", prompt="A telemetry graph")

    assert response.data
    a = attrs(only_span(memory))
    assert a["gen_ai.operation.name"] == "generate_content"
    assert a["gen_ai.output.type"] == "image"
    assert a["gen_ai.request.model"] == "gpt-image-1"
    assert "AAAA" not in json.dumps(a)


def test_responses_capture_recursively_omits_binary_media(memory: SimpleNamespace) -> None:
    responses_request = vars(telemetry_dev_openai)["_responses_request"]
    responses_response = vars(telemetry_dev_openai)["_responses_response"]
    _, request = responses_request(
        {
            "model": "gpt-4.1",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "INPUT_AUDIO", "format": "wav"},
                        },
                        {"type": "input_image", "image_url": "data:image/png;base64,INPUT_IMAGE"},
                        {"type": "input_image", "image_url": "https://example.com/image.png"},
                        {"type": "input_file", "file_data": "INPUT_FILE", "filename": "report.pdf"},
                    ],
                }
            ],
        }
    )
    response = responses_response(
        {
            "status": "completed",
            "output": [
                {"type": "output_audio", "data": "OUTPUT_AUDIO", "transcript": "hello"},
                {"type": "image_generation_call", "result": "IMAGE_RESULT", "status": "completed"},
            ],
        }
    )

    captured = json.dumps({"request": request, "response": response})
    assert "INPUT_AUDIO" not in captured
    assert "INPUT_IMAGE" not in captured
    assert "INPUT_FILE" not in captured
    assert "OUTPUT_AUDIO" not in captured
    assert "IMAGE_RESULT" not in captured
    assert "https://example.com/image.png" in captured
    assert "hello" in captured


def test_chat_capture_recursively_omits_binary_media(memory: SimpleNamespace) -> None:
    chat_request = vars(telemetry_dev_openai)["_chat_request"]
    chat_response = vars(telemetry_dev_openai)["_chat_response"]
    _, request = chat_request(
        {
            "model": "gpt-4o-audio-preview",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "INPUT_AUDIO", "format": "wav"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,INPUT_IMAGE"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        },
                    ],
                }
            ],
        }
    )
    response = chat_response(
        {
            "id": "chatcmpl_media",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "spoken reply",
                        "audio": {
                            "id": "audio_1",
                            "data": "OUTPUT_AUDIO",
                            "transcript": "spoken reply",
                        },
                    },
                }
            ],
        }
    )

    captured = json.dumps({"request": request, "response": response})
    assert "INPUT_AUDIO" not in captured
    assert "INPUT_IMAGE" not in captured
    assert "OUTPUT_AUDIO" not in captured
    assert "https://example.com/image.png" in captured
    assert "spoken reply" in captured


def test_disabled_responses_capture_does_not_read_values(make: Any) -> None:
    reads: list[str] = []

    class Counting(dict[str, Any]):
        def items(self) -> Any:
            reads.append("items")
            return super().items()

    make(capture_input=False, capture_output=False)
    responses_request = vars(telemetry_dev_openai)["_responses_request"]
    responses_response = vars(telemetry_dev_openai)["_responses_response"]

    _, request = responses_request({"model": "gpt-4.1", "input": Counting(text="x")})
    response = responses_response({"status": "completed", "output": Counting(text="y")})

    assert request["input"] is None
    assert response["output"] is None
    assert reads == []


def test_streamed_image_edit_maps_aggregate_output_tokens_to_image(memory: SimpleNamespace) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return sse_response(
            [
                {
                    "type": "image_edit.completed",
                    "usage": {"input_tokens": 4, "output_tokens": 9, "total_tokens": 13},
                }
            ]
        )

    client = wrap_openai(sync_client(handler))
    stream = cast(Any, client.images.edit)(
        image=b"image",
        prompt="Add telemetry",
        model="gpt-image-1",
        stream=True,
    )

    assert [event.type for event in stream] == ["image_edit.completed"]
    span = only_span(memory)
    assert span.name == "image gpt-image-1"
    assert attrs(span)["gen_ai.usage.image.output_tokens"] == 9


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        # A RateLimitError whose code says the account is out of quota, not rate limited.
        (429, "insufficient_quota", "insufficient_quota"),
        (400, "context_length_exceeded", "context_length_exceeded"),
        # Without a code, the class name is specific enough.
        (500, None, "InternalServerError"),
        # A numeric code, such as Z.ai's 1302 rate limit or OpenRouter's 429, names less.
        (429, "1302", "RateLimitError"),
        (429, 429, "RateLimitError"),
    ],
)
def test_api_error_records_the_provider_error_code(
    memory: SimpleNamespace, status: int, code: str | int | None, expected: str
) -> None:
    body = {"error": {"message": "failed", "type": "error", "code": code}}
    client = wrap_openai(sync_client(lambda _request: httpx.Response(status, json=body)))

    with pytest.raises(openai.APIStatusError):
        client.chat.completions.create(model="gpt-x", messages=cast(Any, CHAT_MESSAGES))

    assert attrs(only_span(memory))["error.type"] == expected


@pytest.mark.parametrize("completed", [True, False])
def test_image_stream_is_flagged_only_without_a_terminal_event(
    memory: SimpleNamespace, completed: bool
) -> None:
    events: list[dict[str, Any]] = [
        {"type": "image_generation.partial_image", "b64_json": "QQ==", "partial_image_index": 0}
    ]
    if completed:
        events.append(
            {
                "type": "image_generation.completed",
                "b64_json": "QQ==",
                "usage": {"input_tokens": 4, "output_tokens": 9, "total_tokens": 13},
            }
        )
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    stream = cast(Any, client.images.generate)(
        model="gpt-image-1", prompt="otter", stream=True, partial_images=1
    )

    assert len(list(stream)) == len(events)
    a = attrs(only_span(memory))
    if completed:
        assert "telemetry.dev.capture.truncated" not in a
    else:
        assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("exit_kind", ["clean", "body_error", "delegated_error"])
async def test_media_stream_context_exit_ends_the_span_once(
    memory: SimpleNamespace, async_mode: bool, exit_kind: str
) -> None:
    # A non-terminal event leaves the span open, so only the context exit can end it.
    event = {"type": "image_edit.partial_image", "b64_json": "QQ==", "partial_image_index": 0}
    error = {
        "clean": None,
        "body_error": ValueError("body failed"),
        "delegated_error": RuntimeError("exit failed"),
    }[exit_kind]

    def response() -> httpx.Response:
        if not isinstance(error, RuntimeError):
            return sse_response([event])
        body = f"data: {json.dumps(event)}\n\n".encode()
        stream = (
            CloseFailingAsyncByteStream(body, error)
            if async_mode
            else CloseFailingSyncByteStream(body, error)
        )
        return httpx.Response(200, stream=stream, headers={"Content-Type": "text/event-stream"})

    async def read_one_event() -> Any:
        edit: dict[str, Any] = {
            "image": b"image",
            "prompt": "Add telemetry",
            "model": "gpt-image-1",
            "stream": True,
        }
        if async_mode:

            async def handler(_request: httpx.Request) -> httpx.Response:
                return response()

            async with await cast(Any, wrap_openai(async_client(handler)).images.edit)(
                **edit
            ) as stream:
                assert (await stream.__anext__()).type == "image_edit.partial_image"
                if isinstance(error, ValueError):
                    raise error
            return stream
        with cast(Any, wrap_openai(sync_client(lambda _request: response())).images.edit)(
            **edit
        ) as stream:
            assert next(stream).type == "image_edit.partial_image"
            if isinstance(error, ValueError):
                raise error
        return stream

    if error is None:
        stream = await read_one_event()
        span = only_span(memory)
        assert span.status.status_code == StatusCode.UNSET
        assert attrs(span)["telemetry.dev.capture.truncated"] is True
        assert stream.response.is_closed
    else:
        with pytest.raises(type(error)) as exc_info:
            await read_one_event()
        assert exc_info.value is error
        span = only_span(memory)
        assert span.status.status_code == StatusCode.ERROR
        assert [dict(e.attributes or {})["exception.message"] for e in span.events] == [str(error)]


@pytest.mark.parametrize("async_mode", [False, True])
async def test_streaming_transcription_records_terminal_text_and_usage(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    events = [
        {
            "type": "transcript.text.segment",
            "id": "segment-1",
            "start": 0,
            "end": 1,
            "speaker": "A",
            "text": "partial",
        },
        {"type": "transcript.text.delta", "delta": "partial"},
        {
            "type": "transcript.text.done",
            "text": "complete transcript",
            "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
        },
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        received = [event.type async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        received = [event.type for event in stream]

    assert received == [event["type"] for event in events]
    span = only_span(memory)
    assert span.name == "transcription gpt-4o-transcribe"
    a = attrs(span)
    assert a["gen_ai.output.messages"] == "complete transcript"
    assert a["gen_ai.usage.text.output_tokens"] == 3
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("endpoint", ["transcriptions", "translations"])
def test_a_plain_text_transcript_is_recorded(memory: SimpleNamespace, endpoint: str) -> None:
    client = wrap_openai(sync_client(lambda _request: httpx.Response(200, text="hello world")))

    transcript = getattr(client.audio, endpoint).create(
        model="whisper-1", file=("audio.wav", b"audio"), response_format="text"
    )

    assert transcript == "hello world"
    assert attrs(only_span(memory))["gen_ai.output.messages"] == "hello world"


def test_unpaired_surrogate_does_not_replace_unary_result(memory: SimpleNamespace) -> None:
    text = "before\ud800after"
    client = wrap_openai(
        sync_client(
            lambda _request: httpx.Response(
                200,
                content=json.dumps({"text": text}),
                headers={"Content-Type": "application/json"},
            )
        )
    )

    response = cast(Any, client.audio.transcriptions.create)(
        model="gpt-4o-transcribe", file=("audio.wav", b"audio")
    )

    assert response.text == text
    assert attrs(only_span(memory))["gen_ai.output.messages"] == text


@pytest.mark.parametrize("async_mode", [False, True])
async def test_unpaired_surrogate_streams_preserve_events_and_cleanup(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    text = "before\ud800after"
    events = [
        {"type": "transcript.text.delta", "delta": text},
        {"type": "transcript.text.done", "text": text},
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        received = [event async for event in stream]
        assert stream.response.is_closed
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        received = list(stream)
        assert stream.response.is_closed
        client.close()

    assert [event.type for event in received] == [event["type"] for event in events]
    assert received[-1].text == text
    assert attrs(only_span(memory))["gen_ai.output.messages"] == text


def test_streaming_transcription_terminal_text_replaces_truncated_deltas(
    memory: SimpleNamespace,
) -> None:
    events = [
        {"type": "transcript.text.delta", "delta": "x" * 70_000},
        {"type": "transcript.text.done", "text": "complete transcript"},
    ]
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    stream = cast(Any, client.audio.transcriptions.create)(
        model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
    )
    assert [event.type for event in stream] == [event["type"] for event in events]

    a = attrs(only_span(memory))
    assert a["gen_ai.output.messages"] == "complete transcript"
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
async def test_interrupted_transcription_stream_records_bounded_partial_text(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    event = {"type": "transcript.text.delta", "delta": "x" * 70_000}
    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return failing_async_sse_response(event, "interrupted")

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        with pytest.raises(Exception) as exc_info:
            _ = [item async for item in stream]
        assert_stream_transport_error(exc_info.value, "interrupted")
        await client.close()
    else:
        client = wrap_openai(
            sync_client(lambda _request: failing_sync_sse_response(event, "interrupted"))
        )
        stream = cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        with pytest.raises(Exception) as exc_info:
            list(stream)
        assert_stream_transport_error(exc_info.value, "interrupted")

    span = only_span(memory)
    output = str(attrs(span)["gen_ai.output.messages"])
    assert output == "x" * STREAM_LIMIT
    assert attrs(span)["telemetry.dev.capture.truncated"] is True


def test_non_streaming_transcription_over_the_cap_reaches_the_mask(make: Any) -> None:
    seen: list[Any] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(value)
        return value

    memory = make(max_attribute_length=1_000, mask=mask)
    transcript = "x" * 1_500
    usage = {"type": "tokens", "input_tokens": 4, "output_tokens": 7, "total_tokens": 11}
    client = wrap_openai(
        sync_client(lambda _request: json_response({"text": transcript, "usage": usage}))
    )

    cast(Any, client.audio.transcriptions.create)(
        model="gpt-4o-transcribe", file=("audio.wav", b"audio")
    )

    a = attrs(only_span(memory))
    assert seen == [transcript]
    assert len(str(a["gen_ai.output.messages"])) == 1_000
    assert str(a["gen_ai.output.messages"]).endswith("...[truncated]")
    assert "telemetry.dev.capture.truncated" not in a
    assert a["gen_ai.usage.text.output_tokens"] == 7


@pytest.mark.parametrize(
    ("max_attribute_length", "redact", "expected"),
    [(1_000, False, "東" * 400), (1_000, True, "[redacted]"), (0, False, None)],
)
def test_chat_stream_configured_cap_applies_after_the_mask(
    make: Any, max_attribute_length: int, redact: bool, expected: str | None
) -> None:
    def mask(value: Any, _context: Any) -> Any:
        return [{"role": "assistant", "content": "[redacted]"}] if redact else value

    memory = make(max_attribute_length=max_attribute_length, mask=mask)
    content = "x" * 5_000 if redact else "東" * 400
    events: list[dict[str, Any]] = [
        {
            "id": "chatcmpl_cap",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}],
        }
    ]
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    list(
        cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
    )

    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    if expected is None:
        assert a.get("gen_ai.output.messages", "") == ""
    else:
        assert json.loads(str(a["gen_ai.output.messages"]))[0]["content"] == expected


def test_many_small_transcript_deltas_are_not_item_capped(memory: SimpleNamespace) -> None:
    events = [{"type": "transcript.text.delta", "delta": "x"} for _ in range(2_000)]
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    list(
        cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
    )

    assert attrs(only_span(memory))["gen_ai.output.messages"] == "x" * 2_000


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_complete_transcript_above_the_chat_stream_budget_is_kept(
    make: Any, streaming: bool, masked: bool
) -> None:
    def identity_mask(value: Any, _context: Any) -> Any:
        return value

    # Alone in the stream budget, a stream keeps up to MAX_RECORD_BYTES, past the bound that
    # make() sets for the other tests.
    assert conftest.other_stream is not None
    conftest.other_stream.release()
    memory = make(mask=identity_mask) if masked else make()
    transcript = "x" * 55_000

    def handler(_request: httpx.Request) -> httpx.Response:
        if streaming:
            return sse_response(
                [
                    {"type": "transcript.text.delta", "delta": transcript},
                    {"type": "transcript.text.done", "text": transcript},
                ]
            )
        return json_response({"text": transcript})

    client = wrap_openai(sync_client(handler))
    result = cast(Any, client.audio.transcriptions.create)(
        model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=streaming
    )
    if streaming:
        list(result)

    a = attrs(only_span(memory))
    assert a["gen_ai.output.messages"] == transcript
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("kind", ["responses", "transcription"])
@pytest.mark.parametrize("masked", [False, True])
async def test_complete_streams_are_not_flagged_incomplete(
    make: Any, async_mode: bool, kind: str, masked: bool
) -> None:
    def identity_mask(value: Any, _context: Any) -> Any:
        return value

    memory = make(mask=identity_mask) if masked else make()
    completed = response_payload(response_id="resp_done", text="done")
    if kind == "responses":
        in_progress: dict[str, Any] = {**completed, "status": "in_progress", "output": []}
        events: list[dict[str, Any]] = [
            {"type": "response.created", "response": in_progress},
            {"type": "response.completed", "response": completed},
        ]
    else:
        events = [
            {"type": "transcript.text.delta", "delta": "partial"},
            {"type": "transcript.text.done", "text": "complete transcript"},
        ]

    async def create_async(client: Any) -> Any:
        if kind == "responses":
            return await client.responses.create(model="gpt-4.1", input="x", stream=True)
        return await client.audio.transcriptions.create(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )

    def create_sync(client: Any) -> Any:
        if kind == "responses":
            return client.responses.create(model="gpt-4.1", input="x", stream=True)
        return client.audio.transcriptions.create(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        delivered = [item async for item in await create_async(client)]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        delivered = list(create_sync(client))

    assert len(delivered) == len(events)
    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    if kind == "responses":
        assert json.loads(str(a["gen_ai.output.messages"])) == completed["output"]
    else:
        assert a["gen_ai.output.messages"] == "complete transcript"


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("ending", ["error", "close", "eof"])
@pytest.mark.parametrize("masked", [False, True])
async def test_short_transcription_stream_without_terminal_event_is_incomplete(
    make: Any, async_mode: bool, ending: str, masked: bool
) -> None:
    def identity_mask(value: Any, _context: Any) -> Any:
        return value

    memory = make(mask=identity_mask) if masked else make()
    event = {"type": "transcript.text.delta", "delta": "partial"}

    def response() -> httpx.Response:
        if ending == "error":
            return (
                failing_async_sse_response(event, "interrupted")
                if async_mode
                else failing_sync_sse_response(event, "interrupted")
            )
        return sse_response([event])

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return response()

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        assert (await stream.__anext__()).type == "transcript.text.delta"
        if ending == "error":
            with pytest.raises(Exception) as exc_info:
                await stream.__anext__()
            assert_stream_transport_error(exc_info.value, "interrupted")
        elif ending == "close":
            await stream.close()
        else:
            assert [item async for item in stream] == []
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: response()))
        stream = cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )
        assert next(stream).type == "transcript.text.delta"
        if ending == "error":
            with pytest.raises(Exception) as exc_info:
                next(stream)
            assert_stream_transport_error(exc_info.value, "interrupted")
        elif ending == "close":
            stream.close()
        else:
            assert list(stream) == []

    a = attrs(only_span(memory))
    assert a.get("gen_ai.output.messages") == (None if masked else "partial")
    assert a["telemetry.dev.capture.truncated"] is True


def test_terminal_transcription_capture_is_incrementally_bounded() -> None:
    mapper = vars(telemetry_dev_openai)["_media_stream_event_fields"]

    fields = mapper(
        SimpleNamespace(type="transcript.text.done", text=UnencodableText("ééé")),
        vars(telemetry_dev_openai)["_text_media_response"],
        True,
        telemetry_dev.CaptureBudget(5),
    )

    assert fields["output"] == "éé"
    assert fields["attributes"]["telemetry.dev.capture.truncated"] is True


class CountedBudget(telemetry_dev.CaptureBudget):
    """Counts reads of remaining_bytes, which take the stream budget lock for a stream budget."""

    reads = 0

    @property
    def remaining_bytes(self) -> int:
        self.reads += 1
        return super().remaining_bytes


@pytest.mark.parametrize(
    ("text", "max_bytes", "kept", "kept_bytes"),
    [
        ("x" * 9_000, 9_000, "x" * 9_000, 9_000),
        ("x" * 9_000, 8_999, "x" * 8_999, 8_999),
        # The 2-byte character that crosses the bound is dropped whole.
        ("x" * 4_095 + "é" + "x", 4_096, "x" * 4_095, 4_095),
        # An unpaired surrogate costs 6 bytes; the cut falls inside the second chunk.
        ("x" * 4_096 + "\ud800" + "y", 4_102, "x" * 4_096 + "\ud800", 4_102),
        ("x" * 4_096 + "\ud800" + "y", 4_101, "x" * 4_096, 4_096),
        ("😀😀", 7, "😀", 4),
    ],
    ids=["fits", "one-over", "multibyte-over", "surrogate-fits", "surrogate-over", "astral-over"],
)
def test_capture_text_reads_the_remaining_bytes_once(
    text: str, max_bytes: int, kept: str, kept_bytes: int
) -> None:
    budget = CountedBudget(max_bytes)

    captured = vars(telemetry_dev_openai)["_capture_text"](text, budget)

    assert captured == kept
    assert budget.bytes_used == kept_bytes
    assert budget.truncated is (kept != text)
    assert budget.reads == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("capture_output", [False, True])
async def test_transcription_capture_uses_the_policy_that_created_its_span(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    async_mode: bool,
    capture_output: bool,
) -> None:
    memory = make(capture_output=capture_output)
    text_reads = 0
    original_getattribute = BaseModel.__getattribute__

    def counted_getattribute(self: BaseModel, name: str) -> Any:
        nonlocal text_reads
        if name == "text":
            text_reads += 1
        return original_getattribute(self, name)

    monkeypatch.setattr(BaseModel, "__getattribute__", counted_getattribute)

    def response() -> httpx.Response:
        # The span has started by now; a later global policy must not apply to it.
        monkeypatch.setattr(
            telemetry_dev,
            "get_client",
            lambda: SimpleNamespace(
                capture_output=not capture_output, capture_input=False, mask=None
            ),
        )
        if streaming:
            return sse_response([{"type": "transcript.text.done", "text": "sensitive transcript"}])
        return json_response({"text": "sensitive transcript"})

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return response()

        client = wrap_openai(async_client(handler))
        result = await cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=streaming
        )
        if streaming:
            _ = [event async for event in result]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: response()))
        result = cast(Any, client.audio.transcriptions.create)(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=streaming
        )
        if streaming:
            list(result)

    a = attrs(only_span(memory))
    assert a.get("gen_ai.output.messages") == ("sensitive transcript" if capture_output else None)
    assert (text_reads > 0) is capture_output
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
async def test_transcription_delta_capture_is_incrementally_bounded(
    make: Any, async_mode: bool
) -> None:
    # Another stream holds one byte of the 6, so this stream may keep 5.
    make(max_stream_bytes=6)
    ended: list[dict[str, Any]] = []
    event = SimpleNamespace(type="transcript.text.delta", delta=UnencodableText("ééé"))

    class Handle:
        capture_output = True
        capture_masked = False

        def end(self, **fields: Any) -> None:
            ended.append(fields)

    if async_mode:

        class Inner:
            def __init__(self) -> None:
                self._remaining = True

            def __aiter__(self) -> Inner:
                return self

            async def __anext__(self) -> Any:
                if not self._remaining:
                    raise StopAsyncIteration
                self._remaining = False
                return event

        stream_type = vars(telemetry_dev_openai)["_InstrumentedAsyncMediaStream"]
        stream = stream_type(
            Inner(), cast(Any, Handle()), vars(telemetry_dev_openai)["_text_media_response"]
        )
        assert await stream.__anext__() is event
        await stream.close()
    else:
        stream_type = vars(telemetry_dev_openai)["_InstrumentedMediaStream"]
        stream = stream_type(
            iter([event]), cast(Any, Handle()), vars(telemetry_dev_openai)["_text_media_response"]
        )
        assert next(stream) is event
        stream.close()

    assert ended[-1]["output"] == "éé"
    assert ended[-1]["attributes"]["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_failed_media_stream_events_record_errors(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    # The SDK raises APIError for an event with an `error` object, so a failed event
    # reaches the wrapper only with top-level code and message.
    events = [
        {"type": "image_generation.failed", "code": "provider_error", "message": "provider failed"}
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.images.generate)(
            model="gpt-image-1", prompt="otter", stream=True
        )
        received = [event.type async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.images.generate)(model="gpt-image-1", prompt="otter", stream=True)
        received = [event.type for event in stream]

    assert received == ["image_generation.failed"]
    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    assert attrs(span)["error.type"] == "provider_error"
    assert dict(span.events[0].attributes or {})["exception.message"] == (
        "provider_error: provider failed"
    )


def test_disabled_transcription_stream_capture_does_not_read_text(make: Any) -> None:
    class Event:
        type = "transcript.text.done"
        usage = SimpleNamespace(output_tokens=2)

        @property
        def text(self) -> str:
            raise AssertionError("capture-disabled output was read")

    errors: list[BaseException] = []
    memory = make(capture_output=False, on_error=errors.append)
    handle = telemetry_dev.start_span("transcription gpt-4o-transcribe", type="generation")
    stream_type = vars(telemetry_dev_openai)["_InstrumentedMediaStream"]
    stream = stream_type(
        iter([Event()]), handle, vars(telemetry_dev_openai)["_text_media_response"]
    )

    assert next(stream).type == "transcript.text.done"
    assert errors == []
    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    assert a["gen_ai.usage.text.output_tokens"] == 2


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
        return json_response(chat_completion() if api == "chat" else response_payload())

    client = wrap_openai(sync_client(handler))
    if api == "chat":
        cast(Any, client.chat.completions.create)(model="gpt-4o", messages=sent)
    else:
        cast(Any, client.responses.create)(model="gpt-4.1", input=sent)

    span = only_span(memory)
    a = attrs(span)
    assert a["gen_ai.request.model"] == ("gpt-4o" if api == "chat" else "gpt-4.1")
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
    assert ("gen_ai.input.messages" in a) is capture_input


def test_chat_completion_maps_native_messages_usage_finish_provider_and_sampling(
    memory: SimpleNamespace,
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return json_response(chat_completion())

    client = wrap_openai(sync_client(handler))
    completion = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        temperature=0.2,
        top_p=0.9,
        max_completion_tokens=64,
        stop=["END"],
        seed=7,
        frequency_penalty=0.1,
        presence_penalty=0.2,
    )

    assert completion.id == "chatcmpl_123"
    assert requests[0]["messages"] == CHAT_MESSAGES
    span = only_span(memory)
    assert span.name == "chat gpt-4o-mini"
    a = attrs(span)
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.request.model"] == "gpt-4o-mini"
    assert a["gen_ai.response.model"] == "gpt-4o-2024-08-06"
    assert a["gen_ai.response.id"] == "chatcmpl_123"
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]
    assert a["gen_ai.request.temperature"] == 0.2
    assert a["gen_ai.request.top_p"] == 0.9
    assert a["gen_ai.request.max_tokens"] == 64
    assert list(cast(Any, a["gen_ai.request.stop_sequences"])) == ["END"]
    assert a["gen_ai.request.seed"] == 7
    assert a["gen_ai.request.frequency_penalty"] == 0.1
    assert a["gen_ai.request.presence_penalty"] == 0.2
    assert a["gen_ai.usage.input_tokens"] == 11
    assert a["gen_ai.usage.output_tokens"] == 7
    assert a["gen_ai.usage.total_tokens"] == 18
    assert a["gen_ai.usage.cache_read.input_tokens"] == 6
    assert a["gen_ai.usage.reasoning.output_tokens"] == 2
    assert a["gen_ai.usage.text.cache_read.input_tokens"] == 1
    assert a["gen_ai.usage.image.cache_read.input_tokens"] == 2
    assert a["gen_ai.usage.audio.cache_read.input_tokens"] == 3
    assert a["gen_ai.usage.text.output_tokens"] == 5
    assert a["gen_ai.usage.audio.output_tokens"] == 2
    assert json.loads(str(a["gen_ai.input.messages"])) == CHAT_MESSAGES
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Telemetry works."}
    ]


def test_chat_completion_records_message_fields_the_sdk_does_not_declare(
    memory: SimpleNamespace,
) -> None:
    message = {"role": "assistant", "content": "4", "reasoning_content": "2 + 2"}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    completion = chat_completion(
        choices=[{"index": 0, "message": {**message, "images": [image]}, "finish_reason": "stop"}]
    )
    client = wrap_openai(sync_client(lambda _request: json_response(completion)))

    cast(Any, client.chat.completions.create)(model="deepseek-reasoner", messages=CHAT_MESSAGES)

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {**message, "images": [{"type": "image_url", "image_url": {}}]}
    ]


@pytest.mark.parametrize("async_mode", [False, True])
async def test_messages_and_tools_from_a_generator_are_recorded_and_sent(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    requests: list[dict[str, Any]] = []
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    params: dict[str, Any] = {
        "messages": (message for message in CHAT_MESSAGES),
        "tools": (tool for tool in tools),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return json_response(chat_completion())

    if async_mode:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            return handler(request)

        client = wrap_openai(async_client(async_handler))
        await cast(Any, client.chat.completions.create)(model="gpt-4o", **params)
        await client.close()
    else:
        client = wrap_openai(sync_client(handler))
        cast(Any, client.chat.completions.create)(model="gpt-4o", **params)

    assert requests[0]["messages"] == CHAT_MESSAGES
    assert requests[0]["tools"] == tools
    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.input.messages"])) == CHAT_MESSAGES
    assert json.loads(str(a["gen_ai.tool.definitions"])) == [{"type": "function", "name": "lookup"}]


@pytest.mark.parametrize(
    ("resource", "param", "items", "attribute"),
    [
        (
            "responses",
            "tools",
            [{"type": "function", "name": "lookup"}],
            "gen_ai.tool.definitions",
        ),
        ("embeddings", "input", ["first", "second"], "gen_ai.input.messages"),
    ],
)
def test_responses_tools_and_embeddings_input_from_a_generator_are_recorded_and_sent(
    memory: SimpleNamespace, resource: str, param: str, items: list[Any], attribute: str
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return json_response(
            embeddings_payload() if resource == "embeddings" else response_payload()
        )

    client = wrap_openai(sync_client(handler))
    getattr(client, resource).create(**{"model": "gpt-4o", param: (item for item in items)})

    assert requests[0][param] == items
    assert json.loads(str(attrs(only_span(memory))[attribute])) == items


def test_chat_completion_records_the_body_values_the_sdk_sends(memory: SimpleNamespace) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return json_response(chat_completion())

    client = wrap_openai(sync_client(handler))
    cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        temperature=openai.omit,
        extra_body={
            "model": openai.NOT_GIVEN,
            "temperature": 0.2,
            "top_p": openai.omit,
            "max_completion_tokens": 32,
        },
    )

    a = attrs(only_span(memory))
    assert requests[0]["model"] == a["gen_ai.request.model"] == "gpt-4o-mini"
    assert requests[0]["temperature"] == a["gen_ai.request.temperature"] == 0.2
    assert requests[0]["max_completion_tokens"] == a["gen_ai.request.max_tokens"] == 32
    assert "top_p" not in requests[0]
    assert "gen_ai.request.top_p" not in a


@pytest.mark.parametrize(
    ("base_url", "expected_provider"),
    [
        ("https://openrouter.ai/api/v1", "openrouter"),
        ("https://api.openrouter.ai/api/v1", "openrouter"),
        ("https://openrouter.ai./api/v1", "openrouter"),
        ("https://api.openrouter.ai./api/v1", "openrouter"),
        ("https://openrouter.ai.example.com/api/v1", "openai"),
        ("https://api.groq.com/openai/v1", "groq"),
        ("https://api.x.ai/v1", "x_ai"),
        ("https://api.deepseek.com/v1", "deepseek"),
        ("https://api.together.xyz/v1", "together_ai"),
        ("https://api.fireworks.ai/inference/v1", "fireworks_ai"),
        ("https://api.anthropic.com/v1/", "anthropic"),
        ("https://groq.com.example.org/v1", "openai"),
        ("https://anthropic.com.example.org/v1", "openai"),
        ("https://notx.ai.example.org/v1", "openai"),
        ("https://deepseek.com.evil.test/v1", "openai"),
        ("https://together.xyz.invalid/v1", "openai"),
        ("https://fireworks.ai.example.com/v1", "openai"),
    ],
)
def test_openrouter_base_url_reports_expected_provider(
    memory: SimpleNamespace,
    base_url: str,
    expected_provider: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_completion())

    client = wrap_openai(
        OpenAI(
            api_key="test",
            base_url=base_url,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
    )
    cast(Any, client.chat.completions.create)(model="openai/gpt-4o-mini", messages=CHAT_MESSAGES)

    span = only_span(memory)
    assert attrs(span)["gen_ai.provider.name"] == expected_provider


def test_wrap_openai_resolves_provider_from_current_base_url_for_each_operation(
    memory: SimpleNamespace,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return json_response(chat_completion())
        events: list[tuple[str, Mapping[str, Any]]] = [
            (
                "response.created",
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {
                        "id": "resp_dynamic_provider",
                        "status": "in_progress",
                        "output": [],
                    },
                },
            ),
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": response_payload(response_id="resp_dynamic_provider"),
                },
            ),
        ]
        return named_sse_response(events)

    client = wrap_openai(
        OpenAI(
            api_key="test",
            base_url="https://openrouter.ai/api/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
    )

    client.base_url = "https://api.openai.com/v1"
    cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
    client.base_url = "https://openrouter.ai/api/v1"
    with cast(Any, client.responses.stream)(response_id="resp_dynamic_provider") as stream:
        list(stream)

    chat_span, retrieve_span = memory.span_exporter.get_finished_spans()
    assert attrs(chat_span)["gen_ai.provider.name"] == "openai"
    assert attrs(retrieve_span)["gen_ai.provider.name"] == "openrouter"


def test_chat_completion_preserves_tool_calls_and_multiple_choices(
    memory: SimpleNamespace,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = request_json(request)
        if body.get("n") == 2:
            return json_response(
                chat_completion(
                    choices=[
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "first"},
                            "finish_reason": "stop",
                        },
                        {
                            "index": 1,
                            "message": {"role": "assistant", "content": "second"},
                            "finish_reason": "length",
                        },
                    ]
                )
            )
        return json_response(
            chat_completion(
                choices=[
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_weather",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"location":"Paris"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            )
        )

    client = wrap_openai(sync_client(handler))
    cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
    cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES, n=2)

    tool_span, choices_span = memory.span_exporter.get_finished_spans()
    tool_output = json.loads(str(attrs(tool_span)["gen_ai.output.messages"]))
    assert tool_output == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location":"Paris"}',
                    },
                }
            ],
        }
    ]
    assert list(cast(Any, attrs(tool_span)["gen_ai.response.finish_reasons"])) == ["tool_calls"]
    choices_output = json.loads(str(attrs(choices_span)["gen_ai.output.messages"]))
    assert choices_output == [
        {"role": "assistant", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    assert attrs(choices_span)["gen_ai.response.finish_reasons"] == ("stop", "length")


def test_chat_streaming_injects_usage_when_opted_in_and_filters_synthetic_chunk(
    memory: SimpleNamespace,
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return sse_response(chat_stream_events())

    client = wrap_openai(sync_client(handler), inject_stream_usage=True)
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    visible_chunks = list(stream)

    assert requests[0]["stream_options"] == {"include_usage": True}
    assert len(visible_chunks) == 3
    assert all(len(chunk.choices) == 1 for chunk in visible_chunks)
    span = only_span(memory)
    a = attrs(span)
    assert a["gen_ai.response.id"] == "chatcmpl_stream"
    assert a["gen_ai.response.model"] == "gpt-4o-mini-2024-07-18"
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello world"}
    ]
    assert a["gen_ai.usage.input_tokens"] == 5
    assert a["gen_ai.usage.output_tokens"] == 2
    assert list(cast(Any, a["gen_ai.response.finish_reasons"])) == ["stop"]


def test_chat_stream_reads_fields_the_sdk_keeps_as_pydantic_extras(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunk_calls: list[float | None] = []
    original = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        chunk_calls.append(timestamp_ms)
        return original(handle, timestamp_ms)

    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    base = {
        "id": "chatcmpl_extra",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
    }
    events: list[dict[str, Any]] = [
        {
            **base,
            "choices": [{"index": 0, "delta": {"audio": {"id": "audio_1", "data": "QQ=="}}}],
        },
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_custom",
                                "type": "custom",
                                "custom": {"name": "lookup", "input": "order 42"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o", messages=CHAT_MESSAGES, stream=True
    )

    assert len(list(stream)) == len(events)
    assert len(chunk_calls) == 2
    a = attrs(only_span(memory))
    output = str(a["gen_ai.output.messages"])
    assert "lookup" in output
    assert "order 42" in output
    assert "telemetry.dev.capture.truncated" not in a


def _spoofed_and_aliased_storage(calls: list[str]) -> list[Any]:
    class Payload:
        def __get__(self, instance: Any, owner: Any) -> dict[str, Any]:
            calls.append("payload")
            return {"custom": {"input": "x"}, "text": "x"}

    class Spoofed(Payload):
        @property
        def __class__(self) -> type:  # type: ignore[override]
            calls.append("__class__")
            return types.MemberDescriptorType

        __name__ = "__pydantic_extra__"

    class SpoofedModel:
        __pydantic_extra__ = Spoofed()

    class Meta(type):
        __pydantic_extra__ = type.__dict__["__doc__"]
        __dict__ = type.__dict__["__doc__"]  # type: ignore[assignment]

    class Aliased(metaclass=Meta):
        __doc__ = Payload()  # type: ignore[assignment]

    return [SpoofedModel(), Aliased]


def test_field_reads_never_run_storage_properties() -> None:
    calls: list[str] = []

    class HostileDelta:
        @property
        def __dict__(self) -> dict[str, Any]:  # type: ignore[override]
            calls.append("__dict__")
            return {"custom": {"input": "x" * 1_000}}

        @property
        def __pydantic_extra__(self) -> dict[str, Any]:
            calls.append("__pydantic_extra__")
            return {"custom": {"input": "x" * 1_000}}

    own_field = vars(telemetry_dev_openai)["_own_field"]
    budget = telemetry_dev.CaptureBudget(max_bytes=0)

    assert own_field(HostileDelta(), "custom", budget) is None
    for hostile in _spoofed_and_aliased_storage(calls):
        assert own_field(hostile, "custom", budget) is None
    assert calls == []


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chunk_timing_excludes_control_and_empty_deltas(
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
    deltas: list[dict[str, Any]] = [
        {"role": "assistant"},
        {"content": "A"},
        {"content": None},
        {"content": ""},
        {"tool_calls": []},
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": ""}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]},
        {"function_call": {"name": "lookup", "arguments": ""}},
        {"function_call": {"name": "lookup"}},
        {"function_call": {"arguments": '{"city":'}},
        {"content": "once", "function_call": {"arguments": '"Paris"}'}},
        {"content": "B"},
        {},
    ]
    events: list[dict[str, Any]] = [
        {
            "id": "chatcmpl_timing",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": delta}],
        }
        for delta in deltas
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    if async_mode:
        async_wrapped = wrap_openai(async_client(async_handler))
        async_stream = await cast(Any, async_wrapped.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        received = [chunk async for chunk in async_stream]
        await async_wrapped.close()
    else:
        wrapped = wrap_openai(sync_client(handler))
        stream = cast(Any, wrapped.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        received = list(stream)
        wrapped.close()
    assert len(received) == len(events)
    assert len(calls) == 6


@pytest.mark.parametrize(
    ("event_type", "chunks"),
    [("response.shell_call_command.delta", 2), ("response.shell_call_output_content.delta", 0)],
)
def test_responses_chunk_timing_counts_model_generated_shell_commands(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, event_type: str, chunks: int
) -> None:
    calls: list[telemetry_dev.SpanHandle] = []
    original = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        calls.append(handle)
        return original(handle, timestamp_ms)

    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    delta = {"item_id": "shell_1", "output_index": 0, "sequence_number": 0}
    events: list[dict[str, Any]] = [
        {"type": event_type, "delta": "ls", **delta},
        {"type": event_type, "delta": "", **delta},
        {"type": event_type, "delta": " -la", **delta},
        {
            "type": "response.completed",
            "sequence_number": 1,
            "response": {"id": "resp_shell", "model": "gpt-5", "status": "completed", "output": []},
        },
    ]

    stream = cast(Any, wrap_openai(sync_client(lambda _request: sse_response(events))).responses)
    received = list(stream.create(model="gpt-5", input="List files", stream=True))

    assert len(received) == len(events)
    assert len(calls) == chunks


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chunk_receipt_time_precedes_mapping(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    clock = 12.0
    recorded: list[float] = []
    original_record = telemetry_dev.SpanHandle.record_output_chunk
    original_record_chunk = vars(telemetry_dev_openai)["_record_chat_chunk"]

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float
    ) -> telemetry_dev.SpanHandle:
        recorded.append(timestamp_ms)
        return original_record(handle, timestamp_ms)

    def perf_counter() -> float:
        return clock

    def delayed_record_chunk(*args: Any, **kwargs: Any) -> Any:
        nonlocal clock
        result = original_record_chunk(*args, **kwargs)
        clock = 47.0
        return result

    monkeypatch.setattr(time, "perf_counter", perf_counter)
    monkeypatch.setattr(telemetry_dev_openai, "_record_chat_chunk", delayed_record_chunk)
    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    events = [
        {
            "id": "chatcmpl_receipt",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"content": text}}],
        }
        for text in ["hello", " world"]
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    if async_mode:
        async_wrapped = wrap_openai(async_client(async_handler))
        async_stream = await async_wrapped.chat.completions.create(
            model="gpt-4o", messages=[], stream=True
        )
        received = [chunk async for chunk in async_stream]
        await async_wrapped.close()
    else:
        wrapped = wrap_openai(sync_client(handler))
        stream = wrapped.chat.completions.create(model="gpt-4o", messages=[], stream=True)
        received = list(stream)
        wrapped.close()
    assert len(received) == 2
    assert recorded == [12_000.0, 47_000.0]
    assert only_span(memory).status.status_code == StatusCode.UNSET


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize(
    "event_type",
    [
        "response.custom_tool_call_input",
        "response.code_interpreter_call_code",
        "response.mcp_call_arguments",
        "response.audio.transcript",
    ],
)
async def test_responses_output_timing(
    memory: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    async_mode: bool,
    interrupted: bool,
    event_type: str,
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
    output_events = [
        {"type": f"{event_type}.delta", "delta": "first"},
        {"type": f"{event_type}.delta", "delta": ""},
        {"type": f"{event_type}.delta", "delta": "second"},
        {
            "type": f"{event_type}.done",
            "input": "firstsecond",
            "code": "firstsecond",
            "arguments": "firstsecond",
        },
    ]
    events = [
        *output_events,
        {"type": "response.completed", "response": response_payload()},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    if async_mode:
        client = wrap_openai(async_client(async_handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="Run", stream=True
        )
        received = [await stream.__anext__() for _ in output_events]
        if not interrupted:
            received.extend([event async for event in stream])
        await stream.close()
        await client.close()
    else:
        client = wrap_openai(sync_client(handler))
        stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="Run", stream=True)
        received = [next(stream) for _ in output_events]
        if not interrupted:
            received.extend(stream)
        stream.close()
        client.close()

    assert len(received) == len(output_events if interrupted else events)
    assert received[0].delta == "first"
    assert received[2].delta == "second"
    assert len(calls) == 2
    assert calls[0] is calls[1]
    assert only_span(memory).status.status_code == StatusCode.UNSET


def test_chat_streaming_default_leaves_request_unchanged(memory: SimpleNamespace) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return sse_response([event for event in chat_stream_events() if event["choices"]])

    client = wrap_openai(sync_client(handler))
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    visible_chunks = list(stream)

    assert "stream_options" not in requests[0]
    assert len(visible_chunks) == 3
    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello world"}
    ]
    assert "gen_ai.usage.total_tokens" not in a


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_streaming_bounds_retained_state_without_dropping_metadata(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    source_events = oversized_chat_stream_events()
    source_content = "".join(
        cast(str, event["choices"][0]["delta"].get("content", ""))
        for event in source_events
        if event["choices"]
    )

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(source_events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(source_events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)

    assert len(delivered) == len(source_events)
    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    assert len(output) == 1
    assert output[0]["role"] == "assistant"
    assert set(output[0]) == {"role", "content"}
    content = output[0]["content"]
    assert source_content.startswith(content)
    assert len(content) < len(source_content)
    assert not content.endswith("not-retained")
    assert len(str(a["gen_ai.output.messages"]).encode()) <= STREAM_LIMIT
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert a["gen_ai.usage.total_tokens"] == 7
    assert a["telemetry.dev.capture.truncated"] is True


ONE_MIB = 1024 * 1024
ONE_MIB_TEXT = "x" * ONE_MIB


@pytest.mark.parametrize(
    ("kind", "length", "cut"),
    [
        ("chat", 64 * 1024, False),
        ("chat", telemetry_dev.MAX_RECORD_BYTES, True),
        ("transcription-deltas", 64 * 1024 + 1, False),
        ("transcription-done", 64 * 1024 + 1, False),
    ],
)
def test_with_the_default_bounds_a_stream_is_cut_only_at_the_record_bound(
    make: Any, kind: str, length: int, cut: bool
) -> None:
    assert conftest.other_stream is not None
    conftest.other_stream.release()
    memory = make(max_stream_bytes=64 * 1024 * 1024)
    pieces = [ONE_MIB_TEXT[: min(ONE_MIB, length - start)] for start in range(0, length, ONE_MIB)]

    if kind == "chat":
        base = {"id": "chatcmpl_long", "object": "chat.completion.chunk", "created": 1}
        events: list[dict[str, Any]] = [
            {**base, "model": "gpt-4o-mini", "choices": [{"index": 0, "delta": {"content": piece}}]}
            for piece in pieces
        ]
        events.append(
            {
                **base,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
        stream = cast(
            Any,
            wrap_openai(sync_client(lambda _request: sse_response(events))).chat.completions.create,
        )(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
    else:
        events = [{"type": "transcript.text.delta", "delta": piece} for piece in pieces]
        # Without a terminal text, the deltas the stream kept are the output.
        events.append(
            {"type": "transcript.text.done"}
            | ({"text": "".join(pieces)} if kind == "transcription-done" else {})
        )
        stream = cast(
            Any,
            wrap_openai(
                sync_client(lambda _request: sse_response(events))
            ).audio.transcriptions.create,
        )(model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True)
    assert len(list(stream)) == len(events)

    a = attrs(only_span(memory))
    output = str(a["gen_ai.output.messages"])
    text = json.loads(output)[0]["content"] if kind == "chat" else output
    # A chat chunk that does not fit is rejected whole, so the cut stream keeps 15 of 16 MiB.
    assert len(text) == (length - ONE_MIB if cut else length)
    assert set(text) == {"x"}
    assert a.get("telemetry.dev.capture.truncated") is (True if cut else None)


@pytest.mark.parametrize("kind", ["chat", "transcription"])
def test_a_stream_of_small_deltas_holds_about_the_bytes_it_is_charged(make: Any, kind: str) -> None:
    assert conftest.other_stream is not None
    conftest.other_stream.release()
    memory = make(max_stream_bytes=64 * 1024 * 1024)
    # Reads at which memory is measured, after the memory a stream takes once. No multiple of
    # 1,000, 1,024, 2,000, 2,048, 4,096, 5,000, 8,192 or 10,000 lies between them, so with
    # batches of any of these sizes, or none, the 650 deltas read between them stay separate
    # strings; with batches of 256 they are joined.
    checkpoints = (7_325, 7_975)
    event: dict[str, Any] = (
        {
            "id": "chatcmpl_small",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "abcd"}}],
        }
        if kind == "chat"
        else {"type": "transcript.text.delta", "delta": "abcd"}
    )
    client = wrap_openai(sync_client(lambda _request: sse_response([event] * checkpoints[-1])))
    if kind == "chat":
        stream: Iterator[Any] = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Say hi"}], stream=True
        )
    else:
        stream = client.audio.transcriptions.create(
            model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
        )

    held: list[int] = []
    tracemalloc.start()
    try:
        for read, _event in enumerate(stream, 1):
            if read in checkpoints:
                # What the stream does not hold, such as decoding garbage in reference cycles,
                # is freed first.
                gc.collect()
                held.append(tracemalloc.get_traced_memory()[0])
    finally:
        tracemalloc.stop()

    # Each delta is decoded into a new string and charged at least its 4 bytes. Before Python
    # 3.12, StringIO keeps each written string apart, about 15 times that, unless the deltas
    # are joined first. Measured between two reads, so that what the stream holds whatever its
    # length does not count. The allowance covers the spare room of a StringIO from Python 3.12
    # and the memory the core's accounting keeps, and what 256 waiting deltas hold, about
    # 16 KB, but not 650 more.
    charged = 4 * (checkpoints[1] - checkpoints[0])
    assert held[1] - held[0] < 1.3 * charged + 16 * 1024
    output = str(attrs(only_span(memory))["gen_ai.output.messages"])
    text = json.loads(output)[0]["content"] if kind == "chat" else output
    assert text == "abcd" * checkpoints[-1]


@pytest.mark.parametrize("handler", ["read", "interrupt"])
@pytest.mark.parametrize("step", ["append", "join", "write"])
def test_a_signal_handler_inside_a_delta_buffer_write_keeps_each_delta_once(
    step: str, handler: str
) -> None:
    # A signal handler runs on the thread it interrupts, so one that closes the stream reads
    # the buffer inside a write, and SIGINT raises KeyboardInterrupt there: here right after a
    # delta is appended, right after the waiting deltas are read to be joined onto the tail,
    # and right after text is written to the StringIO.
    buffer = telemetry_dev_openai._DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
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
    interrupted: list[tuple[int, str, int]] = []

    def write_all() -> None:
        for index, delta in enumerate(deltas):
            if index == 256:
                # Hooked once the tail holds the first batch, which a join must not lose or
                # leave for a read to write as well.
                buffer._pending = Pending()  # pyright: ignore[reportPrivateUsage]
            try:
                buffer.write(delta)
            except KeyboardInterrupt:
                interrupted.append((index, buffer.getvalue(), buffer.tell()))

    # Without a reentrant lock the read waits forever for its own thread.
    writer = threading.Thread(target=write_all, daemon=True)
    writer.start()
    writer.join(10)
    assert not writer.is_alive(), "the read inside the write waited for the lock it holds"

    text = "".join(deltas)
    assert buffer.getvalue() == text
    # The stream reads the length on every delta, without the lock or a join.
    assert buffer.tell() == len(text)
    if handler == "interrupt":
        # The write that the exception came in had taken its delta, and counted it.
        [(index, value, length)] = interrupted
        assert value == "".join(deltas[: index + 1])
        assert length == len(value)
    else:
        assert reads
        assert all(text.startswith(value) for value in reads)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
@pytest.mark.parametrize("read_first", [False, True])
def test_a_delta_buffer_locked_by_another_thread_at_a_fork_works_in_the_child(
    read_first: bool,
) -> None:
    buffer = telemetry_dev_openai._DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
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


def stream_room() -> int:
    """The bytes a new stream may keep now; STREAM_LIMIT while only conftest.other_stream holds
    stream bytes."""
    probe = telemetry_dev.CaptureBudget.for_stream()
    room = probe.max_bytes
    probe.release()
    return room


def open_stream(kind: str, events: list[dict[str, Any]]) -> Any:
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))
    if kind == "chat":
        return cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
    if kind == "responses":
        return cast(Any, client.responses.create)(model="gpt-4o", input="hi", stream=True)
    return cast(Any, client.audio.transcriptions.create)(
        model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
    )


STREAM_CALLS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "chat": ("chat.completions", "create", {"model": "gpt-4o-mini", "messages": CHAT_MESSAGES}),
    "responses": ("responses", "create", {"model": "gpt-4o", "input": "hi"}),
    "retrieve": ("responses", "retrieve", {"response_id": "resp_123"}),
    "transcription": (
        "audio.transcriptions",
        "create",
        {"model": "gpt-4o-transcribe", "file": ("audio.wav", b"audio")},
    ),
}


def kept_then_ending_events(kind: str) -> list[dict[str, Any]]:
    """Events whose first one keeps output and whose last one ends the span."""
    if kind == "chat":
        return chat_stream_events()
    if kind in ("responses", "retrieve"):
        return [
            {"type": "response.in_progress", "response": response_payload(text="Hello")},
            {"type": "response.completed", "response": response_payload(text="Hello world")},
        ]
    return [
        {"type": "transcript.text.delta", "delta": "Hello"},
        {"type": "transcript.text.done", "text": "Hello world"},
    ]


@pytest.mark.parametrize("kind", ["chat", "responses", "transcription"])
def test_a_stream_whose_span_ended_returns_its_bytes(memory: SimpleNamespace, kind: str) -> None:
    stream = open_stream(kind, kept_then_ending_events(kind))
    next(stream)
    assert stream_room() < STREAM_LIMIT

    list(stream)

    # The stream is still referenced, so only the span end can have returned its bytes, and the
    # next stream gets the whole room again.
    assert len(memory.span_exporter.get_finished_spans()) == 1
    assert stream_room() == STREAM_LIMIT


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("kind", ["chat", "responses", "transcription"])
async def test_a_stream_returns_its_bytes_when_ending_its_span_raises(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, async_mode: bool, kind: str
) -> None:
    original_end = telemetry_dev.SpanHandle.end

    def end(handle: telemetry_dev.SpanHandle, *args: Any, **kwargs: Any) -> None:
        original_end(handle, *args, **kwargs)
        raise RuntimeError("span end failed")

    monkeypatch.setattr(telemetry_dev.SpanHandle, "end", end)
    # Without the terminal event, the stream ends its span when its source ends.
    events = kept_then_ending_events(kind)[:1]
    room_while_held: int | None = None

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client: Any = wrap_openai(async_client(handler))
        if kind == "chat":
            stream = await client.chat.completions.create(
                model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
            )
        elif kind == "responses":
            stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        else:
            stream = await client.audio.transcriptions.create(
                model="gpt-4o-transcribe", file=("audio.wav", b"audio"), stream=True
            )
        await stream.__anext__()
        room_while_held = stream_room()
        with pytest.raises(RuntimeError, match="span end failed"):
            await stream.__anext__()
        await client.close()
    else:
        stream = open_stream(kind, events)
        next(stream)
        room_while_held = stream_room()
        with pytest.raises(RuntimeError, match="span end failed"):
            next(stream)

    assert room_while_held < STREAM_LIMIT
    assert len(memory.span_exporter.get_finished_spans()) == 1
    assert stream_room() == STREAM_LIMIT


def test_terminal_transcription_text_is_kept_within_the_room_of_the_stream(make: Any) -> None:
    # Another stream holds all but 1,000 bytes of the shared bound besides conftest.other_stream.
    memory = make(max_stream_bytes=STREAM_LIMIT + 1 + 1_000)
    other = telemetry_dev.CaptureBudget.for_stream()
    other.bytes_used = STREAM_LIMIT
    try:
        assert stream_room() == 1_000
        events = [{"type": "transcript.text.done", "text": "x" * 1_500}]
        assert len(list(open_stream("transcription", events))) == 1
    finally:
        other.release()

    a = attrs(only_span(memory))
    assert a["gen_ai.output.messages"] == "x" * 1_000
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("kind", ["chat", "transcription"])
def test_a_dropped_stream_returns_its_bytes_without_the_cycle_collector(
    memory: SimpleNamespace, kind: str
) -> None:
    stream = open_stream(kind, kept_then_ending_events(kind))
    # A chat stream reserves its output list when it starts. Media streams iterate without a
    # generator, so reading one event keeps the stream out of a cycle.
    if kind == "transcription":
        next(stream)
    assert stream_room() < STREAM_LIMIT

    gc.disable()
    try:
        del stream
        assert stream_room() == STREAM_LIMIT
    finally:
        gc.enable()


@pytest.mark.parametrize(
    ("kind", "events"),
    [
        (
            "responses",
            [
                {"type": "response.completed", "response": response_payload(text="Hello")},
                # Smaller than the kept output, so only the end of the stream keeps it out.
                {"type": "response.in_progress", "response": response_payload(text="y")},
            ],
        ),
        (
            "transcription",
            [
                {"type": "transcript.text.done", "text": "Hello"},
                {"type": "transcript.text.delta", "delta": "y" * 1_000},
            ],
        ),
    ],
)
def test_events_after_a_terminal_event_are_not_kept(
    memory: SimpleNamespace, kind: str, events: list[dict[str, Any]]
) -> None:
    stream = open_stream(kind, events)
    next(stream)
    assert len(memory.span_exporter.get_finished_spans()) == 1

    def kept() -> Any:
        if kind == "responses":
            return stream._retained_output, stream._output_budget.bytes_used
        return stream._text_fragments.getvalue(), stream._budget.bytes_used

    before = kept()
    next(stream)

    assert kept() == before


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("max_attribute_length", [0, 256])
async def test_chat_stream_finish_reasons_do_not_depend_on_content_limit(
    make: Any, async_mode: bool, max_attribute_length: int
) -> None:
    memory = make(max_attribute_length=max_attribute_length)
    events: list[dict[str, Any]] = [
        {
            "id": "chatcmpl_limit",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
        }
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [item async for item in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)

    assert len(delivered) == 1
    a = attrs(only_span(memory))
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    if max_attribute_length == 0:
        assert a.get("gen_ai.output.messages", "") == ""
    else:
        assert json.loads(str(a["gen_ai.output.messages"])) == [
            {"role": "assistant", "content": "Hi"}
        ]
        assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("capture_output", [False, True])
async def test_multi_choice_finish_reasons_survive_a_zero_content_limit(
    make: Any, async_mode: bool, capture_output: bool
) -> None:
    memory = make(max_attribute_length=0, capture_input=False, capture_output=capture_output)
    base = {
        "id": "chatcmpl_two",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
    }
    events: list[dict[str, Any]] = [
        {
            **base,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "first"}},
                {"index": 1, "delta": {"role": "assistant", "content": "second"}},
            ],
        },
        {
            **base,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"},
                {"index": 1, "delta": {}, "finish_reason": "length"},
            ],
        },
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [item async for item in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)

    assert len(delivered) == 2
    a = attrs(only_span(memory))
    assert a["gen_ai.response.finish_reasons"] == ("stop", "length")
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("masked", [False, True])
async def test_post_finish_content_filter_chunk_keeps_chat_stream_complete(
    make: Any, async_mode: bool, masked: bool
) -> None:
    def identity_mask(value: Any, _context: Any) -> Any:
        return value

    memory = make(mask=identity_mask) if masked else make()
    base = {"id": "chatcmpl_azure", "object": "chat.completion.chunk", "created": 1}
    events: list[dict[str, Any]] = [
        {
            **base,
            "model": "gpt-4o",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}
            ],
        },
        {
            **base,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            **base,
            "model": "",
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": None,
                    "content_filter_offsets": {
                        "check_offset": 0,
                        "start_offset": 0,
                        "end_offset": 2,
                    },
                    "content_filter_results": {"hate": {"filtered": False, "severity": "safe"}},
                }
            ],
        },
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [item async for item in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)

    assert len(delivered) == len(events)
    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert json.loads(str(a["gen_ai.output.messages"])) == [{"role": "assistant", "content": "Hi"}]


def test_chat_streaming_omits_bounded_prefix_when_mask_cannot_inspect_complete_output(
    make: Any,
) -> None:
    def mask(value: Any, _context: telemetry_dev.MaskContext) -> Any:
        return "[REDACTED]" if "SECRET" in json.dumps(value) else value

    # Another stream holds one byte, so this stream may keep 128.
    memory = make(mask=mask, max_stream_bytes=129)
    base = {
        "id": "chatcmpl_masked_stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
    }
    events: list[dict[str, Any]] = [
        {**base, "choices": [{"index": 0, "delta": {"content": "x"}}]} for _ in range(200)
    ]
    events.append(
        {
            **base,
            "choices": [{"index": 0, "delta": {"content": "SECRET"}, "finish_reason": "stop"}],
        }
    )

    stream = cast(
        Any,
        wrap_openai(sync_client(lambda _request: sse_response(events))).chat.completions.create,
    )(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)

    assert len(list(stream)) == len(events)
    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


def test_chat_streaming_omits_masked_output_without_terminal_finish_reason(make: Any) -> None:
    def mask(value: Any, _context: telemetry_dev.MaskContext) -> Any:
        return value

    memory = make(mask=mask)
    event = {
        "id": "chatcmpl_incomplete",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": "partial"}}],
    }

    stream = cast(
        Any,
        wrap_openai(sync_client(lambda _request: sse_response([event]))).chat.completions.create,
    )(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)

    assert len(list(stream)) == 1
    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_streaming_bounds_choice_state_and_keeps_every_finish_reason(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    event: dict[str, Any] = {
        "id": "chatcmpl_many_choices",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        # As many choices as one chunk may carry, so only the stream budget bounds them.
        "choices": [
            {"index": index, "delta": {}, "finish_reason": "stop"} for index in range(1_000)
        ],
    }

    if async_mode:

        async def async_handler(_request: httpx.Request) -> httpx.Response:
            return sse_response([event])

        client = wrap_openai(async_client(async_handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response([event])))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)
        client.close()

    assert len(delivered) == 1
    a = attrs(only_span(memory))
    output = json.loads(str(a["gen_ai.output.messages"]))
    finish_reasons = cast(Sequence[str], a["gen_ai.response.finish_reasons"])
    # The list costs 16 bytes and each {"role": "assistant"} 61 of the stream's bytes.
    assert len(output) == (STREAM_LIMIT - 16) // 61
    # Finish reasons have their own budget, which fits 1,000 of them.
    assert finish_reasons == ("stop",) * 1_000
    assert len(str(a["gen_ai.output.messages"]).encode()) <= STREAM_LIMIT
    assert a["telemetry.dev.capture.truncated"] is True


# A finish reason is cut to 128 characters, and the finish reasons of a stream share a budget that
# fits 1,000 records of the longest such reason: a control character escapes to 6 bytes.
LONGEST_FINISH_REASON = "\x00" * 128


def finish_reason_chunk(choices: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "chatcmpl_finish_reasons",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": choices,
    }


def finish_reason_choices(indexes: range, reason: str) -> list[dict[str, Any]]:
    return [{"index": index, "delta": {}, "finish_reason": reason} for index in indexes]


# These fill the finish-reason budget exactly.
FULL_FINISH_REASON_BUDGET = finish_reason_chunk(
    finish_reason_choices(range(1_000), LONGEST_FINISH_REASON)
)


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            [finish_reason_chunk(finish_reason_choices(range(1), "r" * 127 + "st"))],
            ("r" * 127 + "s",),
            id="long-reason-is-cut-without-a-flag",
        ),
        pytest.param(
            [
                FULL_FINISH_REASON_BUDGET,
                finish_reason_chunk(finish_reason_choices(range(1), "\x01" * 128)),
            ],
            ("\x01" * 128,) + (LONGEST_FINISH_REASON,) * 999,
            id="replacement-reclaims-bytes",
        ),
        pytest.param(
            [
                FULL_FINISH_REASON_BUDGET,
                finish_reason_chunk(finish_reason_choices(range(1_000, 1_001), "stop")),
                finish_reason_chunk(finish_reason_choices(range(1), "stop")),
                finish_reason_chunk(finish_reason_choices(range(1_000, 1_001), "stop")),
            ],
            ("stop",) + (LONGEST_FINISH_REASON,) * 999 + ("stop",),
            id="fitting-reason-clears-rejected-reason",
        ),
    ],
)
def test_chat_streaming_keeps_finish_reasons_within_their_budget(
    make: Any, events: list[dict[str, Any]], expected: tuple[str, ...]
) -> None:
    memory = make(capture_output=False)
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    list(
        cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
    )

    a = attrs(only_span(memory))
    assert a["gen_ai.response.finish_reasons"] == expected
    assert "gen_ai.output.messages" not in a
    assert "telemetry.dev.capture.truncated" not in a


def test_chat_streaming_bounds_finish_reasons_independently_of_output_capture(make: Any) -> None:
    memory = make(capture_output=False)
    # Each reason is cut to the longest one before it is counted, so 1,000 fit and one more does
    # not.
    uncut = LONGEST_FINISH_REASON + "\x00"
    events = [
        finish_reason_chunk(finish_reason_choices(range(1_000), uncut)),
        finish_reason_chunk(finish_reason_choices(range(1_000, 1_001), uncut)),
    ]
    client = wrap_openai(sync_client(lambda _request: sse_response(events)))

    list(
        cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
    )

    a = attrs(only_span(memory))
    assert a["gen_ai.response.finish_reasons"] == (LONGEST_FINISH_REASON,) * 1_000
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


def test_chat_streaming_incrementally_accounts_for_many_tiny_deltas(
    memory: SimpleNamespace,
) -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()

    for _ in range(60_000):
        implementation._record_chat_chunk(
            {"choices": [{"index": 0, "delta": {"content": "x"}}]},
            states,
            finish_reason_states,
            finish_reason_reservations,
            rejected_finish_reasons,
            output_budget,
            finish_reason_budget,
            True,
        )

    retained_content = "x" * 49_036
    assert output_budget.truncated is True
    assert states[0].content == retained_content
    assert states[0].content_fragments.getvalue() == retained_content
    assert output_budget.bytes_used == STREAM_LIMIT
    assert json.dumps(implementation._chat_output(states), separators=(",", ":")) == json.dumps(
        [{"role": "assistant", "content": retained_content}], separators=(",", ":")
    )


def test_chat_streaming_replaces_default_role_within_exact_budget(
    memory: SimpleNamespace,
) -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()

    implementation._record_chat_chunk(
        {"choices": [{"index": 0, "delta": {}}]},
        states,
        finish_reason_states,
        finish_reason_reservations,
        rejected_finish_reasons,
        output_budget,
        finish_reason_budget,
        True,
    )
    retained_content = "x" * 49_036
    implementation._record_chat_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "developer", "content": retained_content},
                }
            ]
        },
        states,
        finish_reason_states,
        finish_reason_reservations,
        rejected_finish_reasons,
        output_budget,
        finish_reason_budget,
        True,
    )

    assert output_budget.bytes_used == output_budget.max_bytes
    assert output_budget.truncated is False
    assert states[0].role == "developer"
    assert states[0].content == retained_content


def test_chat_streaming_recovers_after_rejecting_role_replacement() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = small_chat_budget(160, reserve_output_list=True)
    finish_reason_budget = small_chat_budget(160)

    for role in ("x" * 256, "developer"):
        implementation._record_chat_chunk(
            {"choices": [{"index": 0, "delta": {"role": role}}]},
            states,
            finish_reason_states,
            finish_reason_reservations,
            rejected_finish_reasons,
            output_budget,
            finish_reason_budget,
            True,
        )

    assert states[0].role == "developer"
    assert states[0].role_resolved is True
    assert output_budget.truncated is False


def test_recoverable_scalar_capture_recovers_after_item_limit_rejection() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    budget = small_chat_budget(160)
    budget.items_used = budget.max_items

    assert (
        implementation._capture_chat_string("developer", budget, "role", recoverable=True) is False
    )
    assert budget.truncated is False

    budget.items_used = 0
    assert (
        implementation._capture_chat_string("developer", budget, "role", recoverable=True) is True
    )
    assert budget.truncated is False


def test_chat_streaming_replaces_retained_scalar_after_additive_truncation() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = small_chat_budget(240, reserve_output_list=True)
    finish_reason_budget = small_chat_budget(240)

    for event in (
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "old"}]}}]},
        {"choices": [{"index": 0, "delta": {"content": "x" * 300}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "id": "new"}]},
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ):
        implementation._record_chat_chunk(
            event,
            states,
            finish_reason_states,
            finish_reason_reservations,
            rejected_finish_reasons,
            output_budget,
            finish_reason_budget,
            True,
        )

    assert implementation._chat_output(states) == [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "new"}]}
    ]
    assert output_budget.truncated is True


@pytest.mark.parametrize("field", ["id", "type", "name"])
def test_chat_streaming_reclaims_replaced_tool_call_scalars(field: str) -> None:
    implementation = cast(Any, telemetry_dev_openai)
    state = implementation._ChatChoice()
    previous = "x" * 128
    if field == "name":
        state.tool_calls[0] = {"function": {"name": previous}}
        delta = {"index": 0, "function": {"name": "replaced"}}
    else:
        state.tool_calls[0] = {field: previous}
        delta = {"index": 0, field: "replaced"}
    budget = implementation._chat_capture_budget()
    budget.bytes_used = budget.max_bytes
    budget.items_used = 10

    implementation._capture_tool_call_delta(
        state, implementation._read_tool_call_delta(delta, budget), budget
    )

    captured = (
        state.tool_calls[0]["function"]["name"] if field == "name" else state.tool_calls[0][field]
    )
    assert captured == "replaced"
    assert budget.bytes_used == budget.max_bytes - (len(previous) - len("replaced"))
    assert budget.truncated is False


def test_chat_streaming_recovers_after_rejecting_tool_call_scalar_growth() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    state = implementation._ChatChoice()
    budget = implementation._chat_capture_budget()
    initial = implementation._read_tool_call_delta({"index": 0, "id": "xxxx"}, budget)
    implementation._capture_tool_call_delta(state, initial, budget)
    budget.bytes_used = budget.max_bytes
    delta = implementation._read_tool_call_delta({"index": 0, "id": '""""'}, budget)

    implementation._capture_tool_call_delta(state, delta, budget)

    assert "id" not in state.tool_calls[0]
    assert budget.bytes_used == budget.max_bytes - 38
    assert budget.truncated is False
    assert state.unresolved_tool_scalars == {0: {"id"}}
    assert "id" not in implementation._chat_message(state)["tool_calls"][0]

    recovery = implementation._read_tool_call_delta({"index": 0, "id": "ok"}, budget)
    implementation._capture_tool_call_delta(state, recovery, budget)

    assert state.tool_calls[0]["id"] == "ok"
    assert state.unresolved_tool_scalars == {}
    assert budget.bytes_used == budget.max_bytes - 2
    assert budget.truncated is False


def test_chat_streaming_persists_function_shell_after_rejected_name() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    state = implementation._ChatChoice()
    budget = small_chat_budget(225)

    rejected = implementation._read_tool_call_delta(
        {"index": 0, "function": {"name": "x" * 256}}, budget
    )
    implementation._capture_tool_call_delta(state, rejected, budget)

    assert state.tool_calls[0]["function"] == {}
    assert state.unresolved_tool_scalars == {0: {"function.name"}}
    shell_bytes = budget.bytes_used

    recovery = implementation._read_tool_call_delta(
        {"index": 0, "function": {"name": "lookup", "arguments": "{}"}}, budget
    )
    implementation._capture_tool_call_delta(state, recovery, budget)

    assert state.tool_calls[0]["function"]["name"] == "lookup"
    assert state.tool_calls[0]["function"]["arguments"].getvalue() == "{}"
    assert state.unresolved_tool_scalars == {}
    assert budget.bytes_used > shell_bytes
    assert budget.truncated is False


def test_chat_streaming_replaces_tool_call_null_content_at_exact_budget() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = small_chat_budget(256, reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()

    implementation._record_chat_chunk(
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call"}]}}]},
        states,
        finish_reason_states,
        finish_reason_reservations,
        rejected_finish_reasons,
        output_budget,
        finish_reason_budget,
        True,
    )
    retained_content = "x" * 44
    implementation._record_chat_chunk(
        {"choices": [{"index": 0, "delta": {"content": retained_content}}]},
        states,
        finish_reason_states,
        finish_reason_reservations,
        rejected_finish_reasons,
        output_budget,
        finish_reason_budget,
        True,
    )

    assert output_budget.remaining_bytes == 0
    assert output_budget.truncated is False
    assert states[0].content == retained_content


def test_chat_streaming_does_not_retain_repeated_empty_tool_arguments() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    state = implementation._ChatChoice()
    budget = implementation._chat_capture_budget()
    delta = implementation._read_tool_call_delta(
        {"index": 0, "function": {"arguments": ""}}, budget
    )

    for _ in range(10_000):
        implementation._capture_tool_call_delta(state, delta, budget)

    assert state.tool_calls[0]["function"]["arguments"].getvalue() == ""
    assert budget.truncated is False


def test_chat_streaming_rejects_the_first_tool_argument_byte_beyond_the_budget() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    state = implementation._ChatChoice()
    budget = small_chat_budget(256)
    empty = implementation._read_tool_call_delta(
        {"index": 0, "function": {"arguments": ""}}, budget
    )
    implementation._capture_tool_call_delta(state, empty, budget)
    fitting = implementation._read_tool_call_delta(
        {
            "index": 0,
            "function": {"arguments": "x" * 78},
        },
        budget,
    )
    implementation._capture_tool_call_delta(state, fitting, budget)
    arguments = state.tool_calls[0]["function"]["arguments"]

    assert arguments.getvalue() == "x" * 78
    assert budget.remaining_bytes == 0
    assert budget.truncated is False

    overflow = implementation._read_tool_call_delta(
        {"index": 0, "function": {"arguments": "y"}}, budget
    )
    implementation._capture_tool_call_delta(state, overflow, budget)

    assert arguments.getvalue() == "x" * 78
    assert budget.truncated is True


def test_chat_streaming_marks_failed_null_content_replacement_incomplete() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    output_budget = small_chat_budget(512, reserve_output_list=True)
    finish_reason_budget = small_chat_budget(512)

    implementation._record_chat_chunk(
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call"}]}}]},
        states,
        {},
        {},
        set(),
        output_budget,
        finish_reason_budget,
        True,
    )
    assert implementation._chat_message(states[0])["content"] is None
    content = "x" * (output_budget.remaining_bytes + 1)
    implementation._record_chat_chunk(
        {"choices": [{"index": 0, "delta": {"content": content}}]},
        states,
        {},
        {},
        set(),
        output_budget,
        finish_reason_budget,
        True,
    )

    assert implementation._chat_message(states[0])["content"] is None
    assert output_budget.truncated is True


def test_chat_streaming_caps_per_chunk_choice_and_tool_call_inspection() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    choice_reads = 0
    tool_call_reads = 0

    class HostileSequence(Sequence[Any]):
        def __init__(self, values: list[Any]) -> None:
            self.values = values

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, index: int | slice) -> Any:
            if isinstance(index, slice):
                if (index.stop or len(self.values)) > 1_000:
                    raise AssertionError("inspected beyond the per-chunk limit")
                return self.values[index]
            if index >= 1_000:
                raise AssertionError("inspected beyond the per-chunk limit")
            return self.values[index]

    class CountingChoice(dict[str, Any]):
        def get(self, key: str, default: Any = None) -> Any:
            nonlocal choice_reads
            if key == "delta":
                choice_reads += 1
            return super().get(key, default)

    choices = HostileSequence(
        [
            CountingChoice(
                index=index,
                delta={"content": "beyond-limit"} if index == 1_000 else {},
            )
            for index in range(5_000)
        ]
    )
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()
    choice_update = implementation._record_chat_chunk(
        {"choices": choices},
        {},
        {},
        {},
        set(),
        output_budget,
        finish_reason_budget,
        True,
    )

    class CountingToolCall(dict[str, Any]):
        def get(self, key: str, default: Any = None) -> Any:
            nonlocal tool_call_reads
            if key == "id":
                tool_call_reads += 1
            return super().get(key, default)

    tool_calls = HostileSequence(
        [
            CountingToolCall(
                index=index,
                id=f"call-{index}",
                function={"arguments": "beyond-limit"} if index == 1_000 else None,
            )
            for index in range(5_000)
        ]
    )
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()
    tool_update = implementation._record_chat_chunk(
        {"choices": [{"index": 0, "delta": {"tool_calls": tool_calls}}]},
        {},
        {},
        {},
        set(),
        output_budget,
        finish_reason_budget,
        True,
    )

    assert choice_reads == 1_000
    assert tool_call_reads == 1_000
    assert choice_update["has_output"] is True
    assert tool_update["has_output"] is True
    assert output_budget.truncated is True


def test_chat_streaming_retains_exact_content_for_all_fragment_accumulators() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()

    for _ in range(200):
        implementation._record_chat_chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "c",
                            "refusal": "r",
                            "function_call": {"arguments": "f"},
                            "tool_calls": [{"index": 0, "function": {"arguments": "t"}}],
                        },
                    }
                ]
            },
            states,
            {},
            {},
            set(),
            output_budget,
            finish_reason_budget,
            True,
        )

    state = states[0]
    assert state.content == "c" * 200
    assert state.refusal == "r" * 200
    assert implementation._chat_message(state)["function_call"]["arguments"] == "f" * 200
    assert implementation._chat_message(state)["tool_calls"][0]["function"]["arguments"] == (
        "t" * 200
    )
    assert output_budget.items_used <= output_budget.max_items


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_streaming_reconstructs_legacy_function_calls_and_custom_tools(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    base = {
        "id": "chatcmpl_legacy",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
    }
    events: list[dict[str, Any]] = [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "function_call": {"name": "legacy_lookup", "arguments": '{"city":'},
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "custom_1",
                                "type": "custom",
                                "custom": {"name": "code_exec", "input": "print("},
                            }
                        ],
                    },
                }
            ],
        },
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "function_call": {"arguments": '"Paris"}'},
                        "tool_calls": [{"index": 0, "custom": {"input": "42)"}}],
                    },
                    "finish_reason": "stop",
                }
            ],
        },
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)

    assert [chunk.choices[0].delta.function_call.arguments for chunk in delivered] == [
        '{"city":',
        '"Paris"}',
    ]
    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "legacy_lookup", "arguments": '{"city":"Paris"}'},
            "tool_calls": [
                {
                    "id": "custom_1",
                    "type": "custom",
                    "custom": {"name": "code_exec", "input": "print(42)"},
                }
            ],
        }
    ]


def test_chat_streaming_bounds_rejected_finish_reason_indexes() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = implementation._chat_capture_budget()
    # No finish reason fits, so each one is rejected.
    finish_reason_budget = telemetry_dev.CaptureBudget(0)

    for indexes in (range(1_000), range(1_000, 1_100)):
        implementation._record_chat_chunk(
            {
                "choices": [
                    {"index": index, "delta": {}, "finish_reason": "stop"} for index in indexes
                ]
            },
            states,
            finish_reason_states,
            finish_reason_reservations,
            rejected_finish_reasons,
            output_budget,
            finish_reason_budget,
            False,
        )

    assert len(rejected_finish_reasons) == 1_000
    assert finish_reason_budget.truncated is True


def test_chat_streaming_finish_reason_budget_counts_json_escapes() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    reservations: dict[int, tuple[int, int]] = {}
    budget = implementation._chat_capture_budget()
    reason = '"\\\n'

    assert implementation._replace_finish_reason(0, reason, budget, reservations) is True
    assert reservations[0] == (98 + len(json.dumps(reason).encode()) - 2, 5)


def test_chat_streaming_rejected_replacement_invalidates_retained_finish_reason() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    reservations: dict[int, tuple[int, int]] = {}
    rejected: set[int] = set()
    output_budget = implementation._chat_capture_budget()
    finish_reason_budget = small_chat_budget(130)

    for index, reason in ((0, "x" * 20), (0, "x" * 200), (1, "stop")):
        implementation._record_chat_chunk(
            {"choices": [{"index": index, "delta": {}, "finish_reason": reason}]},
            states,
            finish_reason_states,
            reservations,
            rejected,
            output_budget,
            finish_reason_budget,
            False,
        )

    assert finish_reason_states == {1: "stop"}
    assert set(reservations) == {1}
    assert rejected == {0}


def test_chat_streaming_mapping_attribute_error_is_reported_and_marks_capture() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    errors: list[BaseException] = []

    class ThrowingMapping(dict[str, Any]):
        def get(self, key: str, default: Any = None) -> Any:
            raise AttributeError(f"cannot read {key}")

    states: dict[int, Any] = {}
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()

    update = implementation._record_chat_chunk(
        ThrowingMapping(),
        states,
        {},
        {},
        set(),
        output_budget,
        finish_reason_budget,
        True,
        errors.append,
    )

    assert update["has_output"] is False
    assert states == {}
    assert output_budget.truncated is True
    assert errors
    assert all(isinstance(error, AttributeError) for error in errors)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("failure", ["record", "classifier"])
async def test_chat_stream_instrumentation_failures_do_not_interrupt_iteration(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    async_mode: bool,
    failure: str,
) -> None:
    errors: list[BaseException] = []
    memory = make(on_error=errors.append)

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"{failure} failed")

    monkeypatch.setattr(
        telemetry_dev_openai,
        "_record_chat_chunk" if failure == "record" else "_synthetic_usage_chunk",
        fail,
    )
    events = [terminal_chat_stream_event(), terminal_chat_stream_event()]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler), inject_stream_usage=True)
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(
            sync_client(lambda _request: sse_response(events)), inject_stream_usage=True
        )
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)
        client.close()

    assert len(delivered) == 2
    assert all(chunk.id == "chatcmpl_stream" for chunk in delivered)
    assert all(chunk.model == "gpt-4o-mini-2024-07-18" for chunk in delivered)
    assert all(chunk.choices[0].delta.role == "assistant" for chunk in delivered)
    assert all(chunk.choices[0].delta.content == "Hello" for chunk in delivered)
    assert all(chunk.choices[0].finish_reason == "stop" for chunk in delivered)
    assert [str(error) for error in errors if str(error) == f"{failure} failed"] == [
        f"{failure} failed"
    ]
    assert attrs(only_span(memory))["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_stream_instrumentation_propagates_process_control_exceptions(
    memory: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    async_mode: bool,
) -> None:
    def interrupt(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(telemetry_dev_openai, "_record_chat_chunk", interrupt)
    events = [terminal_chat_stream_event()]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        with pytest.raises(KeyboardInterrupt):
            [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        with pytest.raises(KeyboardInterrupt):
            list(stream)
        client.close()

    assert attrs(only_span(memory))["telemetry.dev.capture.truncated"] is True


def test_chat_streaming_ignores_inherited_tool_call_fields_and_getters() -> None:
    implementation = cast(Any, telemetry_dev_openai)
    getter_reads = {"outer": 0, "nested": 0}

    class InheritedToolCall:
        index = 7
        id = "inherited"
        type = "function"

        @property
        def function(self) -> object:
            getter_reads["outer"] += 1
            return {"name": "inherited", "arguments": "{}"}

    class InheritedFunction:
        name = "inherited"

        @property
        def arguments(self) -> str:
            getter_reads["nested"] += 1
            return "{}"

    nested = SimpleNamespace(index=3, function=InheritedFunction())
    states: dict[int, Any] = {}
    finish_reason_states: dict[int, str] = {}
    finish_reason_reservations: dict[int, tuple[int, int]] = {}
    rejected_finish_reasons: set[int] = set()
    output_budget = implementation._chat_capture_budget(reserve_output_list=True)
    finish_reason_budget = implementation._chat_capture_budget()

    implementation._record_chat_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [InheritedToolCall(), nested]},
                }
            ]
        },
        states,
        finish_reason_states,
        finish_reason_reservations,
        rejected_finish_reasons,
        output_budget,
        finish_reason_budget,
        True,
    )

    assert implementation._chat_output(states) == [{"role": "assistant"}]
    assert getter_reads == {"outer": 0, "nested": 0}
    assert output_budget.truncated is False


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_streaming_skips_output_state_when_capture_is_disabled(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    async_mode: bool,
) -> None:
    memory = make(capture_output=False)
    implementation = cast(Any, telemetry_dev_openai)
    original_own_field = implementation._own_field
    output_reads: list[str] = []

    def counting_own_field(value: Any, name: str, *args: Any) -> Any:
        if isinstance(value, ChoiceDelta) and name == "role":
            output_reads.append(name)
        return original_own_field(value, name, *args)

    monkeypatch.setattr(implementation, "_own_field", counting_own_field)
    events = chat_stream_events()

    if async_mode:

        async def async_handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(async_handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [chunk async for chunk in stream]
        states = stream._states
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)
        states = stream._states
        client.close()

    assert len(delivered) == len(events)
    assert states == {}
    assert output_reads == []
    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert a["gen_ai.usage.total_tokens"] == 7
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_stream_clean_eof_without_finish_reason_is_incomplete_when_output_disabled(
    make: Any, async_mode: bool
) -> None:
    memory = make(capture_output=False)
    events = [
        {
            "id": "chatcmpl_partial",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "partial"}}],
        }
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        delivered = list(stream)

    assert len(delivered) == 1
    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert "gen_ai.response.finish_reasons" not in a
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_stream_uses_the_client_policy_that_created_its_span(
    make: Any, monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    def mask(value: Any, _context: telemetry_dev.MaskContext) -> Any:
        return value

    memory = make(capture_output=True, mask=mask, max_attribute_length=256)
    event = {
        "id": "chatcmpl_policy",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": "x" * 100}, "finish_reason": "stop"}],
    }

    def response() -> httpx.Response:
        # The span has started by now; a later global policy must not apply to it.
        monkeypatch.setattr(
            telemetry_dev,
            "get_client",
            lambda: SimpleNamespace(
                capture_output=False, capture_input=False, mask=None, max_attribute_length=1
            ),
        )
        return sse_response([event])

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return response()

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        _ = [chunk async for chunk in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: response()))
        list(
            cast(Any, client.chat.completions.create)(
                model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
            )
        )

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "x" * 100}
    ]
    assert "telemetry.dev.capture.truncated" not in a


def test_chat_streaming_preserves_explicit_usage_chunk(memory: SimpleNamespace) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return sse_response(chat_stream_events())

    client = wrap_openai(sync_client(handler))
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        stream=True,
        stream_options={"include_usage": True},
    )
    visible_chunks = list(stream)

    assert requests[0]["stream_options"] == {"include_usage": True}
    assert len(visible_chunks[-1].choices) == 0
    assert visible_chunks[-1].usage.total_tokens == 7
    assert attrs(only_span(memory))["gen_ai.usage.total_tokens"] == 7


def test_chat_stream_close_ends_partial_span(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events())

    client = wrap_openai(sync_client(handler))
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    first = next(stream)
    stream.close()

    assert first.choices[0].delta.content == "Hello"
    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert "gen_ai.usage.total_tokens" not in a
    assert "gen_ai.response.finish_reasons" not in a
    assert a["telemetry.dev.capture.truncated"] is True


def test_chat_stream_close_marks_truncation_when_output_capture_is_disabled(make: Any) -> None:
    memory = make(capture_output=False)
    client = wrap_openai(sync_client(lambda _request: sse_response(chat_stream_events())))
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )

    next(stream)
    stream.close()

    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert "gen_ai.response.finish_reasons" not in a
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_record_the_code_interpreter_container_with_output_capture_off(
    make: Any,
) -> None:
    memory = make(capture_output=False)

    def payload(response_id: str, container_id: str | None) -> dict[str, Any]:
        body = response_payload(response_id=response_id)
        # The container call is not the first output item, so a reader of only the first misses it.
        if container_id:
            body["output"].append(
                {
                    "id": "ci_1",
                    "type": "code_interpreter_call",
                    "status": "completed",
                    "container_id": container_id,
                    "code": "1+1",
                    "outputs": [],
                }
            )
        return body

    streamed = {
        "type": "response.completed",
        "sequence_number": 0,
        "response": payload("resp_stream", "cntr_stream"),
    }
    responses = iter(
        [
            json_response(payload("resp_plain", "cntr_plain")),
            named_sse_response([("response.completed", streamed)]),
            json_response(payload("resp_none", None)),
        ]
    )
    client = wrap_openai(sync_client(lambda _request: next(responses)))
    create = cast(Any, client.responses.create)

    create(model="gpt-4o-mini", input="Compute")
    list(create(model="gpt-4o-mini", input="Compute", stream=True))
    create(model="gpt-4o-mini", input="Compute")

    by_id = {
        attrs(span)["gen_ai.response.id"]: attrs(span)
        for span in memory.span_exporter.get_finished_spans()
    }
    assert by_id["resp_plain"]["sandbox.provider"] == "openai"
    assert by_id["resp_plain"]["sandbox.id"] == "cntr_plain"
    assert by_id["resp_stream"]["sandbox.provider"] == "openai"
    assert by_id["resp_stream"]["sandbox.id"] == "cntr_stream"
    assert "sandbox.id" not in by_id["resp_none"]
    assert "sandbox.provider" not in by_id["resp_none"]


def test_responses_create_and_stream_map_instructions_and_completed_event(
    memory: SimpleNamespace,
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request_json(request)
        requests.append(body)
        if body.get("stream") is True:
            event = {
                "type": "response.completed",
                "sequence_number": 0,
                "response": response_payload(response_id="resp_stream", text="Streamed."),
            }
            return named_sse_response([("response.completed", event)])
        return json_response(response_payload())

    client = wrap_openai(sync_client(handler))
    cast(Any, client.responses.create)(
        model="gpt-4o-mini",
        input=[{"role": "user", "content": "Tell me a joke"}],
        instructions="You must never tell jokes",
        max_output_tokens=50,
        temperature=0.3,
        top_p=0.8,
    )
    stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="stream", stream=True)
    assert [event.type for event in stream] == ["response.completed"]

    first_span, stream_span = memory.span_exporter.get_finished_spans()
    first_attrs = attrs(first_span)
    assert first_attrs["gen_ai.system_instructions"] == "You must never tell jokes"
    assert first_attrs["gen_ai.request.max_tokens"] == 50
    assert first_attrs["gen_ai.request.temperature"] == 0.3
    assert first_attrs["gen_ai.request.top_p"] == 0.8
    assert json.loads(str(first_attrs["gen_ai.input.messages"])) == [
        {"role": "user", "content": "Tell me a joke"}
    ]
    assert json.loads(str(first_attrs["gen_ai.output.messages"])) == response_payload()["output"]
    assert first_attrs["gen_ai.usage.cache_read.input_tokens"] == 6
    assert first_attrs["gen_ai.usage.reasoning.output_tokens"] == 1
    assert list(cast(Any, first_attrs["gen_ai.response.finish_reasons"])) == ["stop"]
    stream_attrs = attrs(stream_span)
    assert stream_attrs["gen_ai.response.id"] == "resp_stream"
    assert (
        json.loads(str(stream_attrs["gen_ai.output.messages"]))
        == response_payload(response_id="resp_stream", text="Streamed.")["output"]
    )
    assert isinstance(stream_attrs["gen_ai.response.time_to_first_chunk"], float)
    assert requests[1]["stream"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_existing_response_is_instrumented(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    requests: list[httpx.Request] = []

    def response(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        events: list[tuple[str, Mapping[str, Any]]] = [
            (
                "response.created",
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {"id": "resp_existing", "status": "in_progress", "output": []},
                },
            ),
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": response_payload(response_id="resp_existing", text="Streamed."),
                },
            ),
        ]
        return named_sse_response(events)

    if async_mode:

        async def handler(request: httpx.Request) -> httpx.Response:
            return response(request)

        client = wrap_openai(async_client(handler))
        async with cast(Any, client.responses.stream)(response_id="resp_existing") as stream:
            events = [event async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(response))
        with cast(Any, client.responses.stream)(response_id="resp_existing") as stream:
            events = list(stream)

    assert [event.type for event in events] == ["response.created", "response.completed"]
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/v1/responses/resp_existing"
    span = only_span(memory)
    a = attrs(span)
    assert a["gen_ai.response.id"] == "resp_existing"
    assert (
        json.loads(str(a["gen_ai.output.messages"]))
        == response_payload(
            response_id="resp_existing",
            text="Streamed.",
        )["output"]
    )


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_bounds_output_without_dropping_terminal_metadata(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    retained = response_payload(response_id="resp_bounded", text="prefix")
    retained["status"] = "in_progress"
    completed = response_payload(response_id="resp_bounded", text="x" * 70_000)

    def response() -> httpx.Response:
        events: list[tuple[str, Mapping[str, Any]]] = [
            (
                "response.created",
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": retained,
                },
            ),
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": completed,
                },
            ),
        ]
        return named_sse_response(events)

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return response()

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="bounded", stream=True
        )
        received = [event.type async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: response()))
        stream = cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="bounded", stream=True
        )
        received = [event.type for event in stream]

    assert received == ["response.created", "response.completed"]
    a = attrs(only_span(memory))
    assert a["gen_ai.response.id"] == "resp_bounded"
    assert a["gen_ai.response.model"] == "gpt-4o-2024-08-06"
    assert a["gen_ai.usage.total_tokens"] == 17
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {
            "id": "msg_123",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "prefix", "annotations": []}],
        }
    ]
    assert a["telemetry.dev.capture.truncated"] is True


def empty_created_then_oversized_terminal() -> list[tuple[str, dict[str, Any]]]:
    created = response_payload(text="")
    created["status"] = "in_progress"
    created["output"] = []
    completed = response_payload(text="x" * 70_000)
    completed["output"] = [
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": '{"q":"a"}',
            "status": "completed",
        },
        *completed["output"],
    ]
    return [
        ("response.created", {"type": "response.created", "response": created}),
        ("response.completed", {"type": "response.completed", "response": completed}),
    ]


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_does_not_report_empty_created_output_for_truncated_terminal(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    events = empty_created_then_oversized_terminal()

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return named_sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="x", stream=True
        )
        delivered = [event async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: named_sse_response(events)))
        delivered = list(
            cast(Any, client.responses.create)(model="gpt-4o-mini", input="x", stream=True)
        )

    assert len(delivered) == len(events)
    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_fitting_terminal_clears_prior_truncation(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    retained = response_payload(text="partial")
    retained["status"] = "in_progress"
    oversized = response_payload(text="x" * 70_000)
    oversized["status"] = "in_progress"
    completed = response_payload(text="final")
    events: list[tuple[str, Mapping[str, Any]]] = [
        ("response.created", {"type": "response.created", "response": retained}),
        ("response.in_progress", {"type": "response.in_progress", "response": oversized}),
        ("response.completed", {"type": "response.completed", "response": completed}),
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return named_sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="x", stream=True
        )
        delivered = [event async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: named_sse_response(events)))
        delivered = list(
            cast(Any, client.responses.create)(model="gpt-4o-mini", input="x", stream=True)
        )

    assert len(delivered) == len(events)
    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"]))[0]["content"][0]["text"] == "final"
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_mapping_failure_preserves_provider_events(
    make: Any, async_mode: bool
) -> None:
    errors: list[BaseException] = []
    memory = make(on_error=errors.append)
    mapping_error = RuntimeError("response mapping failed")
    retained_response = response_payload(response_id="resp_mapping_failure", text="public")
    retained = {
        "type": "response.in_progress",
        "response": retained_response,
    }

    class BrokenResponse:
        id = "resp_mapping_failure"
        status = "completed"

        @property
        def output(self) -> Any:
            raise mapping_error

    failed = {"type": "response.completed", "response": BrokenResponse()}
    events = [retained, failed]
    handle = telemetry_dev.start_span(
        "responses gpt-4o-mini", type="generation", model="gpt-4o-mini", provider="openai"
    )
    implementation = cast(Any, telemetry_dev_openai)

    if async_mode:

        async def source() -> AsyncIterator[Any]:
            for event in events:
                yield event

        stream = implementation._InstrumentedAsyncResponsesStream(
            source(), handle, time.perf_counter()
        )
        delivered = [event async for event in stream]
    else:
        stream = implementation._InstrumentedResponsesStream(
            iter(events), handle, time.perf_counter()
        )
        delivered = list(stream)

    assert delivered[0] is retained
    assert delivered[1] is failed
    assert errors == [mapping_error]
    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == retained_response["output"]
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_mask_omits_stale_output_after_terminal_truncation(
    make: Any, async_mode: bool
) -> None:
    def mask(value: Any, _context: telemetry_dev.MaskContext) -> Any:
        return "[REDACTED]" if "SECRET" in json.dumps(value) else value

    memory = make(mask=mask)
    retained = response_payload(response_id="resp_masked_terminal", text="public")
    retained["status"] = "in_progress"
    terminal = response_payload(response_id="resp_masked_terminal", text=f"SECRET{'x' * 70_000}")
    events: list[tuple[str, Mapping[str, Any]]] = [
        ("response.in_progress", {"type": "response.in_progress", "response": retained}),
        ("response.completed", {"type": "response.completed", "response": terminal}),
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return named_sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="x", stream=True
        )
        delivered = [event.type async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: named_sse_response(events)))
        stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="x", stream=True)
        delivered = [event.type for event in stream]

    assert delivered == ["response.in_progress", "response.completed"]
    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_keeps_provider_failure_when_mapping_failed_event_throws(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    mapping_error = RuntimeError("response mapping failed")

    class FailedResponse:
        id = "resp_failed_mapping"
        status = "failed"
        error = SimpleNamespace(code="server_error", message="boom")

        @property
        def output(self) -> Any:
            raise mapping_error

    event = SimpleNamespace(type="response.failed", response=FailedResponse())
    reported: list[BaseException] = []
    handle = telemetry_dev.start_span(
        "responses gpt-4o-mini", type="generation", model="gpt-4o-mini", provider="openai"
    )
    cast(Any, handle).report_error = reported.append
    implementation = cast(Any, telemetry_dev_openai)

    if async_mode:

        async def source() -> AsyncIterator[Any]:
            yield event

        stream = implementation._InstrumentedAsyncResponsesStream(
            source(), handle, time.perf_counter()
        )
        delivered = [item async for item in stream]
    else:
        stream = implementation._InstrumentedResponsesStream(
            iter([event]), handle, time.perf_counter()
        )
        delivered = list(stream)

    assert delivered == [event]
    assert reported == [mapping_error]
    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    assert dict(span.events[0].attributes or {})["exception.message"] == (
        "response.failed: server_error: boom"
    )
    assert attrs(span)["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("event_type", ["transcript.text.delta", "image_generation.failed"])
async def test_media_stream_mapping_failure_fails_open(
    memory: SimpleNamespace, async_mode: bool, event_type: str
) -> None:
    mapping_error = RuntimeError("media mapping failed")

    class BrokenEvent:
        type = event_type
        error = SimpleNamespace(code="server_error", message="boom")

        @property
        def usage(self) -> Any:
            raise mapping_error

    events = [BrokenEvent(), BrokenEvent()]
    reported: list[BaseException] = []
    handle = telemetry_dev.start_span(
        "transcription gpt-4o-transcribe", type="generation", model="gpt-4o-transcribe"
    )
    cast(Any, handle).report_error = reported.append
    implementation = cast(Any, telemetry_dev_openai)

    if async_mode:

        async def source() -> AsyncIterator[Any]:
            for event in events:
                yield event

        stream = implementation._InstrumentedAsyncMediaStream(
            source(), handle, implementation._text_media_response
        )
        delivered = [item async for item in stream]
    else:
        stream = implementation._InstrumentedMediaStream(
            iter(events), handle, implementation._text_media_response
        )
        delivered = list(stream)

    assert delivered == events
    assert reported == [mapping_error]
    span = only_span(memory)
    assert attrs(span)["telemetry.dev.capture.truncated"] is True
    if event_type.endswith(".failed"):
        assert span.status.status_code == StatusCode.ERROR
        assert dict(span.events[0].attributes or {})["exception.message"] == "server_error: boom"
    else:
        assert span.status.status_code != StatusCode.ERROR


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    ("max_attribute_length", "text_length", "kept"),
    [(128, 1_000, True), (100 * 1024, 60 * 1024, False)],
)
async def test_responses_stream_retention_follows_the_stream_ceiling_not_the_cap(
    make: Any, async_mode: bool, max_attribute_length: int, text_length: int, kept: bool
) -> None:
    memory = make(max_attribute_length=max_attribute_length)
    terminal = response_payload(response_id="resp_stream_ceiling", text="x" * text_length)
    events: list[tuple[str, Mapping[str, Any]]] = [
        ("response.completed", {"type": "response.completed", "response": terminal})
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return named_sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="x", stream=True
        )
        delivered = [event.type async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: named_sse_response(events)))
        stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="x", stream=True)
        delivered = [event.type for event in stream]

    assert delivered == ["response.completed"]
    a = attrs(only_span(memory))
    if kept:
        assert len(str(a["gen_ai.output.messages"])) == 128
        assert str(a["gen_ai.output.messages"]).endswith("...[truncated]")
        assert "telemetry.dev.capture.truncated" not in a
    else:
        assert "gen_ai.output.messages" not in a
        assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("mode", ["eof", "early_close", "error_event", "throw"])
async def test_responses_stream_omits_masked_partial_output_after_interruption(
    make: Any, async_mode: bool, mode: str
) -> None:
    def identity_mask(value: Any, _context: Any) -> Any:
        return value

    memory = make(mask=identity_mask)
    retained_response = response_payload(response_id="resp_interrupted", text="partial")
    retained_response["status"] = "in_progress"
    retained = {"type": "response.in_progress", "response": retained_response}
    terminal = {
        "type": "response.completed",
        "response": {**retained_response, "status": "completed"},
    }

    def response() -> httpx.Response:
        if mode == "eof":
            return sse_response([retained])
        if mode == "early_close":
            return sse_response([retained, terminal])
        if mode == "error_event":
            error_event = {"type": "error", "code": "stream_error", "message": "interrupted"}
            return sse_response([retained, error_event])
        if async_mode:
            return failing_async_sse_response(retained, "interrupted")
        return failing_sync_sse_response(retained, "interrupted")

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return response()

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="x", stream=True
        )
        if mode == "early_close":
            assert (await stream.__anext__()).type == "response.in_progress"
            await stream.close()
        elif mode == "throw":
            with pytest.raises(Exception) as exc_info:
                _ = [event async for event in stream]
            assert_stream_transport_error(exc_info.value, "interrupted")
        else:
            _ = [event async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: response()))
        stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="x", stream=True)
        if mode == "early_close":
            assert next(stream).type == "response.in_progress"
            stream.close()
        elif mode == "throw":
            with pytest.raises(Exception) as exc_info:
                list(stream)
            assert_stream_transport_error(exc_info.value, "interrupted")
        else:
            list(stream)

    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_propagates_process_control_mapping_failures(
    make: Any, async_mode: bool
) -> None:
    errors: list[BaseException] = []
    make(on_error=errors.append)

    class InterruptedResponse:
        status = "completed"

        @property
        def output(self) -> Any:
            raise KeyboardInterrupt

    event = {"type": "response.completed", "response": InterruptedResponse()}
    handle = telemetry_dev.start_span(
        "responses gpt-4o-mini", type="generation", model="gpt-4o-mini", provider="openai"
    )
    implementation = cast(Any, telemetry_dev_openai)

    with pytest.raises(KeyboardInterrupt):
        if async_mode:

            async def source() -> AsyncIterator[Any]:
                yield event

            stream = implementation._InstrumentedAsyncResponsesStream(
                source(), handle, time.perf_counter()
            )
            [item async for item in stream]
        else:
            stream = implementation._InstrumentedResponsesStream(
                iter([event]), handle, time.perf_counter()
            )
            list(stream)

    assert errors == []


def test_embeddings_map_usage_without_output(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request_json(request)["input"] == "embed me"
        return json_response(embeddings_payload())

    client = wrap_openai(sync_client(handler))
    result = cast(Any, client.embeddings.create)(model="text-embedding-3-small", input="embed me")

    assert result.data[0].embedding == [0.1, 0.2]
    a = attrs(only_span(memory))
    assert a["gen_ai.operation.name"] == "embeddings"
    assert a["gen_ai.request.model"] == "text-embedding-3-small"
    assert a["gen_ai.response.model"] == "text-embedding-3-small"
    assert a["gen_ai.input.messages"] == "embed me"
    assert a["gen_ai.usage.input_tokens"] == 6
    assert a["gen_ai.usage.total_tokens"] == 6
    assert "gen_ai.output.messages" not in a


def test_chat_and_responses_parse_are_instrumented(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return json_response(
                chat_completion(
                    choices=[
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"answer":"chat parsed"}',
                            },
                            "finish_reason": "stop",
                        }
                    ]
                )
            )
        return json_response(
            response_payload(response_id="resp_parse", text='{"answer":"response parsed"}')
        )

    client = wrap_openai(sync_client(handler))
    chat = cast(Any, client.chat.completions.parse)(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        response_format=ParsedAnswer,
    )
    response = cast(Any, client.responses.parse)(
        model="gpt-4o-mini",
        input="parse this",
        text_format=ParsedAnswer,
    )

    assert chat.choices[0].message.parsed == ParsedAnswer(answer="chat parsed")
    assert response.output_parsed == ParsedAnswer(answer="response parsed")
    chat_span, response_span = memory.span_exporter.get_finished_spans()
    assert attrs(chat_span)["gen_ai.response.id"] == "chatcmpl_123"
    assert attrs(response_span)["gen_ai.response.id"] == "resp_parse"


async def test_async_chat_non_stream_and_stream(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = request_json(request)
        if body.get("stream") is True:
            return sse_response(chat_stream_events())
        return json_response(chat_completion())

    client = wrap_openai(async_client(handler), inject_stream_usage=True)
    completion = await cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES
    )
    stream = await cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    visible_chunks = [chunk async for chunk in stream]
    await client.close()

    assert completion.id == "chatcmpl_123"
    assert len(visible_chunks) == 3
    non_stream_span, stream_span = memory.span_exporter.get_finished_spans()
    assert attrs(non_stream_span)["gen_ai.response.id"] == "chatcmpl_123"
    assert json.loads(str(attrs(stream_span)["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello world"}
    ]
    assert attrs(stream_span)["gen_ai.usage.total_tokens"] == 7


async def test_async_responses_create_and_embeddings_map_usage_like_sync(
    memory: SimpleNamespace,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/responses"):
            return json_response(response_payload())
        assert request.url.path.endswith("/embeddings")
        assert request_json(request)["input"] == "embed me"
        return json_response(embeddings_payload())

    client = wrap_openai(async_client(handler))
    response = await cast(Any, client.responses.create)(
        model="gpt-4o-mini",
        input=[{"role": "user", "content": "Tell me a joke"}],
        instructions="You must never tell jokes",
    )
    embedding = await cast(Any, client.embeddings.create)(
        model="text-embedding-3-small", input="embed me"
    )
    await client.close()

    assert response.id == "resp_123"
    assert embedding.data[0].embedding == [0.1, 0.2]
    response_span, embedding_span = memory.span_exporter.get_finished_spans()
    response_attrs = attrs(response_span)
    assert response_span.name == "chat gpt-4o-mini"
    assert response_attrs["gen_ai.operation.name"] == "chat"
    assert response_attrs["gen_ai.request.model"] == "gpt-4o-mini"
    assert response_attrs["gen_ai.response.model"] == "gpt-4o-2024-08-06"
    assert response_attrs["gen_ai.response.id"] == "resp_123"
    assert response_attrs["gen_ai.usage.input_tokens"] == 13
    assert response_attrs["gen_ai.usage.output_tokens"] == 4
    assert response_attrs["gen_ai.usage.total_tokens"] == 17
    assert response_attrs["gen_ai.usage.cache_read.input_tokens"] == 6
    assert response_attrs["gen_ai.usage.text.cache_read.input_tokens"] == 1
    assert response_attrs["gen_ai.usage.image.cache_read.input_tokens"] == 2
    assert response_attrs["gen_ai.usage.audio.cache_read.input_tokens"] == 3
    embedding_attrs = attrs(embedding_span)
    assert embedding_span.name == "embeddings text-embedding-3-small"
    assert embedding_attrs["gen_ai.operation.name"] == "embeddings"
    assert embedding_attrs["gen_ai.request.model"] == "text-embedding-3-small"
    assert embedding_attrs["gen_ai.response.model"] == "text-embedding-3-small"
    assert embedding_attrs["gen_ai.usage.input_tokens"] == 6
    assert embedding_attrs["gen_ai.usage.total_tokens"] == 6


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("method", ["retrieve", "cancel"])
async def test_batch_positional_id_is_recorded_when_request_errors(
    memory: SimpleNamespace, async_mode: bool, method: str
) -> None:
    def response() -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "batch failed"}})

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return response()

        client = wrap_openai(async_client(handler))
        with pytest.raises(openai.APIStatusError):
            await getattr(client.batches, method)("batch_positional")
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: response()))
        with pytest.raises(openai.APIStatusError):
            getattr(client.batches, method)("batch_positional")

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    assert attrs(span)["openai.batch.id"] == "batch_positional"


async def test_async_batch_list_remains_directly_async_iterable(memory: SimpleNamespace) -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return json_response({"object": "list", "data": [], "has_more": False})

    client = wrap_openai(async_client(handler))
    batches = [batch async for batch in client.batches.list()]
    await client.close()

    assert batches == []
    assert memory.span_exporter.get_finished_spans() == ()


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_stream_terminal_chunk_then_early_close_is_incomplete(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    events = [terminal_chat_stream_event(), *chat_stream_events()[1:]]

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    if async_mode:
        client = wrap_openai(async_client(async_handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        assert (await stream.__anext__()).choices[0].delta.content == "Hello"
        await stream.close()
        await client.close()
    else:
        client = wrap_openai(sync_client(handler))
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        assert next(stream).choices[0].delta.content == "Hello"
        stream.close()
        client.close()

    spans = memory.span_exporter.get_finished_spans()
    assert len(spans) == 1
    a = attrs(spans[0])
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert a["telemetry.dev.capture.truncated"] is True


def test_chat_stream_plain_for_break_ends_span_once(memory: SimpleNamespace) -> None:
    client = wrap_openai(sync_client(lambda _request: sse_response(chat_stream_events())))
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )

    for chunk in stream:
        assert chunk.choices[0].delta.content == "Hello"
        break

    span = only_span(memory)
    assert json.loads(str(attrs(span)["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert attrs(span)["telemetry.dev.capture.truncated"] is True
    client.close()


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("kind", ["chat", "responses"])
async def test_a_loop_that_breaks_ends_the_span_and_leaves_the_stream_open(
    memory: SimpleNamespace, async_mode: bool, kind: str
) -> None:
    events = kept_then_ending_events(kind)
    body = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    headers = {"Content-Type": "text/event-stream"}
    path, method, params = STREAM_CALLS[kind]
    received: list[Any] = []

    if async_mode:

        async def async_body() -> AsyncIterator[bytes]:
            for event in body:
                yield event

        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=async_body(), headers=headers)

        client = wrap_openai(async_client(handler))
        stream = await attrgetter(f"{path}.{method}")(client)(**params, stream=True)
        async for event in stream:
            received.append(event)
            break
        while not memory.span_exporter.get_finished_spans():
            await asyncio.sleep(0)
        assert not stream.response.is_closed
        async for event in stream:
            received.append(event)
        await client.close()
    else:
        client = wrap_openai(
            sync_client(lambda _request: httpx.Response(200, content=iter(body), headers=headers))
        )
        stream = attrgetter(f"{path}.{method}")(client)(**params, stream=True)
        for event in stream:
            received.append(event)
            break
        assert len(memory.span_exporter.get_finished_spans()) == 1
        assert not stream.response.is_closed
        received.extend(stream)

    assert len(received) == len(events)
    a = attrs(only_span(memory))
    assert "world" not in str(a["gen_ai.output.messages"])
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_stream_iteration_error_records_one_error_span(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    event = terminal_chat_stream_event()

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return failing_async_sse_response(event, "stream broke")

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        assert (await stream.__anext__()).choices[0].delta.content == "Hello"
        with pytest.raises(Exception) as exc_info:
            await stream.__anext__()
        await client.close()
    else:
        client = wrap_openai(
            sync_client(lambda _request: failing_sync_sse_response(event, "stream broke"))
        )
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        assert next(stream).choices[0].delta.content == "Hello"
        with pytest.raises(Exception) as exc_info:
            next(stream)

    assert_stream_transport_error(exc_info.value, "stream broke")
    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    a = attrs(span)
    assert a["error.type"] == type(exc_info.value).__name__
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert a["telemetry.dev.capture.truncated"] is True
    events = list(span.events)
    assert len(events) == 1
    event_attrs = dict(events[0].attributes or {})
    assert events[0].name == "exception"
    assert event_attrs["exception.type"] == type(exc_info.value).__name__
    assert event_attrs["exception.message"] == str(exc_info.value)


def test_nonterminal_chat_stream_error_omits_finish_reason(memory: SimpleNamespace) -> None:
    first_event = chat_stream_events()[0]
    client = wrap_openai(
        sync_client(lambda _request: failing_sync_sse_response(first_event, "stream broke early"))
    )
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )

    next(stream)
    with pytest.raises(Exception) as exc_info:
        next(stream)
    assert_stream_transport_error(exc_info.value, "stream broke early")

    a = attrs(only_span(memory))
    assert "gen_ai.response.finish_reasons" not in a
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_failed_sets_error_status(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "type": "response.failed",
            "sequence_number": 0,
            "response": {
                **response_payload(response_id="resp_failed", text=""),
                "status": "failed",
                "error": {"code": "server_error", "message": "model blew up"},
            },
        }
        return named_sse_response([("response.failed", event)])

    client = wrap_openai(sync_client(handler))
    stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="fail", stream=True)
    events = list(stream)
    assert [event.type for event in events] == ["response.failed"]

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR


@pytest.mark.parametrize("async_mode", [False, True])
async def test_responses_stream_bare_error_event_sets_error_status(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    events = [
        {"type": "error", "code": "server_error", "message": "model blew up", "sequence_number": 0}
    ]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        stream = await cast(Any, client.responses.create)(
            model="gpt-4o-mini", input="fail", stream=True
        )
        received = [event.type async for event in stream]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        stream = cast(Any, client.responses.create)(model="gpt-4o-mini", input="fail", stream=True)
        received = [event.type for event in stream]

    assert received == ["error"]
    assert only_span(memory).status.status_code == StatusCode.ERROR


def test_responses_create_failed_body_records_error_span(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                **response_payload(response_id="resp_failed", text=""),
                "status": "failed",
                "error": {"code": "server_error", "message": "model blew up"},
            }
        )

    client = wrap_openai(sync_client(handler))
    cast(Any, client.responses.create)(model="gpt-4o-mini", input="fail")

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    a = attrs(span)
    assert a["error.type"] == "server_error"
    assert a["gen_ai.response.id"] == "resp_failed"
    events = list(span.events)
    assert len(events) == 1
    assert events[0].name == "exception"
    event_attrs = dict(events[0].attributes or {})
    assert event_attrs["exception.message"] == "response.failed: server_error: model blew up"


def test_instrument_openai_threads_inject_stream_usage(memory: SimpleNamespace) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request_json(request))
        return sse_response(chat_stream_events())

    instrument_openai(inject_stream_usage=True)
    try:
        client = sync_client(handler)
        stream = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
        visible_chunks = list(stream)
    finally:
        uninstrument_openai()

    assert requests[0]["stream_options"] == {"include_usage": True}
    assert len(visible_chunks) == 3
    assert attrs(only_span(memory))["gen_ai.usage.total_tokens"] == 7


def test_double_instrument_is_idempotent_and_uninstrument_restores_once(
    memory: SimpleNamespace,
) -> None:
    # The resource classes the README documents as instrumented.
    classes: tuple[type[Any], ...] = (
        Completions,
        AsyncCompletions,
        Responses,
        AsyncResponses,
        Embeddings,
        AsyncEmbeddings,
        Images,
        AsyncImages,
        Speech,
        AsyncSpeech,
        Transcriptions,
        AsyncTranscriptions,
        Translations,
        AsyncTranslations,
        Batches,
        AsyncBatches,
    )

    def snapshot() -> dict[type[Any], dict[str, Any]]:
        return {cls: dict(vars(cls)) for cls in classes}

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_completion())

    before = snapshot()
    instrument_openai()
    try:
        instrumented = snapshot()
        assert [cls for cls in classes if instrumented[cls] == before[cls]] == []
        instrument_openai()
        assert snapshot() == instrumented
        client = sync_client(handler)
        cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
        assert len(memory.span_exporter.get_finished_spans()) == 1
    finally:
        uninstrument_openai()

    assert snapshot() == before
    uninstrumented = sync_client(handler)
    cast(Any, uninstrumented.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
    assert len(memory.span_exporter.get_finished_spans()) == 1


def test_uninstrument_preserves_a_later_class_owner() -> None:
    original = Completions.create

    def later_owner(self: Any, *args: Any, **kwargs: Any) -> Any:
        return original(self, *args, **kwargs)

    instrument_openai()
    try:
        Completions.create = later_owner
        uninstrument_openai()
        assert Completions.create is later_owner
    finally:
        Completions.create = original


def test_wrap_openai_is_idempotent(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_completion())

    client = sync_client(handler)
    wrapped_once = wrap_openai(client)
    wrapped_create = wrapped_once.chat.completions.create
    wrapped_twice = wrap_openai(wrapped_once)

    assert wrapped_twice is client
    assert client.chat.completions.create is wrapped_create
    cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
    assert len(memory.span_exporter.get_finished_spans()) == 1


def test_chat_completions_in_one_session_share_one_trace(
    make: Callable[..., SimpleNamespace],
) -> None:
    # Session traces are keyed by API key; a keyless client never joins one.
    memory = make(api_key="td_test_key")

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_completion())

    client = wrap_openai(sync_client(handler))
    with telemetry_dev.propagate_attributes(session_id="sess-1"):
        cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
        cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)
    cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    first, second, solo = memory.span_exporter.get_finished_spans()
    assert first.context is not None and second.context is not None and solo.context is not None
    assert first.context.trace_id == second.context.trace_id
    assert first.parent is not None and second.parent is not None
    assert first.parent.span_id == second.parent.span_id
    assert solo.context.trace_id != first.context.trace_id
    assert solo.parent is None


def test_openai_wrappers_fail_open_without_telemetry_init() -> None:
    telemetry_dev.shutdown()
    uninstrument_openai()

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_completion())

    wrapped = wrap_openai(sync_client(handler))
    wrapped_response = cast(Any, wrapped.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES
    )

    instrument_openai()
    try:
        instrumented = sync_client(handler)
        instrumented_response = cast(Any, instrumented.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES
        )
    finally:
        uninstrument_openai()
        telemetry_dev.shutdown()

    uninstrumented = sync_client(handler)
    uninstrumented_response = cast(Any, uninstrumented.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES
    )

    assert wrapped_response.choices[0].message.content == "Telemetry works."
    assert instrumented_response.choices[0].message.content == "Telemetry works."
    assert uninstrumented_response.choices[0].message.content == "Telemetry works."


def test_wrap_openai_shadows_global_instrumentation_and_survives_uninstrument(
    memory: SimpleNamespace,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(chat_completion())

    instrument_openai()
    try:
        client = wrap_openai(sync_client(handler))
        first = cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES
        )
        assert first.choices[0].message.content == "Telemetry works."
        assert len(memory.span_exporter.get_finished_spans()) == 1
    finally:
        uninstrument_openai()

    second = cast(Any, client.chat.completions.create)(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    spans = memory.span_exporter.get_finished_spans()
    assert second.choices[0].message.content == "Telemetry works."
    assert len(spans) == 2
    assert all(span.name == "chat gpt-4o-mini" for span in spans)


@pytest.mark.parametrize("async_mode", [False, True])
async def test_a_raw_response_call_records_the_parsed_response(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return json_response(chat_completion())

        client = wrap_openai(async_client(handler))
        raw = await cast(Any, client.chat.completions.with_raw_response.create)(
            model="gpt-4o", messages=CHAT_MESSAGES
        )
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: json_response(chat_completion())))
        raw = cast(Any, client.chat.completions.with_raw_response.create)(
            model="gpt-4o", messages=CHAT_MESSAGES
        )

    assert raw.parse().id == "chatcmpl_123"
    a = attrs(only_span(memory))
    assert a["gen_ai.response.model"] == "gpt-4o-2024-08-06"
    assert a["gen_ai.usage.input_tokens"] == 11
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Telemetry works."}
    ]


def test_a_raw_response_that_does_not_parse_records_the_error(make: Any) -> None:
    errors: list[BaseException] = []
    memory = make(on_error=errors.append)
    message = {"role": "assistant", "content": '{"answer": "4'}
    completion = chat_completion(
        choices=[{"index": 0, "message": message, "finish_reason": "length"}]
    )
    client = wrap_openai(sync_client(lambda _request: json_response(completion)))

    raw = cast(Any, client.chat.completions.with_raw_response.parse)(
        model="gpt-4o", messages=CHAT_MESSAGES, response_format=ParsedAnswer
    )

    with pytest.raises(openai.LengthFinishReasonError):
        raw.parse()
    assert attrs(only_span(memory))["error.type"] == "LengthFinishReasonError"
    assert errors == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("kind", ["chat", "responses", "retrieve", "transcription"])
async def test_a_raw_response_stream_is_recorded_from_its_parse(
    memory: SimpleNamespace, async_mode: bool, kind: str
) -> None:
    events = kept_then_ending_events(kind)
    path, method, params = STREAM_CALLS[kind]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        create = attrgetter(f"{path}.with_raw_response.{method}")(client)
        raw = await create(**params, stream=True)
        received = [event async for event in raw.parse()]
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        create = attrgetter(f"{path}.with_raw_response.{method}")(client)
        raw = create(**params, stream=True)
        received = list(raw.parse())

    assert type(raw) is LegacyAPIResponse
    assert len(received) == len(events)
    a = attrs(only_span(memory))
    assert "Hello world" in str(a["gen_ai.output.messages"])
    assert "telemetry.dev.capture.truncated" not in a


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("kind", ["chat", "responses", "retrieve", "transcription"])
async def test_leaving_a_streaming_response_block_ends_the_span_of_its_stream(
    memory: SimpleNamespace, async_mode: bool, kind: str
) -> None:
    events = kept_then_ending_events(kind)
    path, method, params = STREAM_CALLS[kind]

    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(events)

        client = wrap_openai(async_client(handler))
        create = attrgetter(f"{path}.with_streaming_response.{method}")(client)
        async with create(**params, stream=True) as response:
            await (await response.parse()).__anext__()
        assert type(response) is openai.AsyncAPIResponse
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(events)))
        create = attrgetter(f"{path}.with_streaming_response.{method}")(client)
        with create(**params, stream=True) as response:
            next(response.parse())
        assert type(response) is openai.APIResponse

    assert response.is_closed
    a = attrs(only_span(memory))
    assert "Hello" in str(a["gen_ai.output.messages"])
    assert a["telemetry.dev.capture.truncated"] is True


def test_a_streaming_response_call_records_no_output_for_a_body_the_app_reads(
    memory: SimpleNamespace,
) -> None:
    client = wrap_openai(sync_client(lambda _request: json_response(chat_completion())))

    with cast(Any, client.chat.completions.with_streaming_response.create)(
        model="gpt-4o", messages=CHAT_MESSAGES
    ) as response:
        assert response.parse().id == "chatcmpl_123"

    assert "gen_ai.output.messages" not in attrs(only_span(memory))


def test_chat_streaming_reconstructs_split_tool_call_arguments(memory: SimpleNamespace) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(
            [
                {
                    "id": "chatcmpl_stream_tools",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_weather",
                                        "type": "function",
                                        "function": {"name": "get_weather"},
                                    }
                                ],
                            },
                        }
                    ],
                },
                {
                    "id": "chatcmpl_stream_tools",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '{"location"'},
                                    }
                                ]
                            },
                        }
                    ],
                },
                {
                    "id": "chatcmpl_stream_tools",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": ':"Paris"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            ]
        )

    client = wrap_openai(sync_client(handler))
    list(
        cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        )
    )

    a = attrs(only_span(memory))
    assert json.loads(str(a["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location":"Paris"}',
                    },
                }
            ],
        }
    ]
    assert a["gen_ai.response.finish_reasons"] == ("tool_calls",)


async def test_async_responses_stream_completed_and_failed_events(memory: SimpleNamespace) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = request_json(request)
        if body["input"] == "fail":
            event = {
                "type": "response.failed",
                "sequence_number": 0,
                "response": {
                    **response_payload(response_id="resp_failed", text=""),
                    "status": "failed",
                    "error": {"code": "server_error", "message": "model blew up"},
                },
            }
            return named_sse_response([("response.failed", event)])
        event = {
            "type": "response.completed",
            "sequence_number": 0,
            "response": response_payload(response_id="resp_stream", text="Streamed."),
        }
        return named_sse_response([("response.completed", event)])

    client = wrap_openai(async_client(handler))
    completed_stream = await cast(Any, client.responses.create)(
        model="gpt-4o-mini", input="ok", stream=True
    )
    completed_events = [event async for event in completed_stream]
    failed_stream = await cast(Any, client.responses.create)(
        model="gpt-4o-mini", input="fail", stream=True
    )
    failed_events = [event async for event in failed_stream]
    await client.close()

    assert [event.type for event in completed_events] == ["response.completed"]
    assert [event.type for event in failed_events] == ["response.failed"]
    completed_span, failed_span = memory.span_exporter.get_finished_spans()
    completed_attrs = attrs(completed_span)
    assert completed_span.status.status_code == StatusCode.UNSET
    assert completed_attrs["gen_ai.response.id"] == "resp_stream"
    assert completed_attrs["gen_ai.usage.input_tokens"] == 13
    assert completed_attrs["gen_ai.usage.output_tokens"] == 4
    assert completed_attrs["gen_ai.usage.total_tokens"] == 17
    assert failed_span.status.status_code == StatusCode.ERROR
    assert attrs(failed_span)["error.type"] == "server_error"


@pytest.mark.parametrize("async_mode", [False, True])
async def test_chat_stream_context_manager_exit_ends_partial_span_once(
    memory: SimpleNamespace, async_mode: bool
) -> None:
    if async_mode:

        async def handler(_request: httpx.Request) -> httpx.Response:
            return sse_response(chat_stream_events())

        client = wrap_openai(async_client(handler))
        async with await cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        ) as stream:
            first = await stream.__anext__()
        await client.close()
    else:
        client = wrap_openai(sync_client(lambda _request: sse_response(chat_stream_events())))
        with cast(Any, client.chat.completions.create)(
            model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
        ) as stream:
            first = next(stream)

    spans = memory.span_exporter.get_finished_spans()
    assert first.choices[0].delta.content == "Hello"
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    assert json.loads(str(attrs(spans[0])["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert attrs(spans[0])["telemetry.dev.capture.truncated"] is True


def test_chat_stream_response_close_directly_ends_partial_span_once(
    memory: SimpleNamespace,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events())

    client = wrap_openai(sync_client(handler))
    stream = cast(Any, client.chat.completions.create)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True
    )
    first = next(stream)
    stream.response.close()

    spans = memory.span_exporter.get_finished_spans()
    assert first.choices[0].delta.content == "Hello"
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    assert json.loads(str(attrs(spans[0])["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert attrs(spans[0])["telemetry.dev.capture.truncated"] is True


def test_chat_stream_manager_context_exit_closes_response_and_ends_span_once(
    memory: SimpleNamespace,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(chat_stream_events())

    client = wrap_openai(sync_client(handler))
    with cast(Any, client.chat.completions.stream)(
        model="gpt-4o-mini", messages=CHAT_MESSAGES
    ) as stream:
        first_event = next(stream)

    spans = memory.span_exporter.get_finished_spans()
    assert first_event.chunk.choices[0].delta.content == "Hello"
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    assert json.loads(str(attrs(spans[0])["gen_ai.output.messages"])) == [
        {"role": "assistant", "content": "Hello"}
    ]
    assert attrs(spans[0])["telemetry.dev.capture.truncated"] is True


def test_bounded_responses_conversion_does_not_model_dump(make: Any) -> None:
    class Item:
        def __init__(self) -> None:
            self.type = "output_text"
            self.text = OVERSIZED_TEXT

        def model_dump(self, **_kwargs: Any) -> Any:
            raise AssertionError("model_dump must not run")

    class Bomb:
        def __init__(self) -> None:
            self.output = [Item()]
            self.status = "completed"

        def model_dump(self, **_kwargs: Any) -> Any:
            raise AssertionError("model_dump must not run")

    errors: list[BaseException] = []
    make(on_error=errors.append)

    fields = vars(telemetry_dev_openai)["_responses_response"](Bomb())

    assert fields["output"] is None
    assert fields["attributes"]["telemetry.dev.capture.truncated"] is True
    assert errors == []


def test_bounded_responses_capture_repeats_shared_acyclic_values(
    memory: SimpleNamespace,
) -> None:
    shared = {"text": "same"}

    captured, truncated = vars(telemetry_dev_openai)["_bounded_responses_capture"]([shared, shared])

    assert captured == [{"text": "same"}, {"text": "same"}]
    assert truncated is False


@pytest.mark.parametrize("value", ["\x01" * 100, {"\x01" * 100: 1}], ids=["string", "key"])
def test_bounded_responses_capture_charges_strings_at_their_escaped_size(value: object) -> None:
    # Control characters cost six bytes each once escaped, one as raw UTF-8.
    _captured, truncated = vars(telemetry_dev_openai)["_bounded_responses_capture"](
        value, capture_enabled=True, max_bytes=200
    )

    assert truncated is True


def test_bounded_responses_capture_normalizes_opaque_values(memory: SimpleNamespace) -> None:
    class Opaque:
        __slots__ = ()

    captured, truncated = vars(telemetry_dev_openai)["_bounded_responses_capture"](
        {"opaque": Opaque()}
    )

    assert captured == {"opaque": None}
    assert json.dumps(captured) == '{"opaque": null}'
    assert truncated is False


def test_bounded_responses_capture_propagates_process_control_exceptions(
    memory: SimpleNamespace,
) -> None:
    class InterruptingMapping(dict[str, Any]):
        def items(self) -> Any:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        vars(telemetry_dev_openai)["_bounded_responses_capture"](
            InterruptingMapping(value="unread")
        )


@pytest.mark.parametrize("kind", ["oversized", "deep", "cyclic", "hostile"])
def test_responses_input_capture_failure_never_blocks_provider(make: Any, kind: str) -> None:
    errors: list[BaseException] = []
    memory = make(on_error=errors.append)

    class HostileMapping(dict[str, Any]):
        def items(self) -> Any:
            raise RuntimeError("hostile mapping")

    if kind == "oversized":
        value: Any = {"text": OVERSIZED_TEXT}
    elif kind == "deep":
        value = {}
        cursor = value
        for _ in range(40):
            child: dict[str, Any] = {}
            cursor["child"] = child
            cursor = child
    elif kind == "cyclic":
        value = {}
        value["self"] = value
    else:
        value = HostileMapping(value="x")
    called = False

    def provider(**_kwargs: Any) -> SimpleNamespace:
        nonlocal called
        called = True
        return SimpleNamespace()

    def response_mapper(_response: Any) -> dict[str, Any]:
        return {}

    def provider_resolver(_resource: object | None) -> str:
        return "openai"

    wrapper = vars(telemetry_dev_openai)["_wrap_sync"](
        provider,
        "responses",
        vars(telemetry_dev_openai)["_responses_request"],
        response_mapper,
        provider_resolver,
        False,
    )

    wrapper(model="gpt-4.1", input=value)
    assert called

    a = attrs(only_span(memory))
    if kind == "cyclic":
        assert a["gen_ai.input.messages"] == '{"self":null}'
        assert "telemetry.dev.capture.truncated" not in a
    else:
        assert "gen_ai.input.messages" not in a
        assert a["telemetry.dev.capture.truncated"] is True
    assert [str(error) for error in errors] == (["hostile mapping"] if kind == "hostile" else [])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_does_not_wait_for_an_install_lock_that_a_thread_of_the_parent_held() -> (
    None
):
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        # A private name: the test must hold the real install lock across the fork.
        with telemetry_dev_openai._install_lock:  # pyright: ignore[reportPrivateUsage]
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
                uninstrument_openai()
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


@pytest.mark.parametrize(
    ("api", "capture_input"),
    [("chat", True), ("chat", False), ("responses", True), ("responses", False)],
)
def test_offered_tools_are_recorded_with_descriptions_and_schemas_as_input(
    make: Callable[..., SimpleNamespace], api: str, capture_input: bool
) -> None:
    memory = make(capture_input=capture_input)
    parameters = {"type": "object", "properties": {"order": {"type": "string"}}}
    grammar = {"type": "grammar", "syntax": "regex", "definition": "\\d+"}
    payload = response_payload() if api == "responses" else chat_completion()
    client = wrap_openai(sync_client(lambda _request: json_response(payload)))
    if api == "responses":
        client.responses.create(
            model="gpt-4.1",
            input="Refund order 42",
            tools=cast(
                Any,
                [
                    {
                        "type": "function",
                        "name": "issue_refund",
                        "description": "Refund",
                        "parameters": parameters,
                        "strict": True,
                    },
                    {
                        "type": "custom",
                        "name": "order_id",
                        "description": "An order id",
                        "format": grammar,
                    },
                    {"type": "web_search"},
                ],
            ),
        )
    else:
        client.chat.completions.create(
            model="gpt-4o",
            messages=cast(Any, CHAT_MESSAGES),
            tools=cast(
                Any,
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "issue_refund",
                            "description": "Refund",
                            "parameters": parameters,
                        },
                    },
                    {
                        "type": "custom",
                        "custom": {
                            "name": "order_id",
                            "description": "An order id",
                            "format": grammar,
                        },
                    },
                ],
            ),
        )

    expected: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": "issue_refund",
            "description": "Refund",
            "parameters": parameters,
        }
        if capture_input
        else {"type": "function", "name": "issue_refund"},
        {"type": "custom", "name": "order_id", "description": "An order id", "parameters": grammar}
        if capture_input
        else {"type": "custom", "name": "order_id"},
    ]
    if api == "responses":
        expected.append({"type": "web_search"})
    assert json.loads(str(attrs(only_span(memory))["gen_ai.tool.definitions"])) == expected
