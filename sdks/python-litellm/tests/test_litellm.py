from __future__ import annotations

import asyncio
import gc
import importlib
import inspect
import json
import math
import os
import signal
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from io import StringIO
from types import SimpleNamespace
from typing import Any, cast

import litellm
import pytest
import telemetry_dev
from litellm.exceptions import MidStreamFallbackError
from litellm.types.utils import (  # pyright: ignore[reportMissingTypeStubs]
    Delta,
    ModelResponseStream,
    StreamingChoices,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode

import telemetry_dev_litellm
from telemetry_dev_litellm import instrument_litellm, uninstrument_litellm, wrap_router

from . import conftest
from .conftest import STREAM_LIMIT


# From 1.110, LiteLLM's Router walks retries and fallbacks in a Rust core that calls LiteLLM
# through router_attempt. The core writes its own retry keys into the metadata of each call, and
# takes positionally only the parameters that POSITIONAL lists.
def _router_attempt() -> Any:
    try:
        return importlib.import_module("litellm.router_attempt")
    except ImportError:
        return None


ROUTER_ATTEMPT = _router_attempt()
ROUTER_CORE = ROUTER_ATTEMPT is not None
ROUTER_TAKES_POSITIONAL_STREAM = (
    ROUTER_ATTEMPT is None or "stream" in ROUTER_ATTEMPT.POSITIONAL["acompletion"]
)

llm = cast(Any, litellm)
# A JSON string of this many characters alone passes the bound of a non-stream capture.
OVER_RECORD = "x" * telemetry_dev.MAX_RECORD_BYTES
MIB_TEXT = "x" * (1024 * 1024)

CHAT_MESSAGES: list[dict[str, str]] = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Say hi"},
]


def identity_mask(value: Any, _context: Any) -> Any:
    return value


def attrs(span: ReadableSpan) -> dict[str, object]:
    return dict(span.attributes or {})


def only_span(env: SimpleNamespace) -> ReadableSpan:
    spans = env.span_exporter.get_finished_spans()
    assert len(spans) == 1
    return spans[0]


def json_attr(value: object) -> Any:
    return json.loads(str(value))


def number_attr(value: object) -> int | float:
    assert isinstance(value, int | float)
    return value


def finished_spans(env: SimpleNamespace) -> list[ReadableSpan]:
    return list(env.span_exporter.get_finished_spans())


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
        ("completion", "compiled", False, False),
        ("responses", "compiled", True, False),
        ("completion", "copied", True, False),
        ("completion", "compiled", True, True),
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

    if api == "completion":
        telemetry_dev_litellm.completion(model="gpt-4o-mini", messages=sent, mock_response="Soon.")
    else:

        def fake_responses(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
            return responses_result()

        monkeypatch.setattr(litellm, "responses", fake_responses)
        telemetry_dev_litellm.responses(sent, "openai/gpt-4.1-mini")

    a = attrs(only_span(memory))
    assert a["gen_ai.request.model"] == ("gpt-4o-mini" if api == "completion" else "gpt-4.1-mini")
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


def test_completion_maps_model_messages_usage_finish_provider_and_sampling(
    memory: SimpleNamespace,
) -> None:
    completion = telemetry_dev_litellm.completion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        temperature=0.5,
        top_p=1.0,
        top_k=5,
        max_tokens=100,
        seed=7,
        frequency_penalty=0.1,
        presence_penalty=0.2,
        response_format={"type": "json_object"},
        stop=["END"],
        mock_response="Hi",
    )

    assert completion.choices[0].message.content == "Hi"
    span = only_span(memory)
    assert span.name == "chat gpt-4o-mini"
    a = attrs(span)
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.request.model"] == "gpt-4o-mini"
    assert a["gen_ai.response.model"] == "gpt-4o-mini"
    assert isinstance(a["gen_ai.response.id"], str)
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop",)
    assert a["gen_ai.request.temperature"] == 0.5
    assert a["gen_ai.request.top_p"] == 1.0
    assert a["gen_ai.request.max_tokens"] == 100
    assert tuple(cast(Any, a["gen_ai.request.stop_sequences"])) == ("END",)
    assert a["gen_ai.request.seed"] == 7
    assert a["gen_ai.request.frequency_penalty"] == 0.1
    assert a["gen_ai.request.presence_penalty"] == 0.2
    assert a["gen_ai.request.top_k"] == 5
    assert a["gen_ai.output.type"] == "json"
    assert number_attr(a["gen_ai.usage.input_tokens"]) > 0
    assert number_attr(a["gen_ai.usage.output_tokens"]) > 0
    assert number_attr(a["gen_ai.usage.total_tokens"]) > 0
    assert number_attr(a["gen_ai.usage.cost"]) > 0
    assert json_attr(a["gen_ai.input.messages"]) == CHAT_MESSAGES
    assert json_attr(a["gen_ai.output.messages"]) == [{"content": "Hi", "role": "assistant"}]


def test_completion_tool_calls_preserved(memory: SimpleNamespace) -> None:
    instrument_litellm()
    llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "weather"}],
        mock_tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
            }
        ],
    )

    output = json_attr(attrs(only_span(memory))["gen_ai.output.messages"])
    assert output[0]["content"] == "This is a mock request"
    assert output[0]["tool_calls"] == [
        {
            "function": {"arguments": '{"city":"SF"}', "name": "get_weather"},
            "id": "call_1",
            "type": "function",
        }
    ]
    assert tuple(cast(Any, attrs(only_span(memory))["gen_ai.response.finish_reasons"])) == ("stop",)


def test_completion_multiple_choices(memory: SimpleNamespace) -> None:
    instrument_litellm()
    llm.completion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        n=2,
        mock_response="A",
    )

    a = attrs(only_span(memory))
    assert len(json_attr(a["gen_ai.output.messages"])) == 2
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop", "stop")


@pytest.mark.parametrize("argument", ["metadata", "litellm_metadata"])
def test_completion_metadata_param_maps_to_td_metadata(
    memory: SimpleNamespace, argument: str
) -> None:
    instrument_litellm()
    llm.completion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        mock_response="ok",
        **{argument: {"tenant": "acme"}},
    )

    assert attrs(only_span(memory))["td.metadata.tenant"] == "acme"


@pytest.mark.parametrize(
    ("path", "body", "send_litellm_metadata", "hook_routing_values"),
    [
        (
            "/v1/chat/completions",
            {
                "messages": CHAT_MESSAGES,
                "metadata": {
                    "tenant": "acme",
                    "api_base": "https://user:api-base-secret@llm.internal/v1",
                    "model_info": {"note": "model-info-secret"},
                },
            },
            True,
            {},
        ),
        ("/v1/responses", {"input": "Say hi", "metadata": {"tenant": "acme"}}, True, {}),
        ("/v1/responses", {"input": "Say hi"}, True, {}),
        # Without a litellm_metadata argument the pre-auth tag merge writes the header's tags
        # into the body's metadata before the proxy copies it.
        (
            "/v1/chat/completions",
            {"messages": CHAT_MESSAGES, "metadata": {"tenant": "acme"}},
            False,
            {
                "model_group_size": {"authorization": "hook-routing-secret"},
                "attempted_retries": ["hook-routing-secret"],
                "max_retries": 3,
            },
        ),
    ],
)
async def test_litellm_proxy_request_exports_only_requester_and_router_metadata(
    memory: SimpleNamespace,
    path: str,
    body: dict[str, Any],
    send_litellm_metadata: bool,
    hook_routing_values: dict[str, Any],
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth  # pyright: ignore[reportMissingTypeStubs]
    from litellm.proxy.litellm_pre_call_utils import (  # pyright: ignore[reportMissingTypeStubs]
        LiteLLMProxyRequestSetup,  # pyright: ignore[reportUnknownVariableType]
        add_litellm_data_to_request,  # pyright: ignore[reportUnknownVariableType]
    )
    from litellm.proxy.proxy_server import ProxyConfig  # pyright: ignore[reportMissingTypeStubs]
    from starlette.requests import Request

    headers = {
        "x-litellm-api-key": "sk-proxy-key",
        "authorization": "Bearer sk-ant-oat01-oauth-secret",
        "cookie": "session=cookie-secret",
        "x-litellm-spend-logs-metadata": json.dumps(
            {"headers": {"authorization": "spend-header-secret"}}
        ),
        "x-litellm-agent-id": "agent-header-secret",
        "x-litellm-session-id": "session-header-secret",
        "x-litellm-trace-id": "trace-header-secret",
        "x-litellm-tags": "tag-header-secret",
    }
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "server": ("proxy.internal", 443),
            "client": ("203.0.113.7", 50000),
            "root_path": "",
            "path": path,
            "query_string": b"",
            "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
        }
    )
    data: dict[str, Any] = {"model": "gpt-4o-mini", **body}
    if send_litellm_metadata:
        data["litellm_metadata"] = {
            "requester_metadata": {"forged": "client-litellm-metadata"},
            "model_group": "client-litellm-metadata",
            "deployment": "client-litellm-metadata",
            "model_info": {"note": "client-litellm-metadata"},
        }
    user_api_key_dict = cast(Any, UserAPIKeyAuth)(
        api_key="hashed-key", user_email="user@example.com", jwt_claims={"sub": "jwt-subject"}
    )
    # Authentication runs this before the proxy prepares the request.
    cast(Any, LiteLLMProxyRequestSetup).apply_client_tag_policy_pre_auth(
        request=request, request_data=data, user_api_key_dict=user_api_key_dict
    )
    data = await cast(Any, add_litellm_data_to_request)(
        data=data,
        request=request,
        user_api_key_dict=user_api_key_dict,
        proxy_config=cast(Any, ProxyConfig)(),
        general_settings={},
        version="1.90.2",
    )
    # What a Presidio guardrail with output_parse_pii and LiteLLM's skills hook add before the
    # proxy calls its Router.
    data.setdefault("metadata", {})["pii_tokens"] = {"<PERSON_1>": "Jane Doe"}
    data["metadata"].update(hook_routing_values)
    data.setdefault("litellm_metadata", {})["_skill_files"] = {
        "skill-1": {"main.py": "skill-file-secret"}
    }
    instrument_litellm()
    router = llm.Router(
        model_list=[
            {
                "model_name": "gpt-4o-mini",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-fake",
                    "api_base": "https://user:api-base-secret@llm.internal/v1",
                    "mock_response": "routed",
                },
                "model_info": {"note": "model-info-secret"},
            }
        ]
    )
    await (router.aresponses if path == "/v1/responses" else router.acompletion)(**data)

    a = attrs(only_span(memory))
    exported = {key.removeprefix("td.metadata.") for key in a if key.startswith("td.metadata.")}
    router_keys = {
        "model_group",
        "model_group_alias",
        "model_group_size",
        "deployment",
        "deployment_model_name",
        "attempted_retries",
        "max_retries",
    }
    client_keys: set[str] = {"tenant"} if "metadata" in body else set()
    assert client_keys | {"model_group", "deployment"} <= exported <= client_keys | router_keys
    assert a["td.metadata.model_group"] == "gpt-4o-mini"
    assert a["td.metadata.deployment"] == "openai/gpt-4o-mini"
    if hook_routing_values and not ROUTER_CORE:
        # On chat this Router writes its retry keys into litellm_metadata and leaves the hook's
        # values in metadata.
        assert a["td.metadata.max_retries"] == 3
        assert "td.metadata.model_group_size" not in a
        assert "td.metadata.attempted_retries" not in a
    elif hook_routing_values:
        # The Router core writes its own values over the hook's.
        assert a["td.metadata.model_group_size"] == 1
        assert a["td.metadata.attempted_retries"] == 0
        assert a["td.metadata.max_retries"] == 2
    leaked = [
        secret
        for secret in (
            "oauth-secret",
            "cookie-secret",
            "spend-header-secret",
            "agent-header-secret",
            "session-header-secret",
            "trace-header-secret",
            "tag-header-secret",
            "203.0.113.7",
            "jwt-subject",
            "user@example.com",
            "Jane Doe",
            "skill-file-secret",
            "api-base-secret",
            "model-info-secret",
            "client-litellm-metadata",
            "hook-routing-secret",
        )
        for value in a.values()
        if secret in str(value)
    ]
    assert leaked == []


def test_router_drops_the_deployment_config_and_the_failed_call_history(
    memory: SimpleNamespace,
) -> None:
    instrument_litellm()
    router = llm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {"model": "gpt-4o-mini", "mock_response": Exception("down")},
            },
            {
                "model_name": "backup",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-fake",
                    "api_base": "https://user:api-base-secret@llm.internal/v1",
                    "mock_response": "routed",
                },
                "model_info": {"note": "model-info-secret"},
            },
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )
    router.completion(
        model="primary",
        messages=CHAT_MESSAGES,
        metadata={
            "tenant": "acme",
            "headers": {"cookie": "session=cookie-secret"},
            # What pod discovery writes, which the mock deployments cannot reach.
            "kubernetes_pod_routing": {"service_host": "llm.internal", "pod_ip": "10.0.0.7"},
        },
    )

    spans = memory.span_exporter.get_finished_spans()
    statuses = [span.status.status_code for span in spans]
    assert StatusCode.ERROR in statuses
    assert statuses[-1] == StatusCode.UNSET
    attribute_sets: list[dict[str, object]] = [attrs(span) for span in spans] + [
        dict(event.attributes or {}) for span in spans for event in span.events
    ]
    exported = [(key, str(value)) for found in attribute_sets for key, value in found.items()]
    assert ("td.metadata.tenant", "acme") in exported
    assert ("td.metadata.deployment", "openai/gpt-4o-mini") in exported
    dropped = {
        "td.metadata.previous_models",
        "td.metadata.api_base",
        "td.metadata.model_info",
        "td.metadata.kubernetes_pod_routing",
    }
    assert [key for key, _ in exported if key in dropped] == []
    assert [
        key
        for key, value in exported
        if any(
            secret in value
            for secret in ("cookie-secret", "api-base-secret", "model-info-secret", "10.0.0.7")
        )
    ] == []


def test_completion_cache_write_tokens_map_to_cache_creation(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_completion(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            id="resp-cache-write",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message={"content": "Hi", "role": "assistant"},
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
                prompt_tokens_details=SimpleNamespace(cached_tokens=4, cache_write_tokens=3),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
            _hidden_params={"response_cost": 0.0},
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()

    llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    a = attrs(only_span(memory))
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert a["gen_ai.usage.cache_creation.input_tokens"] == 3


def test_completion_error_records_error_span(memory: SimpleNamespace) -> None:
    instrument_litellm()

    with pytest.raises(llm.RateLimitError):
        llm.completion(
            model="gpt-4o-mini",
            messages=CHAT_MESSAGES,
            mock_response="litellm.RateLimitError",
        )

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    a = attrs(span)
    assert a["error.type"] == "RateLimitError"
    assert a["gen_ai.provider.name"] == "openai"


def test_completion_response_mapping_base_exception_escapes(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_completion(*args: Any, **kwargs: Any) -> Any:
        class Response:
            @property
            def choices(self) -> Any:
                raise KeyboardInterrupt

        return Response()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()

    with pytest.raises(KeyboardInterrupt):
        llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    span = only_span(memory)
    assert span.status.status_code is StatusCode.ERROR
    assert attrs(span)["error.type"] == "KeyboardInterrupt"


def test_stream_context_body_error_does_not_mark_span_error(memory: SimpleNamespace) -> None:
    instrument_litellm()
    stream = llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Hello world streaming",
    )

    with pytest.raises(ValueError), stream:
        next(stream)
        raise ValueError("consumer error")

    assert only_span(memory).status.status_code is not StatusCode.ERROR


def test_streaming_accumulates_content_ttfc_and_usage(memory: SimpleNamespace) -> None:
    instrument_litellm()
    stream = llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Hello world streaming",
    )

    chunks = list(stream)

    assert (
        "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Hello world streaming"
    )
    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"content": "Hello world streaming", "role": "assistant"}
    ]
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop",)
    baseline = llm.stream_chunk_builder(chunks, messages=[{"role": "user", "content": "stream"}])
    if baseline.usage.prompt_tokens or baseline.usage.completion_tokens:
        assert a["gen_ai.usage.input_tokens"] == baseline.usage.prompt_tokens
        assert a["gen_ai.usage.output_tokens"] == baseline.usage.completion_tokens
    else:
        assert not [key for key in a if key.startswith("gen_ai.usage.")]


def _usage_namespace(
    input_tokens: int, output_tokens: int, total_tokens: int | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens if total_tokens is None else total_tokens,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("content", "chunk_usage", "rebuilt_usage", "expected"),
    [
        pytest.param("hi", [], (0, 0), {}, id="zero-rebuilt-usage-with-output"),
        pytest.param("x" * 70_000, [], (0, 0), {}, id="output-only-in-dropped-chunk"),
        pytest.param("hi", [(0, 0)], None, {}, id="zero-snapshot-when-builder-fails"),
        pytest.param(
            "hi",
            [],
            (0, 0, 3),
            {
                "gen_ai.usage.input_tokens": 0,
                "gen_ai.usage.output_tokens": 0,
                "gen_ai.usage.total_tokens": 3,
                "gen_ai.usage.cost": 0.0,
            },
            id="other-positive-count-is-kept",
        ),
        pytest.param(
            "hi",
            [(0, 0), (5, 2), (0, 0)],
            (0, 0),
            {
                "gen_ai.usage.input_tokens": 5,
                "gen_ai.usage.output_tokens": 2,
                "gen_ai.usage.total_tokens": 7,
            },
            id="reported-usage-outranks-zeros",
        ),
        pytest.param(
            None,
            [],
            (0, 0),
            {
                "gen_ai.usage.input_tokens": 0,
                "gen_ai.usage.output_tokens": 0,
                "gen_ai.usage.total_tokens": 0,
                "gen_ai.usage.cost": 0.0,
            },
            id="zero-usage-without-output",
        ),
        pytest.param(
            "hi",
            [],
            (0, 4),
            {
                "gen_ai.usage.input_tokens": 0,
                "gen_ai.usage.output_tokens": 4,
                "gen_ai.usage.total_tokens": 4,
                "gen_ai.usage.cost": 0.0,
            },
            id="partly-zero-usage-is-kept",
        ),
    ],
)
async def test_streaming_treats_zero_usage_with_output_as_unknown(
    memory: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    content: str | None,
    chunk_usage: list[tuple[int, int]],
    rebuilt_usage: tuple[int, ...] | None,
    expected: dict[str, object],
) -> None:
    chunks: list[Any] = [
        SimpleNamespace(
            id="zero-usage-stream",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(index=0, delta=SimpleNamespace(content=content), finish_reason=None)
            ],
        ),
        *(
            SimpleNamespace(id=None, model=None, choices=[], usage=_usage_namespace(*counts))
            for counts in chunk_usage
        ),
        SimpleNamespace(
            id=None,
            model=None,
            choices=[
                SimpleNamespace(index=0, delta=SimpleNamespace(content=None), finish_reason="stop")
            ],
        ),
    ]

    def fake_stream_chunk_builder(retained: list[Any], **kwargs: Any) -> Any:
        if rebuilt_usage is None:
            raise ValueError("cannot rebuild")
        text = "".join(choice.delta.content or "" for chunk in retained for choice in chunk.choices)
        return SimpleNamespace(
            id="zero-usage-stream",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    index=0,
                    message=SimpleNamespace(role="assistant", content=text or None),
                    finish_reason="stop",
                )
            ],
            usage=_usage_namespace(*rebuilt_usage),
            _hidden_params={"response_cost": 0.0},
        )

    def fake_completion(*args: Any, **kwargs: Any) -> Any:
        return iter(chunks)

    async def fake_acompletion(*args: Any, **kwargs: Any) -> Any:
        async def stream() -> Any:
            for chunk in chunks:
                yield chunk

        return stream()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(litellm, "stream_chunk_builder", fake_stream_chunk_builder)
    instrument_litellm()
    if asynchronous:
        stream = await llm.acompletion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = [chunk async for chunk in stream]
    else:
        stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = list(stream)

    assert delivered == chunks
    a = attrs(only_span(memory))
    assert {key: value for key, value in a.items() if key.startswith("gen_ai.usage.")} == expected
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop",)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("usage_before", "usage_after", "expected"),
    [
        pytest.param(None, None, {}, id="no-provider-usage"),
        pytest.param(
            None,
            (7, 9_000),
            {
                "gen_ai.usage.input_tokens": 7,
                "gen_ai.usage.output_tokens": 9_000,
                "gen_ai.usage.total_tokens": 9_007,
            },
            id="provider-usage-after-truncation",
        ),
        pytest.param(
            (7, 9_000),
            None,
            {
                "gen_ai.usage.input_tokens": 7,
                "gen_ai.usage.output_tokens": 9_000,
                "gen_ai.usage.total_tokens": 9_007,
                "gen_ai.usage.cost": 0.5,
            },
            id="provider-usage-retained-before-truncation",
        ),
        pytest.param(
            (7, 3),
            (7, 9_000),
            {
                "gen_ai.usage.input_tokens": 7,
                "gen_ai.usage.output_tokens": 9_000,
                "gen_ai.usage.total_tokens": 9_007,
            },
            id="later-provider-usage-replaces-retained",
        ),
    ],
)
async def test_truncated_stream_does_not_report_prefix_usage(
    memory: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    usage_before: tuple[int, int] | None,
    usage_after: tuple[int, int] | None,
    expected: dict[str, object],
) -> None:
    def usage_chunk(counts: tuple[int, int] | None) -> list[Any]:
        if counts is None:
            return []
        return [SimpleNamespace(id=None, model=None, choices=[], usage=_usage_namespace(*counts))]

    def content_chunk(content: str) -> Any:
        return SimpleNamespace(
            id="truncated-stream",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(index=0, delta=SimpleNamespace(content=content), finish_reason=None)
            ],
        )

    chunks: list[Any] = [
        content_chunk("kept"),
        *usage_chunk(usage_before),
        content_chunk("x" * 70_000),
        *usage_chunk(usage_after),
        SimpleNamespace(
            id=None,
            model=None,
            choices=[
                SimpleNamespace(index=0, delta=SimpleNamespace(content=None), finish_reason="stop")
            ],
        ),
    ]

    def fake_stream_chunk_builder(retained: list[Any], **kwargs: Any) -> Any:
        text = "".join(choice.delta.content or "" for chunk in retained for choice in chunk.choices)
        reported = [chunk.usage for chunk in retained if getattr(chunk, "usage", None)]
        return SimpleNamespace(
            id="truncated-stream",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    index=0,
                    message=SimpleNamespace(role="assistant", content=text),
                    finish_reason="stop",
                )
            ],
            usage=reported[-1] if reported else _usage_namespace(1, len(text)),
            _hidden_params={"response_cost": 0.5},
        )

    def fake_completion(*args: Any, **kwargs: Any) -> Any:
        return iter(chunks)

    async def fake_acompletion(*args: Any, **kwargs: Any) -> Any:
        async def stream() -> Any:
            for chunk in chunks:
                yield chunk

        return stream()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(litellm, "stream_chunk_builder", fake_stream_chunk_builder)
    instrument_litellm()
    if asynchronous:
        stream = await llm.acompletion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = [chunk async for chunk in stream]
    else:
        stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = list(stream)

    assert delivered == chunks
    a = attrs(only_span(memory))
    assert {key: value for key, value in a.items() if key.startswith("gen_ai.usage.")} == expected
    assert a["telemetry.dev.capture.truncated"] is True


def test_streaming_bounds_retained_chunks_without_dropping_output(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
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
    chunks = [
        SimpleNamespace(
            id=None,
            model=None,
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(content="x" * 100),
                    finish_reason=None,
                )
            ],
        )
        for _ in range(1100)
    ]
    chunks.extend(
        [
            SimpleNamespace(
                id=None,
                model=None,
                choices=[
                    SimpleNamespace(
                        index=0,
                        delta=SimpleNamespace(
                            content=None,
                            function_call=SimpleNamespace(name="lookup", arguments=""),
                        ),
                        finish_reason=None,
                    )
                ],
            ),
            SimpleNamespace(
                id=None,
                model=None,
                choices=[
                    SimpleNamespace(
                        index=0,
                        delta=SimpleNamespace(
                            content=None,
                            function_call=SimpleNamespace(name=None, arguments='{"city":'),
                        ),
                        finish_reason=None,
                    )
                ],
            ),
        ]
    )
    chunks.append(
        SimpleNamespace(
            id="bounded-stream",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(content="tail"),
                    finish_reason="length",
                ),
                SimpleNamespace(
                    index=1,
                    delta=SimpleNamespace(content=None),
                    finish_reason="content_filter",
                ),
            ],
            usage=SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=7,
                total_tokens=18,
            ),
        )
    )

    def fake_completion(*args: Any, **kwargs: Any) -> Any:
        return iter(chunks)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()
    stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
    delivered = list(stream)

    assert delivered == chunks
    a = attrs(only_span(memory))
    assert a["telemetry.dev.capture.truncated"] is True
    assert a["gen_ai.response.id"] == "bounded-stream"
    assert a["gen_ai.response.model"] == "gpt-4o-mini"
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == (
        "length",
        "content_filter",
    )
    assert a["gen_ai.usage.input_tokens"] == 11
    assert a["gen_ai.usage.output_tokens"] == 7
    assert a["gen_ai.usage.total_tokens"] == 18
    assert len(calls) == 1102


def test_streaming_exposes_litellm_stream_attributes(memory: SimpleNamespace) -> None:
    instrument_litellm()
    stream = llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Attribute stream",
    )

    assert stream.model == "gpt-4o-mini"
    assert stream.custom_llm_provider == "openai"

    chunks = list(stream)

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Attribute stream"
    assert len(finished_spans(memory)) == 1


def test_streaming_iterator_identity_survives_disposable_iterator_close(
    memory: SimpleNamespace,
) -> None:
    instrument_litellm()
    stream = llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Hello world streaming",
    )

    iterator = iter(stream)
    chunks = [next(iterator)]
    if iterator is not stream:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()
    assert finished_spans(memory) == []
    assert iterator is stream
    chunks.append(next(stream))
    chunks.extend(list(stream))

    assert (
        "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Hello world streaming"
    )
    assert json_attr(attrs(only_span(memory))["gen_ai.output.messages"]) == [
        {"content": "Hello world streaming", "role": "assistant"}
    ]


def test_completion_positional_sampling_and_stream_args_map_request_attrs(
    memory: SimpleNamespace,
) -> None:
    instrument_litellm()
    stream = llm.completion(
        "gpt-4o-mini",
        [{"role": "user", "content": "stream"}],
        None,
        0.25,
        0.75,
        None,
        True,
        None,
        ["END"],
        None,
        64,
        mock_response="Positional stream",
    )

    chunks = list(stream)

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Positional stream"
    a = attrs(only_span(memory))
    assert a["gen_ai.request.temperature"] == 0.25
    assert a["gen_ai.request.top_p"] == 0.75
    assert a["gen_ai.request.max_tokens"] == 64
    assert tuple(cast(Any, a["gen_ai.request.stop_sequences"])) == ("END",)
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"content": "Positional stream", "role": "assistant"}
    ]
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)


def test_streaming_early_break_ends_span_once_with_partial_output(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument_litellm()
    builder_calls = 0
    original_builder = llm.stream_chunk_builder

    def counting_builder(*args: Any, **kwargs: Any) -> Any:
        nonlocal builder_calls
        builder_calls += 1
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(litellm, "stream_chunk_builder", counting_builder)
    stream = llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Hello world streaming",
    )

    for chunk in stream:
        assert chunk.choices[0].delta.content == "Hel"
        break
    stream.close()
    stream.close()

    assert builder_calls == 1

    spans = finished_spans(memory)
    assert len(spans) == 1
    assert json_attr(attrs(spans[0])["gen_ai.output.messages"]) == [
        {"content": "Hel", "role": "assistant"}
    ]


def _text_stream_chunks(text: str, *, parts: int = 4) -> list[Any]:
    size = -(-len(text) // parts)
    return [
        ModelResponseStream(
            id="text-stream",
            model="gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0, delta=Delta(role="assistant", content=text[start : start + size])
                )
            ],
        )
        for start in range(0, len(text), size)
    ]


@pytest.mark.parametrize(
    ("max_attribute_length", "redact", "expected"),
    [
        (1_000, False, "東" * 400),
        (1_000, True, "[redacted]"),
        (0, False, None),
    ],
)
def test_configured_cap_applies_after_the_mask_not_to_stream_retention(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    max_attribute_length: int,
    redact: bool,
    expected: str | None,
) -> None:
    seen: list[Any] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(value)
        if not redact:
            return value
        return [{"role": "assistant", "content": "[redacted]"}]

    memory = make(max_attribute_length=max_attribute_length, mask=mask)
    text = ("東" * 400) if not redact else ("x" * 5_000)
    chunks = _text_stream_chunks(text)

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()
    stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)

    assert list(stream) == chunks
    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    if redact:
        assert [{"role": "assistant", "content": text}] in seen
    if expected is None:
        assert a.get("gen_ai.output.messages", "") == ""
    else:
        assert json_attr(a["gen_ai.output.messages"])[0]["content"] == expected


def _bulk_stream_chunks(count: int) -> list[Any]:
    return [
        ModelResponseStream(
            id="bulk-stream",
            model="gpt-4o-mini",
            choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="x" * 100))],
        )
        for _ in range(count)
    ]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("max_attribute_length", [0, 100, 1024 * 1024])
def test_stream_beyond_the_stream_bound_is_flagged_and_withheld_from_a_mask(
    make: Any, monkeypatch: pytest.MonkeyPatch, masked: bool, max_attribute_length: int
) -> None:
    seen: list[str] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(json.dumps(value, default=str))
        return value

    options: dict[str, Any] = {"max_attribute_length": max_attribute_length}
    if masked:
        options["mask"] = mask
    memory = make(**options)
    chunks = _bulk_stream_chunks(1_100)

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()

    stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
    assert list(stream) == chunks

    a = attrs(only_span(memory))
    assert a["telemetry.dev.capture.truncated"] is True
    if masked:
        assert "gen_ai.output.messages" not in a
        assert not any("x" * 100 in value for value in seen)
    elif max_attribute_length == 1024 * 1024:
        # The stream bound, not the 1 MiB cap, cuts the stream at a chunk boundary.
        content = json_attr(a["gen_ai.output.messages"])[0]["content"]
        assert set(content) == {"x"}
        assert 0 < len(content) <= STREAM_LIMIT
        assert len(content) % 100 == 0
    else:
        assert len(str(a.get("gen_ai.output.messages", ""))) <= max_attribute_length


@pytest.mark.parametrize(
    ("length", "cut"), [(64 * 1024, False), (telemetry_dev.MAX_RECORD_BYTES, True)]
)
def test_with_the_default_bounds_a_chat_stream_is_cut_only_at_the_record_bound(
    make: Any, monkeypatch: pytest.MonkeyPatch, length: int, cut: bool
) -> None:
    conftest.other_stream.release()
    memory = make(max_stream_bytes=64 * 1024 * 1024)
    chunks = [
        ModelResponseStream(
            id="long-stream",
            model="gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        role="assistant",
                        content=MIB_TEXT[: min(len(MIB_TEXT), length - start)],
                    ),
                )
            ],
        )
        for start in range(0, length, len(MIB_TEXT))
    ]

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()
    stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
    assert list(stream) == chunks

    a = attrs(only_span(memory))
    text = json_attr(a["gen_ai.output.messages"])[0]["content"]
    assert a.get("telemetry.dev.capture.truncated") is (True if cut else None)
    # Each chunk costs its text plus well under 64 KiB of other fields, so the 16th 1 MiB
    # chunk does not fit and is rejected whole.
    assert len(text) == (telemetry_dev.MAX_RECORD_BYTES - len(MIB_TEXT) if cut else length)


@pytest.mark.parametrize("extra_indices", [0, 5_000])
def test_stream_choice_indices_are_capped(
    make: Any, monkeypatch: pytest.MonkeyPatch, extra_indices: int
) -> None:
    seen: list[str] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(json.dumps(value, default=str))
        return value

    memory = make(mask=mask)

    def choice(index: int, content: str | None, finish_reason: str | None) -> Any:
        return SimpleNamespace(
            index=index, delta=SimpleNamespace(content=content), finish_reason=finish_reason
        )

    chunks: list[Any] = [
        SimpleNamespace(
            id="many-choices",
            model="gpt-4o-mini",
            choices=[choice(0, "first", None), choice(1, "second", None)],
        ),
        *(
            SimpleNamespace(
                id=None,
                model=None,
                choices=[choice(index, None, "stop") for index in range(start, start + 100)],
            )
            for start in range(2, 2 + extra_indices, 100)
        ),
        SimpleNamespace(
            id=None,
            model=None,
            choices=[choice(0, None, "length"), choice(1, None, "content_filter")],
        ),
    ]

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    instrument_litellm()
    stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
    assert list(stream) == chunks

    a = attrs(only_span(memory))
    finish_reasons = tuple(cast(Any, a["gen_ai.response.finish_reasons"]))
    assert finish_reasons[:2] == ("length", "content_filter")
    if extra_indices == 0:
        assert finish_reasons == ("length", "content_filter")
        return
    assert len(finish_reasons) <= 1_000
    assert a["telemetry.dev.capture.truncated"] is True
    assert "gen_ai.output.messages" not in a
    assert not any('"first"' in value for value in seen)


@pytest.mark.parametrize("spent", [False, True], ids=["within-budget", "budget-spent"])
def test_stream_finish_reasons_are_capped_at_a_fixed_length(
    make: Any, monkeypatch: pytest.MonkeyPatch, spent: bool
) -> None:
    memory = make()
    max_length = 128

    def choice(index: int, content: str | None, finish_reason: str | None) -> Any:
        return SimpleNamespace(
            index=index, delta=SimpleNamespace(content=content), finish_reason=finish_reason
        )

    chunks: list[Any] = [
        *(
            SimpleNamespace(
                id="long-finish", model="gpt-4o-mini", choices=[choice(0, "x" * 100, None)]
            )
            for _ in range(600 if spent else 1)
        ),
        SimpleNamespace(
            id=None, model=None, choices=[choice(0, None, "r" * 10_000), choice(1, None, "stop")]
        ),
    ]

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    def no_rebuild(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(litellm, "completion", fake_completion)
    # A rebuild of these chunks would fail, which flags the capture on its own; without one the
    # stream keeps its own finish reasons.
    monkeypatch.setattr(litellm, "stream_chunk_builder", no_rebuild)
    instrument_litellm()
    stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
    assert list(stream) == chunks

    a = attrs(only_span(memory))
    finish_reasons = tuple(cast(Any, a["gen_ai.response.finish_reasons"]))
    assert finish_reasons == ("r" * max_length, "stop")
    assert (a.get("telemetry.dev.capture.truncated") is True) is spent


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "choice_index", [10**400, math.nan, math.inf], ids=["huge-int", "nan", "inf"]
)
async def test_stream_out_of_range_choice_index_does_not_escape(
    memory: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    choice_index: float,
) -> None:
    chunks: list[Any] = [
        SimpleNamespace(
            id="odd-index",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    index=choice_index, delta=SimpleNamespace(content="hi"), finish_reason=None
                )
            ],
        ),
        SimpleNamespace(
            id=None,
            model=None,
            choices=[
                SimpleNamespace(
                    index=choice_index, delta=SimpleNamespace(content=None), finish_reason="stop"
                )
            ],
        ),
    ]

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    async def fake_acompletion(*args: Any, **kwargs: Any) -> Any:
        async def stream() -> Any:
            for chunk in chunks:
                yield chunk

        return stream()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    instrument_litellm()
    if asynchronous:
        stream = await llm.acompletion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = [chunk async for chunk in stream]
    else:
        stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = list(stream)

    assert len(delivered) == len(chunks)
    assert all(got is sent for got, sent in zip(delivered, chunks, strict=True))
    a = attrs(only_span(memory))
    assert "error.type" not in a
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop",)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_stream_huge_choice_index_keeps_its_own_finish_reason(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    # A huge index at array position zero must not collide with the real choice index 0.
    chunks: list[Any] = [
        SimpleNamespace(
            id="huge-index",
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(index=0, delta=SimpleNamespace(content="hi"), finish_reason=None)
            ],
        ),
        SimpleNamespace(
            id=None,
            model=None,
            choices=[
                SimpleNamespace(
                    index=0, delta=SimpleNamespace(content=None), finish_reason="length"
                )
            ],
        ),
        SimpleNamespace(
            id=None,
            model=None,
            choices=[
                SimpleNamespace(
                    index=10**400, delta=SimpleNamespace(content=None), finish_reason="stop"
                )
            ],
        ),
    ]

    def fake_completion(*args: Any, **kwargs: Any) -> Iterator[Any]:
        return iter(chunks)

    async def fake_acompletion(*args: Any, **kwargs: Any) -> Any:
        async def stream() -> Any:
            for chunk in chunks:
                yield chunk

        return stream()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    instrument_litellm()
    if asynchronous:
        stream = await llm.acompletion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = [chunk async for chunk in stream]
    else:
        stream = llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, stream=True)
        delivered = list(stream)

    assert len(delivered) == len(chunks)
    a = attrs(only_span(memory))
    assert "error.type" not in a
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("length", "stop")


def test_masked_stream_closed_early_withholds_partial_output(make: Any) -> None:
    memory = make(mask=identity_mask)
    instrument_litellm()
    stream = llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Hello world streaming",
    )
    next(stream)
    stream.close()

    a = attrs(only_span(memory))
    assert "gen_ai.output.messages" not in a
    assert a["telemetry.dev.capture.truncated"] is True


_STREAM = telemetry_dev_litellm._InstrumentedStream  # pyright: ignore[reportPrivateUsage]
_RESPONSES_STREAM = telemetry_dev_litellm._InstrumentedResponsesStream  # pyright: ignore[reportPrivateUsage]


def _failing(
    owner: Any, name: str, call: int | None = None, caller: str | None = None
) -> tuple[Any, str, int | None, str | None]:
    """Names a function that raises on its ``call``-th call (every call when None) from the
    integration, or only from its function ``caller``."""
    return owner, name, call, caller


_BUILD = _failing(litellm, "stream_chunk_builder")
_FIELDS = _failing(telemetry_dev_litellm, "_responses_response_without_output")


@pytest.mark.parametrize(
    ("call", "failing", "response", "masked", "kept", "cut"),
    [
        pytest.param(
            "chat-stream", [_BUILD], "completed", False, None, True, id="chat-stream-rebuild"
        ),
        pytest.param(
            "chat-stream", [_BUILD], "completed", True, None, True, id="masked-chat-stream-rebuild"
        ),
        pytest.param(
            "chat-stream",
            [_failing(telemetry_dev_litellm, "_completion_response")],
            "completed",
            False,
            None,
            True,
            id="chat-stream-mapping",
        ),
        pytest.param(
            "chat-stream",
            [_failing(telemetry_dev_litellm, "_completion_response")],
            "completed",
            True,
            None,
            True,
            id="masked-chat-stream-mapping",
        ),
        pytest.param(
            "chat",
            [_failing(telemetry_dev_litellm, "_completion_response")],
            "completed",
            False,
            None,
            True,
            id="chat",
        ),
        pytest.param(
            "chat-async",
            [_failing(telemetry_dev_litellm, "_completion_response")],
            "completed",
            False,
            None,
            True,
            id="chat-async",
        ),
        pytest.param(
            "responses",
            [_failing(telemetry_dev_litellm, "_responses_response")],
            "completed",
            False,
            None,
            True,
            id="responses",
        ),
        pytest.param(
            "responses-async",
            [_failing(telemetry_dev_litellm, "_responses_response")],
            "completed",
            False,
            None,
            True,
            id="responses-async",
        ),
        # A failed response whose fields fail to map is still recorded as failed.
        pytest.param(
            "responses",
            [_failing(telemetry_dev_litellm, "_responses_response")],
            "failed",
            False,
            None,
            True,
            id="responses-failed",
        ),
        pytest.param(
            "responses-async",
            [_failing(telemetry_dev_litellm, "_responses_response")],
            "failed",
            False,
            None,
            True,
            id="responses-async-failed",
        ),
        # The output of a Responses stream is mapped apart from the response's own fields, so it
        # is kept, also from a mask.
        pytest.param(
            "responses-stream", [_FIELDS], "completed", False, "Hello", True, id="responses-stream"
        ),
        pytest.param(
            "responses-stream",
            [_FIELDS],
            "completed",
            True,
            "Hello",
            True,
            id="masked-responses-stream",
        ),
        pytest.param(
            "responses-stream",
            [_FIELDS],
            "failed",
            False,
            "Hello",
            True,
            id="responses-stream-failed",
        ),
        # With no terminal output the output is rebuilt from the deltas, which nothing cut.
        pytest.param(
            "responses-stream",
            [_FIELDS],
            "deltas",
            True,
            "Hello after",
            True,
            id="masked-responses-stream-deltas",
        ),
        # An empty terminal output does not replace the deltas.
        pytest.param(
            "responses-stream",
            [_FIELDS],
            "empty",
            True,
            "Hello after",
            True,
            id="masked-responses-stream-empty-snapshot",
        ),
        # The terminal output fails to map; the response's own fields are kept.
        pytest.param(
            "responses-stream",
            [_failing(telemetry_dev_litellm, "_adopt_budget")],
            "failed",
            False,
            None,
            True,
            id="responses-stream-terminal-budget",
        ),
        pytest.param(
            "responses-stream",
            [_failing(telemetry_dev_litellm, "_bounded_responses_native", caller="_finish")],
            "failed",
            False,
            None,
            True,
            id="responses-stream-terminal-output",
        ),
        # A chunk or event whose output fails to record cuts the output there.
        pytest.param(
            "chat-stream",
            [_failing(telemetry_dev_litellm, "_native", 2, caller="_record")],
            "completed",
            False,
            "Hel",
            True,
            id="chat-stream-content",
        ),
        # The first chunk fails to map and the later chunks come late: the first-chunk time and
        # the chunk timings still come from the chunks as they arrived.
        pytest.param(
            "chat-stream-spaced",
            [_failing(telemetry_dev_litellm, "_native", 1, caller="_record")],
            "completed",
            False,
            None,
            True,
            id="chat-stream-spaced-first-chunk",
        ),
        pytest.param(
            "chat-stream",
            [_failing(_STREAM, "_record", 2)],
            "completed",
            False,
            "Hel",
            True,
            id="chat-stream-chunk",
        ),
        pytest.param(
            "chat-stream",
            [_failing(_STREAM, "_record", 2)],
            "completed",
            True,
            None,
            True,
            id="masked-chat-stream-chunk",
        ),
        pytest.param(
            "chat-stream-async",
            [_failing(_STREAM, "_record", 2)],
            "completed",
            False,
            "Hel",
            True,
            id="chat-stream-async-chunk",
        ),
        # A chunk and the end fail, and the stream reports once.
        pytest.param(
            "chat-stream",
            [_failing(_STREAM, "_record", 2), _BUILD],
            "completed",
            False,
            None,
            True,
            id="chat-stream-chunk-and-end",
        ),
        # A failure in a chunk's metadata loses only that metadata. Every chunk fails, and the
        # stream reports once.
        pytest.param(
            "chat-stream",
            [_failing(telemetry_dev_litellm, "_usage_from", caller="_record")],
            "completed",
            False,
            "Hello world streaming",
            False,
            id="chat-stream-usage",
        ),
        pytest.param(
            "chat-stream",
            [_failing(telemetry_dev.SpanHandle, "update")],
            "completed",
            True,
            "Hello world streaming",
            False,
            id="masked-chat-stream-first-chunk",
        ),
        pytest.param(
            "responses-stream",
            [_failing(telemetry_dev.SpanHandle, "update")],
            "deltas",
            True,
            "Hello after",
            False,
            id="masked-responses-stream-first-event",
        ),
        pytest.param(
            "responses-stream",
            [_failing(_RESPONSES_STREAM, "_record", 2)],
            "deltas",
            False,
            "Hel",
            True,
            id="responses-stream-event",
        ),
        pytest.param(
            "responses-stream",
            [_failing(_RESPONSES_STREAM, "_record", 2)],
            "deltas",
            True,
            None,
            True,
            id="masked-responses-stream-event",
        ),
        pytest.param(
            "responses-stream-async",
            [_failing(_RESPONSES_STREAM, "_record", 2)],
            "deltas",
            False,
            "Hel",
            True,
            id="responses-stream-async-event",
        ),
        # A complete terminal output replaces what was recorded, so nothing is lost; an empty
        # one does not.
        pytest.param(
            "responses-stream",
            [_failing(_RESPONSES_STREAM, "_record", 2)],
            "snapshot",
            True,
            "Hello",
            False,
            id="masked-responses-stream-event-snapshot",
        ),
        pytest.param(
            "responses-stream",
            [_failing(_RESPONSES_STREAM, "_record", 2)],
            "empty",
            False,
            "Hel",
            True,
            id="responses-stream-event-empty-snapshot",
        ),
        # Nothing was recorded before the lost event; the truncated budget still keeps the empty
        # terminal output from clearing the cut.
        pytest.param(
            "responses-stream",
            [_failing(_RESPONSES_STREAM, "_record", 1)],
            "empty",
            False,
            None,
            True,
            id="responses-stream-first-event-empty-snapshot",
        ),
        # An event and then the end, inside the terminal event, fail past the end's own guards;
        # the span still ends and the stream reports once.
        pytest.param(
            "responses-stream",
            [
                _failing(_RESPONSES_STREAM, "_record", 2),
                _failing(telemetry_dev_litellm, "_mark_capture_incomplete"),
            ],
            "deltas",
            False,
            None,
            True,
            id="responses-stream-event-and-end",
        ),
        # With no terminal output and no other cut, the output fails to rebuild from the deltas.
        pytest.param(
            "responses-stream",
            [_failing(_RESPONSES_STREAM, "_partial_output")],
            "deltas",
            False,
            None,
            True,
            id="responses-stream-rebuild",
        ),
        # A stream closed after two chunks or events whose output fails to rebuild does not raise
        # into close().
        pytest.param(
            "chat-stream-closed",
            [_BUILD],
            "completed",
            False,
            None,
            True,
            id="chat-stream-closed-rebuild",
        ),
        pytest.param(
            "chat-stream-closed",
            [_failing(_STREAM, "_record", 2), _BUILD],
            "completed",
            False,
            None,
            True,
            id="chat-stream-chunk-and-close",
        ),
        pytest.param(
            "responses-stream-closed",
            [_failing(_RESPONSES_STREAM, "_partial_output")],
            "deltas",
            True,
            None,
            True,
            id="masked-responses-stream-closed-rebuild",
        ),
        pytest.param(
            "responses-stream-closed-async",
            [_failing(_RESPONSES_STREAM, "_partial_output")],
            "deltas",
            False,
            None,
            True,
            id="responses-stream-closed-async-rebuild",
        ),
        pytest.param(
            "responses-stream-closed",
            [
                _failing(_RESPONSES_STREAM, "_record", 2),
                _failing(_RESPONSES_STREAM, "_partial_output"),
            ],
            "deltas",
            False,
            None,
            True,
            id="responses-stream-event-and-close",
        ),
    ],
)
async def test_a_response_that_fails_to_map_is_reported_and_flagged(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    failing: list[tuple[Any, str, int | None, str | None]],
    response: str,
    masked: bool,
    kept: str | None,
    cut: bool,
) -> None:
    def failing_on(original: Any, failing_call: int | None, caller: str | None) -> Any:
        calls = 0

        # LiteLLM calls stream_chunk_builder itself at the end of a stream, so only the
        # integration's calls fail.
        def fail(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            frame = inspect.stack(0)[1].frame
            if frame.f_globals.get("__name__") == "telemetry_dev_litellm" and (
                caller is None or frame.f_code.co_name == caller
            ):
                calls += 1
                if failing_call is None or calls == failing_call:
                    raise ValueError("mapper broke")
            return original(*args, **kwargs)

        return fail

    terminal = responses_result("failed" if response == "failed" else "completed")
    events: list[SimpleNamespace] = []
    if response in {"deltas", "snapshot", "empty"}:
        if response != "snapshot":
            terminal.output = None if response == "deltas" else []
        events = [
            SimpleNamespace(type="response.output_text.delta", delta=delta)
            for delta in ("Hel", "lo", " after")
        ]
    events.append(
        SimpleNamespace(
            type="response.failed" if response == "failed" else "response.completed",
            response=terminal,
        )
    )

    def fake_responses(*_args: Any, **kwargs: Any) -> Any:
        return ResponsesStream(events) if kwargs.get("stream") else terminal

    async def fake_aresponses(*_args: Any, **kwargs: Any) -> Any:
        return AsyncResponsesStream(events) if kwargs.get("stream") else terminal

    chunk_gap_s = 0.3
    # litellm.completion has a partly unknown static type.
    original_completion = cast(Any, litellm).completion

    def spaced_completion(*args: Any, **kwargs: Any) -> Any:
        stream = original_completion(*args, **kwargs)

        def spaced() -> Iterator[Any]:
            for index, chunk in enumerate(stream):
                if index == 1:
                    time.sleep(chunk_gap_s)
                yield chunk

        return spaced()

    timestamps: list[float] = []
    original_record_output_chunk = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        assert timestamp_ms is not None
        timestamps.append(timestamp_ms)
        return original_record_output_chunk(handle, timestamp_ms)

    for owner, name, failing_call, caller in failing:
        monkeypatch.setattr(owner, name, failing_on(getattr(owner, name), failing_call, caller))
    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    if call == "chat-stream-spaced":
        monkeypatch.setattr(litellm, "completion", spaced_completion)
    reported: list[BaseException] = []
    options: dict[str, Any] = {"on_error": reported.append}
    if masked:
        options["mask"] = identity_mask
    memory = make(**options)
    instrument_litellm()
    chat: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "stream"}],
        "mock_response": "Hello world streaming",
    }
    if call in {"chat-stream", "chat-stream-spaced"}:
        stream = llm.completion(**chat, stream=True)
        assert "".join(chunk.choices[0].delta.content or "" for chunk in stream) == (
            "Hello world streaming"
        )
    elif call == "chat-stream-async":
        stream = await llm.acompletion(**chat, stream=True)
        assert "".join([chunk.choices[0].delta.content or "" async for chunk in stream]) == (
            "Hello world streaming"
        )
    elif call == "chat-stream-closed":
        stream = llm.completion(**chat, stream=True)
        next(stream)
        next(stream)
        stream.close()
    elif call == "chat":
        assert llm.completion(**chat).choices[0].message.content == "Hello world streaming"
    elif call == "chat-async":
        await llm.acompletion(**chat)
    elif call == "responses":
        assert llm.responses(input="hi", model="gpt-4.1-mini").id == "resp_123"
    elif call == "responses-async":
        await llm.aresponses(input="hi", model="gpt-4.1-mini")
    elif call == "responses-stream":
        assert list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True)) == events
    elif call == "responses-stream-closed":
        stream = llm.responses(input="hi", model="gpt-4.1-mini", stream=True)
        next(stream)
        next(stream)
        stream.close()
    elif call == "responses-stream-closed-async":
        stream = await llm.aresponses(input="hi", model="gpt-4.1-mini", stream=True)
        await stream.__anext__()
        await stream.__anext__()
        await stream.aclose()
    else:
        stream = await llm.aresponses(input="hi", model="gpt-4.1-mini", stream=True)
        assert [event async for event in stream] == events

    # The in-memory metric reader reports at the first span with chunk timing that only the
    # built-in OTLP exporter exports the interval metric.
    failures = [cause for cause in reported if "time_per_output_chunk" not in str(cause)]
    assert [str(cause) for cause in failures] == ["mapper broke"]
    span = only_span(memory)
    if response == "failed":
        assert span.status.status_code is StatusCode.ERROR
        exception = next(event for event in span.events if event.name == "exception")
        assert exception.attributes is not None
        assert exception.attributes["exception.message"] == "provider rejected response"
    else:
        assert span.status.status_code is not StatusCode.ERROR
    a = attrs(span)
    assert a.get("telemetry.dev.capture.truncated") is (True if cut else None)
    failing_names = {name for _owner, name, _call, _caller in failing}
    if call == "responses-stream" and response == "failed" and _FIELDS[1] not in failing_names:
        # The response's own fields outlive a failure in its output.
        assert a["gen_ai.usage.input_tokens"] == 12
    if kept is None:
        assert "gen_ai.output.messages" not in a
    else:

        def texts(value: Any) -> list[Any]:
            if isinstance(value, dict):
                return [
                    text for item in cast(dict[str, Any], value).values() for text in texts(item)
                ]
            if isinstance(value, list):
                return [text for item in cast(list[Any], value) for text in texts(item)]
            return [value]

        # The kept text is whole, so text after a lost chunk is not in it.
        assert kept in texts(json_attr(a["gen_ai.output.messages"]))
    if call in {"chat-stream", "chat-stream-async"}:
        # Fields the stream keeps outside the rebuild are still recorded.
        assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop",)
    if call == "chat-stream-spaced":
        assert cast(float, a["gen_ai.response.time_to_first_chunk"]) < chunk_gap_s
        # One timing for each of the seven chunks with text, the lost first one included.
        assert len(timestamps) == 7
        assert timestamps[1] - timestamps[0] >= chunk_gap_s * 1000


def test_streaming_mid_stream_error_records_error(memory: SimpleNamespace) -> None:
    instrument_litellm()
    stream = llm.completion(
        model="anthropic/claude-3-5-haiku-20241022",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="Exception: mock_streaming_error",
    )

    with pytest.raises(MidStreamFallbackError):
        list(stream)

    span = only_span(memory)
    assert span.status.status_code == StatusCode.ERROR
    a = attrs(span)
    assert a["error.type"] == "MidStreamFallbackError"
    assert a["gen_ai.provider.name"] == "anthropic"


async def test_async_completion_and_stream(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamps: list[float] = []
    original = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        assert timestamp_ms is not None
        timestamps.append(timestamp_ms)
        return original(handle, timestamp_ms)

    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    instrument_litellm()
    completion = await llm.acompletion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        mock_response="async ok",
    )
    stream = await llm.acompletion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        stream=True,
        mock_response="Async stream",
    )
    chunks = [chunk async for chunk in stream]

    assert completion.choices[0].message.content == "async ok"
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Async stream"
    non_stream_span, stream_span = finished_spans(memory)
    assert attrs(non_stream_span)["gen_ai.response.model"] == "gpt-4o-mini"
    assert json_attr(attrs(stream_span)["gen_ai.output.messages"]) == [
        {"content": "Async stream", "role": "assistant"}
    ]
    assert timestamps


async def test_async_positional_stream_argument_is_instrumented(memory: SimpleNamespace) -> None:
    instrument_litellm()
    stream = await llm.acompletion(
        "gpt-4o-mini",
        CHAT_MESSAGES,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
        mock_response="Async positional stream",
    )

    chunks = [chunk async for chunk in stream]

    assert (
        "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
        == "Async positional stream"
    )
    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"content": "Async positional stream", "role": "assistant"}
    ]
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)


async def test_embedding_and_aembedding_map_usage_without_output(memory: SimpleNamespace) -> None:
    instrument_litellm()
    embedding = llm.embedding(
        model="text-embedding-3-small",
        input="embed me",
        mock_response=[0.1, 0.2, 0.3, 0.4],
    )
    async_embedding = await llm.aembedding(
        model="text-embedding-3-small",
        input="embed async",
        mock_response=[0.5, 0.6, 0.7, 0.8],
    )

    assert embedding.data[0].embedding == [0.1, 0.2, 0.3, 0.4]
    assert async_embedding.data[0].embedding == [0.5, 0.6, 0.7, 0.8]
    spans = finished_spans(memory)
    assert len(spans) == 2
    for span in spans:
        a = attrs(span)
        assert span.name == "embeddings text-embedding-3-small"
        assert a["gen_ai.operation.name"] == "embeddings"
        assert a["gen_ai.request.model"] == "text-embedding-3-small"
        assert a["gen_ai.usage.input_tokens"] == 10
        assert "gen_ai.output.messages" not in a


async def test_rerank_and_arerank_capture_rankings_usage_and_provider(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = [
        {"index": 1, "relevance_score": 0.93, "document": {"text": "second"}},
        {"index": 0, "relevance_score": 0.14, "document": {"text": "first"}},
    ]

    def response(response_id: str, provider: str, search_units: int) -> SimpleNamespace:
        return SimpleNamespace(
            id=response_id,
            results=results,
            meta={
                "billed_units": {"search_units": search_units, "total_tokens": 17},
                "tokens": {"input_tokens": 15, "output_tokens": 2},
            },
            _hidden_params={"custom_llm_provider": provider, "response_cost": 0.004},
        )

    def fake_rerank(
        model: str,
        query: str,
        documents: list[str | dict[str, Any]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        return response("rerank-sync", "cohere", 1)

    async def fake_arerank(
        model: str,
        query: str,
        documents: list[str | dict[str, Any]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        return response("rerank-async", "voyage", 2)

    monkeypatch.setattr(litellm, "rerank", fake_rerank)
    monkeypatch.setattr(litellm, "arerank", fake_arerank)
    documents: list[str | dict[str, Any]] = ["first", {"text": "second", "source": "kb"}]

    sync_response = telemetry_dev_litellm.rerank(
        "cohere/rerank-v3.5",
        "best result",
        documents,
        top_n=2,
        rank_fields=["text"],
        return_documents=True,
        max_tokens_per_doc=256,
        metadata={"tenant": "acme"},
    )
    instrument_litellm()
    async_response = await llm.arerank(
        "voyage/rerank-2.5",
        "best async result",
        documents,
        top_n=1,
        max_chunks_per_doc=3,
    )

    assert sync_response.id == "rerank-sync"
    assert async_response.id == "rerank-async"
    sync_span, async_span = finished_spans(memory)

    for span, expected_model, expected_provider, expected_id, expected_units in (
        (sync_span, "rerank-v3.5", "cohere", "rerank-sync", 1),
        (async_span, "rerank-2.5", "voyage", "rerank-async", 2),
    ):
        a = attrs(span)
        assert span.name == f"rerank {expected_model}"
        assert a["gen_ai.operation.name"] == "rerank"
        assert a["gen_ai.request.model"] == expected_model
        assert a["gen_ai.provider.name"] == expected_provider
        assert a["gen_ai.response.id"] == expected_id
        assert a["gen_ai.usage.input_tokens"] == 15
        assert a["gen_ai.usage.output_tokens"] == 2
        assert a["gen_ai.usage.total_tokens"] == 17
        assert a["gen_ai.usage.cost"] == 0.004
        assert a["td.metadata.result_count"] == 2
        assert a["td.metadata.search_units"] == expected_units
        assert json_attr(a["gen_ai.output.messages"]) == results

    assert attrs(sync_span)["td.metadata.tenant"] == "acme"
    assert json_attr(attrs(sync_span)["gen_ai.input.messages"]) == {
        "query": "best result",
        "documents": documents,
        "top_n": 2,
        "rank_fields": ["text"],
        "return_documents": True,
        "max_tokens_per_doc": 256,
    }
    assert json_attr(attrs(async_span)["gen_ai.input.messages"]) == {
        "query": "best async result",
        "documents": documents,
        "top_n": 1,
        "max_chunks_per_doc": 3,
    }


def test_rerank_bounds_large_results_and_preserves_total_count(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2,000 results of 10,000 bytes pass the 16 MiB bound of a non-stream capture.
    document = {"text": "x" * 10_000}
    results = [
        {"index": index, "relevance_score": 0.5, "document": document} for index in range(2_000)
    ]

    def fake_rerank(**_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(id="rerank-large", results=results, meta={})

    monkeypatch.setattr(litellm, "rerank", fake_rerank)
    instrument_litellm()

    llm.rerank(model="cohere/rerank-v3.5", query="best", documents=["document"])

    a = attrs(only_span(memory))
    assert a["td.metadata.result_count"] == 2_000
    assert a["telemetry.dev.capture.truncated"] is True
    assert "gen_ai.output.messages" not in a


def test_rerank_bounds_large_inputs_without_changing_provider_documents(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2,000 documents of 10,000 bytes pass the 16 MiB bound of a non-stream capture.
    text = "x" * 10_000
    documents = [{"text": text, "index": index} for index in range(2_000)]
    received: list[Any] = []

    def fake_rerank(**kwargs: Any) -> SimpleNamespace:
        received.append(kwargs["documents"])
        return SimpleNamespace(id="rerank-large-input", results=[], meta={})

    monkeypatch.setattr(litellm, "rerank", fake_rerank)
    instrument_litellm()

    llm.rerank(model="cohere/rerank-v3.5", query="best", documents=documents)

    assert received == [documents]
    a = attrs(only_span(memory))
    assert a["telemetry.dev.capture.truncated"] is True
    assert "gen_ai.input.messages" not in a


def test_rerank_capture_disabled_counts_results_without_iterating(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CountOnlyResults(Sequence[Any]):
        def __len__(self) -> int:
            return 250

        def __getitem__(self, index: int | slice) -> Any:
            raise AssertionError(f"read result {index}")

    env = make(capture_output=False)

    def fake_rerank(**_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(id="rerank-count", results=CountOnlyResults(), meta={})

    monkeypatch.setattr(litellm, "rerank", fake_rerank)
    instrument_litellm()

    llm.rerank(model="cohere/rerank-v3.5", query="best", documents=["document"])

    a = attrs(only_span(env))
    assert a["td.metadata.result_count"] == 250
    assert "gen_ai.output.messages" not in a


def responses_result(status: str = "completed") -> SimpleNamespace:
    return SimpleNamespace(
        id="resp_123",
        model="gpt-4.1-mini",
        status=status,
        output=[
            {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello"}],
            }
        ],
        usage=SimpleNamespace(
            input_tokens=12,
            output_tokens=5,
            total_tokens=17,
            input_tokens_details=SimpleNamespace(
                cached_tokens=2, text_tokens=7, image_tokens=3, audio_tokens=2
            ),
            output_tokens_details=SimpleNamespace(
                reasoning_tokens=1, text_tokens=4, image_tokens=1, audio_tokens=0
            ),
        ),
        error={"message": "provider rejected response"} if status == "failed" else None,
        _hidden_params={"custom_llm_provider": "openai", "response_cost": 0.002},
    )


async def test_responses_and_aresponses_map_response_shape_and_modalities(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_responses(input: Any, model: str, **kwargs: Any) -> SimpleNamespace:
        return responses_result()

    async def fake_aresponses(input: Any, model: str, **kwargs: Any) -> SimpleNamespace:
        return responses_result()

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

    telemetry_dev_litellm.responses(
        "Describe this",
        "openai/gpt-4.1-mini",
        instructions="Be brief",
        temperature=0.2,
        top_p=0.8,
        max_output_tokens=64,
        text={"format": {"type": "json_schema", "name": "scene", "schema": {"type": "object"}}},
        metadata={"tenant": "acme"},
    )
    instrument_litellm()
    await llm.aresponses(input=[{"role": "user", "content": "Async"}], model="gpt-4.1-mini")

    sync_span, async_span = finished_spans(memory)
    sync_attrs = attrs(sync_span)
    assert sync_span.name == "chat gpt-4.1-mini"
    assert sync_attrs["gen_ai.operation.name"] == "chat"
    assert sync_attrs["gen_ai.system_instructions"] == "Be brief"
    assert sync_attrs["gen_ai.request.temperature"] == 0.2
    assert sync_attrs["gen_ai.request.top_p"] == 0.8
    assert sync_attrs["gen_ai.request.max_tokens"] == 64
    assert sync_attrs["gen_ai.output.type"] == "json"
    assert sync_attrs["td.metadata.tenant"] == "acme"
    assert sync_attrs["gen_ai.response.id"] == "resp_123"
    assert sync_attrs["gen_ai.response.status"] == "completed"
    assert json_attr(sync_attrs["gen_ai.output.messages"])[0]["type"] == "message"
    assert sync_attrs["gen_ai.usage.text.input_tokens"] == 7
    assert sync_attrs["gen_ai.usage.image.input_tokens"] == 3
    assert sync_attrs["gen_ai.usage.audio.input_tokens"] == 2
    assert sync_attrs["gen_ai.usage.text.output_tokens"] == 4
    assert sync_attrs["gen_ai.usage.image.output_tokens"] == 1
    assert sync_attrs["gen_ai.usage.audio.output_tokens"] == 0
    assert attrs(async_span)["gen_ai.response.id"] == "resp_123"


def test_dropins_pass_a_name_keyword_to_litellm(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: dict[str, Any] = {}

    def fake_responses(*_args: Any, **kwargs: Any) -> SimpleNamespace:
        received.update(kwargs)
        return responses_result()

    monkeypatch.setattr(litellm, "responses", fake_responses)

    telemetry_dev_litellm.responses("Hi", "openai/gpt-4.1-mini", name="greeting")

    assert received == {"name": "greeting"}
    assert only_span(memory).name == "chat gpt-4.1-mini"


class ResponsesStream:
    def __init__(self, events: Iterable[SimpleNamespace]) -> None:
        self._events = iter(events)
        self.closed = False

    def __iter__(self) -> ResponsesStream:
        return self

    def __next__(self) -> SimpleNamespace:
        return next(self._events)

    def close(self) -> None:
        self.closed = True


class AsyncResponsesStream:
    def __init__(self, events: list[SimpleNamespace]) -> None:
        self._events = iter(events)
        self.closed = False

    def __aiter__(self) -> AsyncResponsesStream:
        return self

    async def __anext__(self) -> SimpleNamespace:
        try:
            return next(self._events)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    async def aclose(self) -> None:
        self.closed = True


class ResponsesTransport:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class AsyncResponsesTransport:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class RealShapedResponsesStream:
    def __init__(self, events: list[SimpleNamespace], response: Any) -> None:
        self._events = iter(events)
        self.response = response

    def __iter__(self) -> RealShapedResponsesStream:
        return self

    def __next__(self) -> SimpleNamespace:
        return next(self._events)

    def __aiter__(self) -> RealShapedResponsesStream:
        return self

    async def __anext__(self) -> SimpleNamespace:
        try:
            return next(self._events)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class FailingResponsesStream:
    def __init__(self, failure: BaseException, response: Any) -> None:
        self.failure = failure
        self.response = response

    def __iter__(self) -> FailingResponsesStream:
        return self

    def __next__(self) -> SimpleNamespace:
        raise self.failure


class CancellingResponsesStream:
    def __init__(self, failure: asyncio.CancelledError, response: Any) -> None:
        self.failure = failure
        self.response = response

    def __aiter__(self) -> CancellingResponsesStream:
        return self

    async def __anext__(self) -> SimpleNamespace:
        raise self.failure


def completed_without_output() -> SimpleNamespace:
    """A terminal event that ends the stream without replacing the reconstructed output."""
    terminal = responses_result()
    terminal.output = None
    return SimpleNamespace(type="response.completed", response=terminal)


def fake_responses_stream(events: Iterable[SimpleNamespace]) -> Any:
    def fake_responses(*args: Any, **kwargs: Any) -> ResponsesStream:
        return ResponsesStream(events)

    return fake_responses


def test_responses_input_strips_binary_media_and_keeps_remote_references(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "responses", fake_responses_stream([]))
    instrument_litellm()

    list(
        llm.responses(
            input=[
                {
                    "type": "input_audio",
                    "input_audio": {"data": "SECRET_AUDIO", "format": "wav"},
                },
                {"type": "input_image", "image_url": "https://example.com/image.png"},
            ],
            model="gpt-4.1-mini",
            stream=True,
        )
    )

    captured = str(attrs(only_span(memory))["gen_ai.input.messages"])
    assert "SECRET_AUDIO" not in captured
    assert "https://example.com/image.png" in captured


@pytest.mark.parametrize("max_attribute_length", [0, 100])
def test_responses_input_capture_ignores_a_small_configured_cap(
    make: Any, monkeypatch: pytest.MonkeyPatch, max_attribute_length: int
) -> None:
    memory = make(max_attribute_length=max_attribute_length)
    monkeypatch.setattr(litellm, "responses", fake_responses_stream([completed_without_output()]))
    instrument_litellm()

    list(llm.responses(input="p" * 1_000, model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    exported = str(a.get("gen_ai.input.messages", ""))
    assert len(exported) <= max_attribute_length
    if max_attribute_length:
        assert exported.endswith("...[truncated]")


def test_responses_input_capture_disabled_does_not_traverse_input(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnreadableInput(Mapping[str, Any]):
        def __getitem__(self, key: str) -> Any:
            raise AssertionError(f"read input key {key}")

        def __iter__(self) -> Iterator[str]:
            raise AssertionError("iterated input")

        def __len__(self) -> int:
            raise AssertionError("measured input")

    env = make(capture_input=False)
    monkeypatch.setattr(litellm, "responses", fake_responses_stream([]))
    instrument_litellm()

    list(llm.responses(input=UnreadableInput(), model="gpt-4.1-mini", stream=True))

    assert only_span(env).name == "chat gpt-4.1-mini"
    assert "gen_ai.input.messages" not in attrs(only_span(env))


async def test_responses_streams_use_events_and_close_early(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = SimpleNamespace(type="response.completed", response=responses_result())
    sync_inner = ResponsesStream(
        [
            SimpleNamespace(type="response.created", response=responses_result()),
            SimpleNamespace(type="response.output_text.delta", delta="Hel"),
            SimpleNamespace(type="response.output_text.delta", delta="lo"),
            completed,
        ]
    )
    async_inner = AsyncResponsesStream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="partial"),
            completed,
        ]
    )

    def fake_responses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return sync_inner

    async def fake_aresponses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return async_inner

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    instrument_litellm()

    stream = llm.responses(input="hi", model="gpt-4.1-mini", stream=True)
    events = list(stream)
    assert [event.type for event in events][-1] == "response.completed"
    assert sync_inner.closed

    async_stream = await llm.aresponses(input="hi", model="gpt-4.1-mini", stream=True)
    event = await async_stream.__anext__()
    assert event.delta == "partial"
    await async_stream.aclose()
    await async_stream.aclose()
    assert async_inner.closed

    completed_span, partial_span = finished_spans(memory)
    assert json_attr(attrs(completed_span)["gen_ai.output.messages"])[0]["type"] == "message"
    assert isinstance(attrs(completed_span)["gen_ai.response.time_to_first_chunk"], float)
    assert json_attr(attrs(partial_span)["gen_ai.output.messages"]) == [
        {"type": "output_text", "text": "partial"}
    ]


def test_responses_stream_capture_disabled_keeps_terminal_output_and_records_its_container(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal = SimpleNamespace(
        id="resp_disabled",
        model="gpt-4.1-mini",
        status="completed",
        usage=None,
        error=None,
        _hidden_params=None,
        # The container call is not the first output item, so a reader of only the first misses it.
        output=[
            {"type": "message", "content": [{"type": "output_text", "text": "secret"}]},
            {"type": "code_interpreter_call", "container_id": "cntr_1", "code": "secret()"},
        ],
    )
    env = make(capture_output=False)
    events = [SimpleNamespace(type="response.completed", response=terminal)]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    span = attrs(only_span(env))
    assert "gen_ai.output.messages" not in span
    assert "secret" not in json.dumps(span)
    # The OpenAI-hosted container id is not content, so it is recorded with capture off too.
    assert (span["sandbox.provider"], span["sandbox.id"]) == ("openai", "cntr_1")


def test_responses_stream_retains_added_items_and_sanitized_distinct_partial_shapes(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item={"id": "reason_1", "type": "reasoning", "summary": [{"text": "why"}]},
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=1,
            item={
                "id": "mcp_1",
                "type": "mcp_call",
                "name": "lookup",
                "server_label": "docs",
            },
        ),
        SimpleNamespace(
            type="response.mcp_call_arguments.delta",
            output_index=1,
            item_id="mcp_1",
            delta='{"query":"telemetry"}',
        ),
        SimpleNamespace(
            type="response.content_part.added",
            output_index=2,
            content_index=0,
            part={"type": "output_audio", "data": "SECRET_AUDIO", "transcript": "hello"},
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=3,
            item={"id": "shell_1", "type": "shell_call", "command": "pwd"},
        ),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="hi", model="gpt-4.1-mini", stream=True)
    next(stream)
    next(stream)
    next(stream)
    next(stream)
    next(stream)
    stream.close()

    output = json_attr(attrs(only_span(memory))["gen_ai.output.messages"])
    captured = json.dumps(output)
    assert "why" in captured
    assert '"arguments": "{\\"query\\":\\"telemetry\\"}"' in captured
    assert "lookup" in captured and "docs" in captured
    assert "hello" in captured and "SECRET_AUDIO" not in captured
    assert "shell_call" in captured and "pwd" in captured


async def test_responses_streams_close_inner_http_response(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class AsyncClosingStream(RealShapedResponsesStream):
        def __init__(self, events: list[SimpleNamespace], response: Any) -> None:
            super().__init__(events, response)
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    sync_transport = ResponsesTransport()
    async_transport = AsyncResponsesTransport()
    async_inner = AsyncClosingStream([], async_transport)
    streams = iter(
        [
            RealShapedResponsesStream([], sync_transport),
            async_inner,
        ]
    )

    def fake_responses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return next(streams)

    async def fake_aresponses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return next(streams)

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    instrument_litellm()

    llm.responses(input="sync", model="gpt-4.1-mini", stream=True).close()
    async_stream = await llm.aresponses(input="async", model="gpt-4.1-mini", stream=True)
    await async_stream.aclose()

    assert sync_transport.closed
    assert async_inner.closed
    assert async_transport.closed
    assert len(finished_spans(memory)) == 2


async def test_responses_stream_cleanup_always_closes_nested_transport(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_transport = ResponsesTransport()
    async_transport = AsyncResponsesTransport()
    sync_cleanup_error = RuntimeError("sync iterator cleanup failed")
    async_cleanup_error = RuntimeError("async iterator cleanup failed")

    class SyncStream(RealShapedResponsesStream):
        def close(self) -> None:
            raise sync_cleanup_error

    class AsyncStream(RealShapedResponsesStream):
        async def aclose(self) -> None:
            raise async_cleanup_error

    def fake_responses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return SyncStream([], sync_transport)

    async def fake_aresponses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return AsyncStream([], async_transport)

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    instrument_litellm()

    sync_stream = llm.responses(input="sync", model="gpt-4.1-mini", stream=True)
    with pytest.raises(RuntimeError) as sync_error:
        sync_stream.close()
    assert sync_error.value is sync_cleanup_error
    assert sync_transport.closed

    async_stream = await llm.aresponses(input="async", model="gpt-4.1-mini", stream=True)
    with pytest.raises(RuntimeError) as async_error:
        await async_stream.aclose()
    assert async_error.value is async_cleanup_error
    assert async_transport.closed
    assert len(finished_spans(memory)) == 2


async def test_responses_stream_failures_close_inner_http_response(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingCloseTransport(ResponsesTransport):
        def close(self) -> None:
            super().close()
            raise RuntimeError("sync cleanup failed")

    class FailingAsyncCloseTransport(AsyncResponsesTransport):
        async def aclose(self) -> None:
            await super().aclose()
            raise RuntimeError("async cleanup failed")

    read_failure = RuntimeError("response read failed")
    cancellation = asyncio.CancelledError()
    sync_transport = FailingCloseTransport()
    async_transport = FailingAsyncCloseTransport()

    def fake_responses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return FailingResponsesStream(read_failure, sync_transport)

    async def fake_aresponses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return CancellingResponsesStream(cancellation, async_transport)

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    instrument_litellm()

    sync_stream = llm.responses(input="sync", model="gpt-4.1-mini", stream=True)
    with pytest.raises(RuntimeError) as sync_error:
        next(sync_stream)
    assert sync_error.value is read_failure
    assert sync_transport.closed

    async_stream = await llm.aresponses(input="async", model="gpt-4.1-mini", stream=True)
    with pytest.raises(asyncio.CancelledError) as async_error:
        await async_stream.__anext__()
    assert async_error.value is cancellation
    assert async_transport.closed

    sync_span, async_span = finished_spans(memory)
    assert sync_span.status.status_code is StatusCode.ERROR
    assert async_span.status.status_code is StatusCode.ERROR


def test_responses_stream_only_buffers_bounded_output_text(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunk_times: list[float | None] = []
    original = telemetry_dev.SpanHandle.record_output_chunk

    def record_output_chunk(
        handle: telemetry_dev.SpanHandle, timestamp_ms: float | None = None
    ) -> telemetry_dev.SpanHandle:
        chunk_times.append(timestamp_ms)
        return original(handle, timestamp_ms)

    events = [
        SimpleNamespace(type="response.function_call_arguments.delta", delta='{"city":"SF"}'),
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="private reasoning"),
        SimpleNamespace(type="response.output_text.delta", delta="x" * 100_000),
    ]

    def fake_responses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return ResponsesStream(events)

    monkeypatch.setattr(telemetry_dev.SpanHandle, "record_output_chunk", record_output_chunk)
    monkeypatch.setattr(litellm, "responses", fake_responses)
    instrument_litellm()

    list(llm.responses(input="bounded", model="gpt-4.1-mini", stream=True))

    assert len(chunk_times) == 3
    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"type": "function_call", "arguments": '{"city":"SF"}'},
        {"type": "summary_text", "text": "private reasoning"},
    ]
    assert a["telemetry.dev.capture.truncated"] is True


@pytest.mark.parametrize("max_attribute_length", [0, 100, 1024 * 1024])
def test_masked_responses_stream_beyond_the_stream_bound_is_withheld(
    make: Any, monkeypatch: pytest.MonkeyPatch, max_attribute_length: int
) -> None:
    seen: list[str] = []

    def mask(value: Any, _context: Any) -> Any:
        seen.append(json.dumps(value, default=str))
        return value

    memory = make(mask=mask, max_attribute_length=max_attribute_length)
    terminal = responses_result()
    terminal.output = [{"type": "output_text", "text": "y" * 100_000}]
    events = [
        SimpleNamespace(type="response.output_text.delta", delta="retained"),
        SimpleNamespace(type="response.output_text.delta", delta="x" * 100_000),
        SimpleNamespace(type="response.completed", response=terminal),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="bounded", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert a["telemetry.dev.capture.truncated"] is True
    assert "gen_ai.output.messages" not in a
    assert not any("retained" in value for value in seen)


def test_responses_stream_small_cap_keeps_retention_and_cuts_after_the_mask(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = make(max_attribute_length=100, mask=identity_mask)
    text = "x" * 5_000
    events = [
        SimpleNamespace(type="response.output_text.delta", delta=text),
        completed_without_output(),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="bounded", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert "telemetry.dev.capture.truncated" not in a
    exported = str(a["gen_ai.output.messages"])
    assert len(exported) <= 100
    assert exported.endswith("...[truncated]")


def test_responses_stream_accounts_for_small_deltas_incrementally(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted_text_lengths: list[int] = []
    original_accept = telemetry_dev.CaptureBudget.accept

    def accept(budget: telemetry_dev.CaptureBudget, value: object) -> bool:
        if isinstance(value, str):
            accepted_text_lengths.append(len(value))
        elif isinstance(value, Mapping):
            accepted_text_lengths.extend(
                len(item)
                for item in cast(Mapping[object, object], value).values()
                if isinstance(item, str)
            )
        return original_accept(budget, cast(object, value))

    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta="x",
        )
        for _ in range(900)
    ]
    monkeypatch.setattr(telemetry_dev.CaptureBudget, "accept", accept)
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="incremental", model="gpt-4.1-mini", stream=True))

    assert sum(accepted_text_lengths) <= 2_000
    assert max(accepted_text_lengths) < 100
    assert json_attr(attrs(only_span(memory))["gen_ai.output.messages"]) == [
        {"type": "output_text", "text": "x" * 900}
    ]


def test_responses_stream_accounts_for_annotations_without_remeasuring_text(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted_text_lengths: list[int] = []
    original_accept = telemetry_dev.CaptureBudget.accept

    def accept(budget: telemetry_dev.CaptureBudget, value: object) -> bool:
        if isinstance(value, Mapping):
            accepted_text_lengths.extend(
                len(item)
                for item in cast(Mapping[object, object], value).values()
                if isinstance(item, str)
            )
        return original_accept(budget, cast(object, value))

    text = "x" * (STREAM_LIMIT - 5_000)
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta=text,
        ),
        *[
            SimpleNamespace(
                type="response.output_text.annotation.added",
                output_index=0,
                content_index=0,
                annotation_index=index,
                annotation={"type": "url_citation", "url": f"https://example.com/{index}"},
            )
            for index in range(20)
        ],
    ]
    monkeypatch.setattr(telemetry_dev.CaptureBudget, "accept", accept)
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="citation", model="gpt-4.1-mini", stream=True)
    next(stream)
    accepted_text_lengths.clear()
    list(stream)

    assert max(accepted_text_lengths) < 100
    output = json_attr(attrs(only_span(memory))["gen_ai.output.messages"])
    assert output[0]["text"] == text
    assert len(output[0]["annotations"]) == 20


def test_responses_stream_rejected_annotation_preserves_text_and_marks_truncated(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "x" * (STREAM_LIMIT - 5_000)
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta=text,
        ),
        SimpleNamespace(
            type="response.output_text.annotation.added",
            output_index=0,
            content_index=0,
            annotation_index=0,
            annotation={"type": "url_citation", "url": "https://example.com/" + "c" * 7_000},
        ),
        completed_without_output(),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="citation", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": text}]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_rejects_sparse_annotation_indexes(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta="answer",
        ),
        SimpleNamespace(
            type="response.output_text.annotation.added",
            output_index=0,
            content_index=0,
            annotation_index=1_000_000_000,
            annotation={"type": "url_citation", "url": "https://example.com"},
        ),
        completed_without_output(),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="citation", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": "answer"}]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_merges_seeded_textual_event_families(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item={"id": "reason", "type": "reasoning", "summary": []},
        ),
        SimpleNamespace(
            type="response.reasoning_summary_part.added",
            output_index=0,
            summary_index=0,
            part={"type": "summary_text", "text": ""},
        ),
        SimpleNamespace(
            type="response.reasoning_summary_text.delta",
            output_index=0,
            summary_index=0,
            delta="summary",
        ),
        SimpleNamespace(
            type="response.reasoning_text.delta",
            output_index=0,
            content_index=0,
            delta="reasoning",
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=1,
            item={"id": "message", "type": "message", "content": []},
        ),
        SimpleNamespace(
            type="response.content_part.added",
            output_index=1,
            content_index=0,
            part={"type": "output_text", "text": "", "annotations": []},
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=1,
            content_index=0,
            delta="answer",
        ),
        SimpleNamespace(
            type="response.output_text.annotation.added",
            output_index=1,
            content_index=0,
            annotation_index=0,
            annotation={"type": "url_citation", "url": "https://example.com"},
        ),
        SimpleNamespace(
            type="response.audio.transcript.delta",
            output_index=1,
            content_index=1,
            delta="spoken",
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=2,
            item={"id": "code", "type": "code_interpreter_call"},
        ),
        SimpleNamespace(
            type="response.code_interpreter_call_code.delta",
            output_index=2,
            delta="print(1)",
        ),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="hi", model="gpt-4.1-mini", stream=True)
    for _ in events:
        next(stream)
    stream.close()

    output = json_attr(attrs(only_span(memory))["gen_ai.output.messages"])
    assert output[0]["summary"] == [{"type": "summary_text", "text": "summary"}]
    assert output[0]["content"] == [{"type": "reasoning_text", "text": "reasoning"}]
    assert output[1]["content"][0]["text"] == "answer"
    assert output[1]["content"][0]["annotations"][0]["url"] == "https://example.com"
    assert output[1]["content"][1]["transcript"] == "spoken"
    assert output[2]["code"] == "print(1)"


@pytest.mark.parametrize("seeded", [True, False])
def test_responses_stream_closed_early_keeps_more_than_ten_parts_in_order(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, seeded: bool
) -> None:
    texts = [f"part {index}" for index in range(12)]
    events = [
        SimpleNamespace(
            type="response.reasoning_summary_text.delta",
            output_index=0,
            summary_index=index,
            delta=text,
        )
        for index, text in enumerate(texts)
    ]
    if seeded:
        item: dict[str, Any] = {"id": "reason", "type": "reasoning", "summary": []}
        events.insert(
            0, SimpleNamespace(type="response.output_item.added", output_index=0, item=item)
        )
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="hi", model="gpt-4.1-mini", stream=True)
    for _ in events:
        next(stream)
    stream.close()

    output = json_attr(attrs(only_span(memory))["gen_ai.output.messages"])
    parts = output[0]["summary"] if seeded else output
    assert [part["text"] for part in parts] == texts


class _Opaque:
    __slots__ = ()


class _ModelDumpBomb:
    """A response whose model_dump must not run; its output exceeds the 16 MiB non-stream bound."""

    def __init__(self) -> None:
        self.output = [{"type": "output_text", "text": OVER_RECORD}]
        self.status = "completed"

    def model_dump(self, **kwargs: Any) -> Any:
        raise AssertionError("model_dump must not run")


_SHARED_ITEM = {"text": "same"}
ESCAPED_WITHIN_RECORD = "\x01" * 2_700_000
ESCAPED_OVER_RECORD = "\x01" * 2_800_000


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param(
            SimpleNamespace(status="completed", output=[_SHARED_ITEM, _SHARED_ITEM]),
            [{"text": "same"}, {"text": "same"}],
            id="shared-acyclic-values-repeat",
        ),
        pytest.param(
            SimpleNamespace(status="completed", output=[{"opaque": _Opaque()}]),
            [{"opaque": None}],
            id="opaque-value-is-null",
        ),
        # Control characters cost six bytes each once escaped, one as raw UTF-8, so 2,700,000
        # of them fit the 16 MiB bound and 2,800,000 do not.
        pytest.param(
            SimpleNamespace(status="completed", output=[{"payload": ESCAPED_WITHIN_RECORD}]),
            [{"payload": ESCAPED_WITHIN_RECORD}],
            id="escaped-string-within-bound",
        ),
        pytest.param(
            SimpleNamespace(status="completed", output=[{"payload": ESCAPED_OVER_RECORD}]),
            None,
            id="escaped-string-over-bound",
        ),
        pytest.param(
            SimpleNamespace(status="completed", output=[{ESCAPED_OVER_RECORD: 1}]),
            None,
            id="escaped-key-over-bound",
        ),
        pytest.param(_ModelDumpBomb(), None, id="oversized-without-model-dump"),
    ],
)
def test_responses_output_conversion_is_bounded_and_json_shaped(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, response: Any, expected: Any
) -> None:
    def fake_responses(*args: Any, **kwargs: Any) -> Any:
        return response

    monkeypatch.setattr(litellm, "responses", fake_responses)
    instrument_litellm()

    llm.responses(input="hi", model="gpt-4.1-mini")

    a = attrs(only_span(memory))
    if expected is None:
        assert a["telemetry.dev.capture.truncated"] is True
        assert "gen_ai.output.messages" not in a
    else:
        assert json_attr(a["gen_ai.output.messages"]) == expected
        assert "telemetry.dev.capture.truncated" not in a


def test_responses_stream_charges_appended_deltas_at_their_escaped_size(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The second delta is 11,000 bytes as raw UTF-8, which fits the stream bound, and 66,000
    # once escaped, which does not.
    events = [
        SimpleNamespace(
            type="response.output_text.delta", output_index=0, content_index=0, delta=delta
        )
        for delta in ("kept", "\x01" * 11_000)
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert a["telemetry.dev.capture.truncated"] is True
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": "kept"}]


def test_responses_stream_terminal_item_preserves_truncation_overflow(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    oversized = "x" * 70_000
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=index,
            delta=oversized,
        )
        for index in range(1_025)
    ]
    events.extend(
        [
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item={"id": "msg_done", "type": "message", "content": []},
            ),
            SimpleNamespace(
                type="response.output_text.delta",
                output_index=1,
                content_index=0,
                delta="fits",
            ),
            completed_without_output(),
        ]
    )
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"id": "msg_done", "type": "message", "content": []},
        {"type": "output_text", "text": "fits"},
    ]
    assert a["telemetry.dev.capture.truncated"] is True


async def test_responses_stream_terminal_items_do_not_erase_untracked_overflow(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def events() -> list[SimpleNamespace]:
        return [
            *[
                SimpleNamespace(
                    type="response.output_text.delta",
                    output_index=index,
                    content_index=0,
                    delta="x" * 70_000,
                )
                for index in range(9)
            ],
            *[
                SimpleNamespace(
                    type="response.output_item.done",
                    output_index=index,
                    item=True,
                )
                for index in range(8)
            ],
            completed_without_output(),
        ]

    sync_inner = ResponsesStream(events())
    async_inner = AsyncResponsesStream(events())

    def fake_responses(*args: Any, **kwargs: Any) -> ResponsesStream:
        return sync_inner

    async def fake_aresponses(*args: Any, **kwargs: Any) -> AsyncResponsesStream:
        return async_inner

    monkeypatch.setattr(telemetry_dev_litellm, "_STREAM_CAPTURE_MAX_ITEMS", 8)
    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    instrument_litellm()

    list(llm.responses(input="sync", model="gpt-4.1-mini", stream=True))
    async_stream = await llm.aresponses(input="async", model="gpt-4.1-mini", stream=True)
    _ = [event async for event in async_stream]

    sync_span, async_span = finished_spans(memory)
    for span in (sync_span, async_span):
        a = attrs(span)
        assert json_attr(a["gen_ai.output.messages"]) == [True] * 8
        assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_terminal_items_clear_multi_owner_truncation(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    oversized = "x" * 70_000
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=output_index,
            content_index=0,
            delta=oversized,
        )
        for output_index in (0, 1)
    ]
    events.extend(
        [
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item={"id": "msg_0", "type": "message", "content": []},
            ),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=1,
                item={"id": "msg_1", "type": "message", "content": []},
            ),
            SimpleNamespace(
                type="response.output_text.delta",
                output_index=2,
                content_index=0,
                delta="fits",
            ),
            completed_without_output(),
        ]
    )
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"id": "msg_0", "type": "message", "content": []},
        {"id": "msg_1", "type": "message", "content": []},
        {"type": "output_text", "text": "fits"},
    ]
    assert "telemetry.dev.capture.truncated" not in a


def test_responses_stream_evaluates_later_items_after_rejected_delta(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta="x" * 70_000,
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=1,
            content_index=0,
            delta="fits",
        ),
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": "fits"}]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_bounds_auxiliary_index_state(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=index,
            content_index=0,
            delta="x",
        )
        for index in range(2_000)
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="bounded indexes", model="gpt-4.1-mini", stream=True)
    list(stream)

    retained = (
        len(stream._partial_content)
        + len(stream._partial_calls)
        + len(stream._completed_items)
        + len(stream._truncated_items)
    )
    # The budget has no item limit, so the structural cap bounds the index state.
    max_items = telemetry_dev_litellm._STREAM_CAPTURE_MAX_ITEMS  # pyright: ignore[reportPrivateUsage]
    assert retained <= max_items
    assert stream._retained_item_count == retained
    assert stream._truncated_key_count == sum(
        len(values) for values in stream._truncated_item_keys.values()
    )
    assert len(stream._item_indexes) <= max_items
    assert stream._truncation_overflow is True
    assert attrs(only_span(memory))["telemetry.dev.capture.truncated"] is True


def test_responses_stream_bounds_rejected_content_keys_for_one_owner(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=index,
            delta="x" * 70_000,
        )
        for index in range(2_000)
    ]
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="bounded keys", model="gpt-4.1-mini", stream=True)
    list(stream)

    owner = ("index", 0)
    assert owner in stream._truncated_items
    # The budget has no item limit, so the structural cap bounds the rejected keys.
    max_items = telemetry_dev_litellm._STREAM_CAPTURE_MAX_ITEMS  # pyright: ignore[reportPrivateUsage]
    assert len(stream._truncated_item_keys[owner]) <= max_items
    assert stream._truncated_key_count == len(stream._truncated_item_keys[owner])
    assert stream._truncation_overflow is True
    assert attrs(only_span(memory))["telemetry.dev.capture.truncated"] is True


def test_responses_stream_keeps_one_character_fragments_whole(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta="x",
        )
        for _ in range(2_000)
    ]
    events.append(completed_without_output())
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    stream = llm.responses(input="bounded fragments", model="gpt-4.1-mini", stream=True)
    assert list(stream) == events

    a = attrs(only_span(memory))
    # 2,000 one-character deltas fit the byte bound, and the budget has no item limit.
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": "x" * 2_000}]
    assert "telemetry.dev.capture.truncated" not in a


def _shared_delta(index: int) -> str:
    # CPython shares one string for each one-character Latin-1 text, so a buffer that keeps
    # these deltas apart holds a pointer per character, eight times the charge.
    return "x"


def _new_delta(index: int) -> str:
    # A new string for each delta, as decoding a streamed event gives: kept apart, each holds
    # a string header of about 50 bytes, fifteen times the charge.
    return f"{index % 10_000:04d}"


@pytest.mark.parametrize(
    ("delta", "checkpoints"),
    [
        # Reads at which memory is measured, after the memory a stream takes once. They are
        # 8 x 4,096 one-character deltas apart, so as many deltas wait for a join, and as much
        # joined text waits to be written, at both.
        pytest.param(_shared_delta, (6_150, 6_150 + 8 * 4_096), id="shared"),
        # No multiple of 1,000, 1,024, 2,000, 2,048, 4,096, 5,000, 8,192 or 10,000 lies between
        # these, so with batches of any of these sizes, or none, the 650 deltas read between
        # them stay separate strings; with batches of 256 they are joined.
        pytest.param(_new_delta, (7_325, 7_975), id="new"),
    ],
)
def test_responses_stream_holds_deltas_in_about_their_charged_bytes(
    make: Any,
    monkeypatch: pytest.MonkeyPatch,
    delta: Callable[[int], str],
    checkpoints: tuple[int, int],
) -> None:
    conftest.other_stream.release()
    memory = make(max_stream_bytes=64 * 1024 * 1024)
    count = checkpoints[-1]
    # Built while the stream is read, so that tracemalloc sees each new delta.
    events = (
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            delta=delta(index),
        )
        for index in range(count)
    )
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()
    stream = llm.responses(input="small deltas", model="gpt-4.1-mini", stream=True)

    held: list[int] = []
    buffer_held: list[int] = []
    charged: list[int] = []
    module = telemetry_dev_litellm.__file__
    tracemalloc.start()
    try:
        for read in range(1, count + 1):
            next(stream)
            if read in checkpoints:
                # What the stream does not hold, such as garbage in reference cycles, is freed
                # first.
                gc.collect()
                held.append(tracemalloc.get_traced_memory()[0])
                # Not kept, so that the next reading of all memory does not count it.
                by_file = tracemalloc.take_snapshot().statistics("filename")
                buffer_held.append(
                    sum(stat.size for stat in by_file if stat.traceback[0].filename == module)
                )
                del by_file
                charged.append(stream._budget.bytes_used)
    finally:
        tracemalloc.stop()
    stream.close()

    text = "".join(delta(index) for index in range(count))
    assert charged[-1] < len(text) + 1_024
    # Measured between two reads, so that what the stream and the test hold whatever their
    # length does not count. Before Python 3.12, StringIO keeps each written string apart
    # unless the deltas are joined first. The allowance covers the spare room of a StringIO
    # from Python 3.12 and the memory the core's accounting keeps, and what 256 waiting deltas
    # hold, about 16 KB, but not 650 more.
    assert held[1] - held[0] < 1.3 * (charged[1] - charged[0]) + 16 * 1024
    if delta is _shared_delta and sys.version_info < (3, 12):
        # Each string StringIO keeps apart before Python 3.12 costs about 57 bytes more than
        # its text: about 1.23 times the charge for one-character deltas written 256 at a time,
        # about 1.015 for 4,096 characters at a time. Measured on what this module allocates,
        # which holds the buffer, because what the process allocates once, several KB in its
        # first stream, would hide the difference.
        assert buffer_held[1] - buffer_held[0] < 1.1 * (charged[1] - charged[0])
    assert json_attr(attrs(only_span(memory))["gen_ai.output.messages"]) == [
        {"type": "output_text", "text": text}
    ]


@pytest.mark.parametrize("handler", ["read", "interrupt"])
@pytest.mark.parametrize("step", ["append", "join", "write"])
def test_a_signal_handler_inside_a_delta_buffer_write_keeps_each_delta_once(
    step: str, handler: str
) -> None:
    # A signal handler runs on the thread it interrupts, so one that closes the stream reads
    # the buffer inside a write, and SIGINT raises KeyboardInterrupt there: here right after a
    # delta is appended, right after the waiting deltas are read to be joined onto the tail,
    # and right after text is written to the StringIO.
    buffer = telemetry_dev_litellm._DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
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
    buffer = telemetry_dev_litellm._DeltaBuffer()  # pyright: ignore[reportPrivateUsage]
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


async def test_responses_stream_surrogate_deltas_fail_closed_and_finish(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_event = SimpleNamespace(type="response.output_text.delta", delta="\ud800")
    async_event = SimpleNamespace(type="response.output_text.delta", delta="\udfff")
    sync_inner = ResponsesStream([sync_event])
    async_inner = AsyncResponsesStream([async_event])

    def fake_responses(*args: Any, **kwargs: Any) -> ResponsesStream:
        return sync_inner

    async def fake_aresponses(*args: Any, **kwargs: Any) -> AsyncResponsesStream:
        return async_inner

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    instrument_litellm()

    assert list(llm.responses(input="sync", model="gpt-4.1-mini", stream=True)) == [sync_event]
    async_stream = await llm.aresponses(input="async", model="gpt-4.1-mini", stream=True)
    assert [event async for event in async_stream] == [async_event]

    assert sync_inner.closed
    assert async_inner.closed
    sync_span, async_span = finished_spans(memory)
    for span in (sync_span, async_span):
        assert span.status.status_code is not StatusCode.ERROR
        assert attrs(span)["telemetry.dev.capture.truncated"] is True
        assert "gen_ai.output.messages" not in attrs(span)


def test_responses_stream_content_done_replaces_matching_text_deltas(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=4,
            content_index=7,
            delta="Hel",
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=4,
            content_index=7,
            delta="lo",
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=4,
            content_index=7,
            delta="x" * 100_000,
        ),
        SimpleNamespace(
            type="response.content_part.done",
            output_index=4,
            content_index=7,
            part={"type": "output_text", "text": "Hello"},
        ),
        completed_without_output(),
    ]

    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": "Hello"}]
    assert "telemetry.dev.capture.truncated" not in a


def test_responses_stream_content_done_resolves_each_rejected_part(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another stream holds a byte, so this stream keeps at most 500.
    memory = make(max_stream_bytes=501)
    events = (
        [
            SimpleNamespace(
                type="response.output_text.delta",
                output_index=4,
                content_index=index,
                delta="x" * 1_000,
            )
            for index in range(2)
        ]
        + [
            SimpleNamespace(
                type="response.content_part.done",
                output_index=4,
                content_index=index,
                part={"type": "output_text", "text": text},
            )
            for index, text in enumerate(("A", "B"))
        ]
        + [completed_without_output()]
    )
    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"type": "output_text", "text": "A"},
        {"type": "output_text", "text": "B"},
    ]
    assert "telemetry.dev.capture.truncated" not in a


def test_responses_stream_many_completed_items_materialize_output_once(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.output_item.done",
            output_index=index,
            item={"id": f"msg_{index}", "type": "message", "content": []},
        )
        for index in range(100)
    ]
    materializations = 0

    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()
    stream = llm.responses(input="many", model="gpt-4.1-mini", stream=True)
    stream_type = cast(type[Any], type(stream))
    original = stream_type._partial_output

    def counted(stream: Any) -> list[Any]:
        nonlocal materializations
        materializations += 1
        return original(stream)

    monkeypatch.setattr(stream_type, "_partial_output", counted)

    list(stream)

    assert materializations == 1
    assert len(json_attr(attrs(only_span(memory))["gen_ai.output.messages"])) == 100


def test_responses_stream_reconstructs_refusal_and_function_arguments(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=8,
            item_id="call_asymmetric",
            delta='{"city":',
        ),
        SimpleNamespace(
            type="response.refusal.delta",
            output_index=3,
            content_index=9,
            delta="I cannot",
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=8,
            item_id="call_asymmetric",
            delta='"SF"}',
        ),
    ]

    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    assert json_attr(attrs(only_span(memory))["gen_ai.output.messages"]) == [
        {"type": "refusal", "refusal": "I cannot"},
        {
            "type": "function_call",
            "id": "call_asymmetric",
            "arguments": '{"city":"SF"}',
        },
    ]


@pytest.mark.parametrize("replacement", ["item", "terminal"])
def test_responses_stream_replacement_resets_exhausted_partial_budget(
    make: Any, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    # Another stream holds a byte, so this stream keeps at most 500.
    memory = make(max_stream_bytes=501)
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=6,
            content_index=2,
            delta="partial",
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=6,
            content_index=2,
            delta="x" * 1_000,
        ),
    ]
    expected: list[dict[str, Any]]
    if replacement == "item":
        expected = [{"id": "msg_done", "type": "message", "content": []}]
        events.append(
            SimpleNamespace(
                type="response.output_item.done",
                output_index=6,
                item={"id": "msg_done", "type": "message", "content": []},
            )
        )
        events.append(completed_without_output())
    else:
        expected = [{"type": "output_text", "text": "terminal"}]
        terminal = responses_result()
        terminal.output = expected
        events.append(SimpleNamespace(type="response.completed", response=terminal))

    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == expected
    assert "telemetry.dev.capture.truncated" not in a


def test_responses_stream_oversized_terminal_retains_bounded_partial(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another stream holds a byte, so this stream keeps at most 500.
    memory = make(max_stream_bytes=501)
    terminal = responses_result()
    terminal.output = [{"type": "output_text", "text": "x" * 1_000}]
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=5,
            content_index=1,
            delta="bounded partial",
        ),
        SimpleNamespace(type="response.completed", response=terminal),
    ]

    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"type": "output_text", "text": "bounded partial"}
    ]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_stream_keeps_a_prefix_after_a_rejected_delta(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another stream holds a byte, so this stream keeps at most 500.
    memory = make(max_stream_bytes=501)
    terminal = responses_result()
    terminal.output = [{"type": "output_text", "text": "x" * 1_000}]
    events = [
        SimpleNamespace(
            type="response.output_text.delta", output_index=0, content_index=0, delta=delta
        )
        for delta in ("Hello ", "x" * 1_000, " end.")
    ]
    events.append(SimpleNamespace(type="response.completed", response=terminal))

    monkeypatch.setattr(litellm, "responses", fake_responses_stream(events))
    instrument_litellm()

    list(llm.responses(input="hi", model="gpt-4.1-mini", stream=True))

    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [{"type": "output_text", "text": "Hello "}]
    assert a["telemetry.dev.capture.truncated"] is True


def test_responses_failed_event_marks_span_error(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = responses_result("failed")
    streams = iter(
        [
            ResponsesStream([SimpleNamespace(type="response.failed", response=failed)]),
            ResponsesStream(
                [
                    SimpleNamespace(
                        type="error",
                        error=SimpleNamespace(
                            message="stream disconnected", code="transport_error"
                        ),
                    )
                ]
            ),
        ]
    )

    def fake_responses(input: Any, model: str, stream: bool = False, **kwargs: Any) -> Any:
        return next(streams)

    monkeypatch.setattr(litellm, "responses", fake_responses)
    instrument_litellm()
    list(llm.responses(input="fail", model="gpt-4.1-mini", stream=True))
    list(llm.responses(input="error", model="gpt-4.1-mini", stream=True))

    failed_span, error_span = finished_spans(memory)
    assert failed_span.status.status_code is StatusCode.ERROR
    assert attrs(failed_span)["error.type"] == "response.failed"
    assert attrs(failed_span)["gen_ai.response.status"] == "failed"
    assert error_span.status.status_code is StatusCode.ERROR
    assert attrs(error_span)["error.type"] == "transport_error"
    exception = next(event for event in error_span.events if event.name == "exception")
    assert exception.attributes is not None
    assert exception.attributes["exception.message"] == "stream disconnected (transport_error)"


@pytest.mark.parametrize("method", ["arerank", "responses", "aresponses"])
async def test_router_rerank_and_responses_traced(
    memory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    rerank = method in ("rerank", "arerank")
    response = (
        SimpleNamespace(
            id="rerank-router",
            results=[{"index": 0, "relevance_score": 0.9}],
            meta={"tokens": {"input_tokens": 15, "output_tokens": 2}},
            _hidden_params={"custom_llm_provider": "cohere"},
        )
        if rerank
        else responses_result()
    )

    def sync_call(**kwargs: Any) -> Any:
        return response

    async def async_call(**kwargs: Any) -> Any:
        return response

    router = llm.Router(model_list=[])
    monkeypatch.setattr(router, method, async_call if method.startswith("a") else sync_call)
    wrap_router(router)
    params = (
        {"model": "cohere/rerank-v3.5", "query": "best", "documents": ["first"]}
        if rerank
        else {"model": "openai/gpt-4.1-mini", "input": "hello"}
    )
    result = getattr(router, method)(**params)
    if method.startswith("a"):
        result = await result

    assert result is response
    span = only_span(memory)
    assert attrs(span)["gen_ai.operation.name"] == ("rerank" if rerank else "chat")
    assert attrs(span)["gen_ai.response.id"] == ("rerank-router" if rerank else "resp_123")
    assert attrs(span)["gen_ai.usage.input_tokens"] == (15 if rerank else 12)


def test_router_completion_traced(memory: SimpleNamespace) -> None:
    instrument_litellm()
    router = llm.Router(
        model_list=[
            {
                "model_name": "gpt-4o-mini",
                "litellm_params": {"model": "gpt-4o-mini", "mock_response": "routed"},
            }
        ]
    )
    router.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    spans = finished_spans(memory)
    assert len(spans) == 1
    assert attrs(spans[0])["td.metadata.model_group"] == "gpt-4o-mini"

    uninstrument_litellm()
    memory.span_exporter.clear()
    router = wrap_router(
        llm.Router(
            model_list=[
                {
                    "model_name": "gpt-4o-mini",
                    "litellm_params": {"model": "gpt-4o-mini", "mock_response": "wrapped"},
                }
            ]
        )
    )
    router.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    spans = finished_spans(memory)
    assert len(spans) == 1
    assert spans[0].name == "chat gpt-4o-mini"

    memory.span_exporter.clear()
    instrument_litellm()
    router = wrap_router(
        llm.Router(
            model_list=[
                {
                    "model_name": "gpt-4o-mini",
                    "litellm_params": {"model": "gpt-4o-mini", "mock_response": "nested"},
                }
            ]
        )
    )
    router.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES)

    spans = finished_spans(memory)
    assert len(spans) == 2
    roots = [span for span in spans if span.parent is None]
    children = [span for span in spans if span.parent is not None]
    assert len(roots) == 1
    assert len(children) == 1
    parent = children[0].parent
    root_context = roots[0].context
    assert parent is not None
    assert root_context is not None
    assert parent.span_id == root_context.span_id


async def test_wrap_router_acompletion_stream_is_instrumented(
    memory: SimpleNamespace,
) -> None:
    router = wrap_router(
        llm.Router(
            model_list=[
                {
                    "model_name": "gpt-4o-mini",
                    "litellm_params": {"model": "gpt-4o-mini"},
                }
            ]
        )
    )

    if ROUTER_TAKES_POSITIONAL_STREAM:
        stream = await router.acompletion(
            "gpt-4o-mini", CHAT_MESSAGES, True, mock_response="Router async stream"
        )
    else:
        stream = await router.acompletion(
            "gpt-4o-mini", CHAT_MESSAGES, stream=True, mock_response="Router async stream"
        )
    chunks = [chunk async for chunk in stream]

    assert (
        "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Router async stream"
    )
    a = attrs(only_span(memory))
    assert json_attr(a["gen_ai.output.messages"]) == [
        {"content": "Router async stream", "role": "assistant"}
    ]
    assert isinstance(a["gen_ai.response.time_to_first_chunk"], float)
    assert tuple(cast(Any, a["gen_ai.response.finish_reasons"])) == ("stop",)


def test_instrument_uninstrument_idempotent_and_restores(memory: SimpleNamespace) -> None:
    originals = (
        llm.completion,
        llm.acompletion,
        llm.embedding,
        llm.aembedding,
        llm.rerank,
        llm.arerank,
        llm.responses,
        llm.aresponses,
    )

    instrument_litellm()
    instrumented = (
        llm.completion,
        llm.acompletion,
        llm.embedding,
        llm.aembedding,
        llm.rerank,
        llm.arerank,
        llm.responses,
        llm.aresponses,
    )
    assert instrumented != originals
    instrument_litellm()
    assert (
        llm.completion,
        llm.acompletion,
        llm.embedding,
        llm.aembedding,
        llm.rerank,
        llm.arerank,
        llm.responses,
        llm.aresponses,
    ) == instrumented
    llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, mock_response="one")
    assert len(finished_spans(memory)) == 1

    uninstrument_litellm()
    assert (
        llm.completion,
        llm.acompletion,
        llm.embedding,
        llm.aembedding,
        llm.rerank,
        llm.arerank,
        llm.responses,
        llm.aresponses,
    ) == originals
    llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, mock_response="two")
    assert len(finished_spans(memory)) == 1
    uninstrument_litellm()


def test_uninstrument_does_not_clobber_later_patch(memory: SimpleNamespace) -> None:
    original = llm.completion

    def later_patch(*args: Any, **kwargs: Any) -> str:
        return "later"

    try:
        instrument_litellm()
        llm.completion = later_patch
        uninstrument_litellm()

        assert llm.completion is later_patch

        llm.completion = original
        instrument_litellm()
        llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, mock_response="wrapped")
        assert len(finished_spans(memory)) == 1

        uninstrument_litellm()
        llm.completion(model="gpt-4o-mini", messages=CHAT_MESSAGES, mock_response="unwrapped")
        assert len(finished_spans(memory)) == 1
    finally:
        llm.completion = original
        uninstrument_litellm()


def test_wrappers_fail_open_without_telemetry_init() -> None:
    instrument_litellm()
    response = llm.completion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        mock_response="works without init",
    )

    assert response.choices[0].message.content == "works without init"


def test_provider_attribution_non_openai(memory: SimpleNamespace) -> None:
    instrument_litellm()
    llm.completion(
        model="anthropic/claude-3-5-haiku-20241022",
        messages=CHAT_MESSAGES,
        mock_response="anthropic ok",
    )
    llm.completion(
        model="azure/my-deploy",
        messages=CHAT_MESSAGES,
        mock_response="azure ok",
    )
    llm.completion(
        model="my-azure-deploy",
        messages=CHAT_MESSAGES,
        azure=True,
        mock_response="azure flag ok",
    )
    llm.completion(
        model="gpt-4o-mini",
        messages=CHAT_MESSAGES,
        deployment_id="deployment-from-kwarg",
        mock_response="deployment ok",
    )

    anthropic_span, azure_span, azure_flag_span, deployment_span = finished_spans(memory)
    anthropic_attrs = attrs(anthropic_span)
    azure_attrs = attrs(azure_span)
    azure_flag_attrs = attrs(azure_flag_span)
    deployment_attrs = attrs(deployment_span)
    assert anthropic_attrs["gen_ai.provider.name"] == "anthropic"
    assert anthropic_attrs["gen_ai.request.model"] == "claude-3-5-haiku-20241022"
    assert azure_attrs["gen_ai.provider.name"] == "azure.ai.openai"
    assert azure_attrs["gen_ai.request.model"] == "my-deploy"
    assert azure_flag_attrs["gen_ai.provider.name"] == "azure.ai.openai"
    assert azure_flag_attrs["gen_ai.request.model"] == "my-azure-deploy"
    assert deployment_attrs["gen_ai.provider.name"] == "azure.ai.openai"
    assert deployment_attrs["gen_ai.request.model"] == "deployment-from-kwarg"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_does_not_wait_for_an_install_lock_that_a_thread_of_the_parent_held() -> (
    None
):
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        # A private name: the test must hold the real install lock across the fork.
        with telemetry_dev_litellm._install_lock:  # pyright: ignore[reportPrivateUsage]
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
                uninstrument_litellm()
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


def test_completion_records_the_offered_tools(memory: SimpleNamespace) -> None:
    instrument_litellm()
    parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
    llm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "weather"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather",
                    "parameters": parameters,
                },
            }
        ],
        mock_response="Sunny.",
    )

    assert json_attr(attrs(only_span(memory))["gen_ai.tool.definitions"]) == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Weather",
            "parameters": parameters,
        }
    ]
