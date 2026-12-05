from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

import telemetry_dev
from telemetry_dev import TelemetrySpanProcessor
from tests.conftest import MakeClient

_NO_KEY_WARNING = (
    "telemetry-dev: telemetry is off: no API key. Set TELEMETRY_DEV_API_KEY or pass api_key. "
    "Pass enabled=False to turn telemetry off without this message."
)


def test_a_missing_api_key_disables_the_client_and_warns_once_per_process(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Nor shut down a client: flush() then says shut_down.
    monkeypatch.setattr("telemetry_dev._client._shut_down_reason", None)

    def warnings() -> list[str]:
        return [r.getMessage() for r in caplog.records if "no API key" in r.getMessage()]

    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=False, reason="not_initialized")
    # Turned off on purpose, sent elsewhere, or silenced: no warning, and none spent.
    telemetry_dev.init(enabled=False, disable_atexit=True)
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=False, reason="disabled")
    telemetry_dev.init(span_exporter=InMemorySpanExporter(), disable_atexit=True)
    telemetry_dev.init(log_level="silent", disable_atexit=True)
    telemetry_dev.init(session_mode=cast(Any, "bad"), disable_atexit=True)
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=False, reason="invalid_options")
    assert warnings() == []

    client = telemetry_dev.init(disable_atexit=True)
    assert client.enabled is False
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=False, reason="no_api_key")
    # A handler that calls init() on each request, and a processor of the same process.
    telemetry_dev.init(disable_atexit=True)
    TelemetrySpanProcessor()
    assert warnings() == [_NO_KEY_WARNING]
    # As in TS, a disabled client keeps its reason after shutdown().
    telemetry_dev.shutdown()
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=False, reason="no_api_key")


def test_a_flush_that_raises_is_an_export_failure(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make()
    failure = RuntimeError("force_flush failed")

    def raise_failure(*_args: object, **_kwargs: object) -> bool:
        raise failure

    monkeypatch.setattr(env.client._tracer_provider, "force_flush", raise_failure)
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(
        ok=False, reason="export_failed", error=failure
    )


def test_a_flush_that_runs_out_of_time_is_not_a_success(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make()

    def out_of_time(*_args: object) -> bool:
        return False

    monkeypatch.setattr(env.client._tracer_provider, "force_flush", out_of_time)
    result = telemetry_dev.flush(timeout_s=1)
    assert result.reason == "export_failed" and isinstance(result.error, TimeoutError)

    # Each provider finishes within its own timeout, and together they take longer.
    def slow(*_args: object, **_kwargs: object) -> bool:
        time.sleep(0.15)
        return True

    for provider in (env.client._tracer_provider, env.client._logger_provider):
        monkeypatch.setattr(provider, "force_flush", slow)
    result = telemetry_dev.flush(timeout_s=0.2)
    assert result.reason == "export_failed" and isinstance(result.error, TimeoutError)


def test_enabled_false_kill_switch_beats_exporter_seams(make: MakeClient) -> None:
    env = make(enabled=False, session_mode="process")
    assert env.client.enabled is False
    telemetry_dev.start_span("x").end()
    telemetry_dev.log("x")
    assert env.span_exporter.get_finished_spans() == ()
    assert env.log_exporter.get_finished_logs() == ()


@pytest.mark.parametrize("max_attribute_length", [-1, 1.5, float("nan"), float("inf"), True])
def test_invalid_max_attribute_length_fails_open_through_on_error(
    max_attribute_length: Any,
) -> None:
    errors: list[BaseException] = []

    client = telemetry_dev.init(
        api_key="[REDACTED:api-key]",
        max_attribute_length=max_attribute_length,
        on_error=errors.append,
        log_level="silent",
        disable_atexit=True,
    )

    assert client.enabled is False
    assert isinstance(errors[0], ValueError)


@pytest.mark.parametrize("max_stream_bytes", [-1, 2.5, float("nan"), True, "64"])
def test_invalid_max_stream_bytes_fails_open_through_on_error(max_stream_bytes: Any) -> None:
    errors: list[BaseException] = []

    client = telemetry_dev.init(
        api_key="[REDACTED:api-key]",
        max_stream_bytes=max_stream_bytes,
        on_error=errors.append,
        log_level="silent",
        disable_atexit=True,
    )

    assert client.enabled is False
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "max_stream_bytes" in str(errors[0])


def test_none_max_stream_bytes_selects_the_default(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from telemetry_dev._capture import DEFAULT_MAX_STREAM_BYTES, stream_budget

    monkeypatch.setattr(stream_budget, "max_bytes", 1)
    env = make(max_stream_bytes=None)

    assert env.client.enabled is True
    assert stream_budget.max_bytes == DEFAULT_MAX_STREAM_BYTES


@pytest.mark.parametrize(("value", "bound"), [(math.inf, math.inf), (1e8, 100_000_000)])
def test_max_stream_bytes_takes_infinity_and_whole_floats(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch, value: float, bound: float
) -> None:
    from telemetry_dev._capture import stream_budget

    # The bound is process-wide; monkeypatch puts it back for the tests after this one.
    monkeypatch.setattr(stream_budget, "max_bytes", stream_budget.max_bytes)
    env = make(max_stream_bytes=value)

    assert env.client.enabled is True
    assert stream_budget.max_bytes == bound


def test_large_max_attribute_length_remains_enabled(make: MakeClient) -> None:
    env = make(max_attribute_length=2**53)

    assert env.client.enabled is True
    assert env.client.max_attribute_length == 2**53


def test_zero_max_attribute_length_drops_content_and_leaves_raw_attributes_whole(
    make: MakeClient,
) -> None:
    env = make(max_attribute_length=0)

    telemetry_dev.start_span(
        "zero-limit", type="generation", model="m" * 70_000, output="secret"
    ).end()

    attributes = dict(env.span_exporter.get_finished_spans()[0].attributes or {})
    assert attributes.get("gen_ai.output.messages", "") == ""
    assert attributes["gen_ai.request.model"] == "m" * 70_000


@pytest.mark.parametrize(
    ("key", "value", "max_attribute_length", "expected"),
    [
        ("gen_ai.response.finish_reasons", ["stop", "length"], 0, ("stop", "length")),
        ("gen_ai.response.finish_reasons", ["stop", "length"], 4, ("stop", "leng")),
        ("gen_ai.operation.name", "generate_content", 0, "generate_content"),
        ("gen_ai.operation.name", "generate_content", 5, "gener"),
        ("payload", "x" * 100_000, 200_000, "x" * 100_000),
        ("payload", "x" * 100_000, 0, "x" * 100_000),
        ("payload", "x" * 100_000, None, "x" * 100_000),
    ],
)
def test_raw_attributes_follow_the_attribute_backstop_not_the_content_cap(
    make: MakeClient, key: str, value: Any, max_attribute_length: int | None, expected: Any
) -> None:
    env = make(max_attribute_length=max_attribute_length)

    telemetry_dev.start_span("chat", type="generation", attributes={key: value}).end()

    attributes = dict(env.span_exporter.get_finished_spans()[0].attributes or {})
    assert attributes[key] == expected


def test_double_init_replaces_previous_client(make: MakeClient) -> None:
    first = make()
    second = make()
    assert telemetry_dev.get_client() is second.client
    assert first.client._shutdown is True  # pyright: ignore[reportPrivateUsage]
    telemetry_dev.start_span("x").end()
    assert env_spans(first) == 0
    assert env_spans(second) == 1


def env_spans(env: SimpleNamespace) -> int:
    return len(env.span_exporter.get_finished_spans())


def test_shutdown_resets_singleton(make: MakeClient) -> None:
    env = make()
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=True)
    telemetry_dev.shutdown()
    assert telemetry_dev.get_client() is None
    assert env.client.flush() == telemetry_dev.FlushResult(ok=False, reason="shut_down")
    assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=False, reason="shut_down")
    telemetry_dev.start_span("after").end()
    assert env.span_exporter.get_finished_spans() == ()


def _reset_global_tracer_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())


def test_isolated_by_default(make: MakeClient) -> None:
    env = make()
    provider = env.client._tracer_provider  # pyright: ignore[reportPrivateUsage]
    assert trace.get_tracer_provider() is not provider
    trace.get_tracer("other").start_span("foreign").end()
    assert env.span_exporter.get_finished_spans() == ()


def test_register_global_default_filter_is_scope_name_only(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_global_tracer_provider(monkeypatch)
    env = make(register_global=True)
    telemetry_dev.start_span("ours").end()
    trace.get_tracer("some.other.scope").start_span("foreign").end()
    names = [span.name for span in env.span_exporter.get_finished_spans()]
    assert names == ["ours"]


def test_register_global_span_filter_escape_hatch(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_global_tracer_provider(monkeypatch)

    def allow_all(_span: ReadableSpan) -> bool:
        return True

    env = make(register_global=True, span_filter=allow_all)
    telemetry_dev.start_span("ours").end()
    trace.get_tracer("some.other.scope").start_span("foreign").end()
    names = sorted(span.name for span in env.span_exporter.get_finished_spans())
    assert names == ["foreign", "ours"]


def test_isolated_mode_is_unfiltered(make: MakeClient) -> None:
    env = make()
    provider = env.client._tracer_provider  # pyright: ignore[reportPrivateUsage]
    assert isinstance(provider, TracerProvider)
    provider.get_tracer("third.party").start_span("foreign").end()
    assert [span.name for span in env.span_exporter.get_finished_spans()] == ["foreign"]


def test_init_failure_is_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    errors: list[BaseException] = []

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("telemetry_dev._client.StampingSpanProcessor", boom)
    client = telemetry_dev.init(
        api_key="td_live_x",
        log_level="silent",
        disable_atexit=True,
        on_error=errors.append,
    )
    assert client.enabled is False
    assert errors and isinstance(errors[0], RuntimeError)
    telemetry_dev.start_span("still fine").end()
