"""Wire-level tests: real OTLP HTTP exporters against a local capture server, asserting the
exact request shape the telemetry.dev ingest expects (Bearer auth, protobuf, gzip)."""

# Generated protobuf classes ship without type stubs; relax unknown-type rules here only.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import json
from collections.abc import Generator, Iterable
from typing import Any

import pytest
import requests
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.proto.common.v1.common_pb2 import KeyValue
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Link

import telemetry_dev
import telemetry_dev._export as export_module
from telemetry_dev import _capture_policy
from telemetry_dev._capture_policy import CapturePolicy, span_without_content
from tests.otlp_capture import CaptureServer, otlp_capture_server


@pytest.fixture
def server() -> Generator[CaptureServer]:
    with otlp_capture_server() as capture:
        telemetry_dev.init(
            api_key="td_live_wire",
            base_url=capture.url,
            service_name="wire-svc",
            environment="wiretest",
            export_mode="immediate",
            log_level="silent",
            disable_atexit=True,
        )
        yield capture
        telemetry_dev.shutdown()


def attr_map(attributes: Iterable[KeyValue]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr in attributes:
        value = attr.value
        kind = value.WhichOneof("value")
        out[attr.key] = getattr(value, kind) if kind else None
    return out


def test_trace_export_wire_format(server: CaptureServer) -> None:
    telemetry_dev.start_span(
        "gen", type="generation", model="gpt-4o", provider="openai", input="hi"
    ).end(output="hello", usage={"input_tokens": 11, "output_tokens": 7})
    telemetry_dev.flush()

    (request,) = server.requests_for("/v1/traces")
    assert request.headers["authorization"] == "Bearer td_live_wire"
    assert request.headers["content-type"] == "application/x-protobuf"
    assert request.headers["content-encoding"] == "gzip"

    decoded = ExportTraceServiceRequest()
    decoded.ParseFromString(request.decompressed())
    (resource_spans,) = decoded.resource_spans
    resource_attrs = attr_map(resource_spans.resource.attributes)
    assert resource_attrs["service.name"] == "wire-svc"
    assert resource_attrs["deployment.environment.name"] == "wiretest"

    (scope_spans,) = resource_spans.scope_spans
    assert scope_spans.scope.name == "telemetry_dev"
    assert scope_spans.scope.version == telemetry_dev.__version__

    (span,) = scope_spans.spans
    assert span.name == "gen"
    span_attrs = attr_map(span.attributes)
    assert span_attrs["gen_ai.operation.name"] == "chat"
    assert span_attrs["gen_ai.request.model"] == "gpt-4o"
    assert span_attrs["gen_ai.provider.name"] == "openai"
    assert span_attrs["gen_ai.input.messages"] == "hi"
    assert span_attrs["gen_ai.output.messages"] == "hello"
    assert span_attrs["gen_ai.usage.input_tokens"] == 11
    assert span_attrs["gen_ai.usage.output_tokens"] == 7


def test_log_export_wire_format(server: CaptureServer) -> None:
    with telemetry_dev.start_span("parent") as handle:
        telemetry_dev.log("wired", level="warn", event_name="wire.test")
    telemetry_dev.flush()

    (request,) = server.requests_for("/v1/logs")
    assert request.headers["authorization"] == "Bearer td_live_wire"
    assert request.headers["content-type"] == "application/x-protobuf"
    assert request.headers["content-encoding"] == "gzip"

    decoded = ExportLogsServiceRequest()
    decoded.ParseFromString(request.decompressed())
    (resource_logs,) = decoded.resource_logs
    resource_attrs = attr_map(resource_logs.resource.attributes)
    assert resource_attrs["deployment.environment.name"] == "wiretest"
    (scope_logs,) = resource_logs.scope_logs
    assert scope_logs.scope.name == "telemetry_dev"
    (record,) = scope_logs.log_records
    assert record.body.string_value == "wired"
    assert record.severity_number == 13
    assert record.event_name == "wire.test"
    span_context = handle.span.get_span_context()
    assert record.trace_id == span_context.trace_id.to_bytes(16, "big")
    assert record.span_id == span_context.span_id.to_bytes(8, "big")


def _private_chat() -> None:
    """A generation with content in its input, output, and exception text."""
    with pytest.raises(ValueError):
        with telemetry_dev.start_span(
            "chat", type="generation", model="model-kept", input="secret-prompt"
        ) as generation:
            generation.update(output="secret-reply")
            raise ValueError("secret-error")


def _sent_spans(server: CaptureServer) -> list[bytes]:
    return [request.decompressed() for request in server.requests_for("/v1/traces")]


def test_capture_off_leaves_content_out_and_marks_the_span(server: CaptureServer) -> None:
    server.capture = "off"
    _private_chat()
    telemetry_dev.log("kept body", attributes={"exception.message": "secret-log-error"})
    telemetry_dev.flush()

    # One probe for the span and log exporters: gzipped JSON with the resource and no records.
    (probe,) = server.probes
    assert probe.path == "/v1/traces"
    assert probe.headers["content-encoding"] == "gzip"
    (resource,) = json.loads(probe.decompressed())["resourceSpans"]
    assert {
        "key": "deployment.environment.name",
        "value": {"stringValue": "wiretest"},
    } in resource["resource"]["attributes"]

    (sent,) = _sent_spans(server)
    for secret in (b"secret-prompt", b"secret-reply", b"secret-error"):
        assert secret not in sent
    assert b"model-kept" in sent
    assert b"telemetry.dev.capture.omitted" in sent
    (log,) = server.requests_for("/v1/logs")
    assert b"secret-log-error" not in log.decompressed()
    assert b"kept body" in log.decompressed()


def test_capture_on_sends_content(server: CaptureServer) -> None:
    _private_chat()
    telemetry_dev.flush()

    (sent,) = _sent_spans(server)
    assert b"secret-prompt" in sent
    assert b"telemetry.dev.capture.omitted" not in sent


@pytest.mark.parametrize(
    ("reply", "content_sent"),
    [
        # An ingest without the probe: its empty payload 400 counts as on.
        ((400, {"message": "Request contains no spans"}), True),
        # Any other 400 says nothing about capture.
        ((400, {"message": "Failed to decompress gzip body"}), False),
        ((503, {}), False),
    ],
)
def test_the_probe_reply_decides_the_first_export(
    server: CaptureServer, reply: tuple[int, object], content_sent: bool
) -> None:
    server.capture = None
    server.probe_reply = reply
    _private_chat()
    telemetry_dev.flush()

    (sent,) = _sent_spans(server)
    assert (b"secret-prompt" in sent) == content_sent


def test_a_failed_probe_is_not_repeated_and_an_export_answers(server: CaptureServer) -> None:
    server.probe_reply = (503, {})
    _private_chat()
    _private_chat()
    telemetry_dev.flush()

    assert len(server.probes) == 1
    first, second = _sent_spans(server)
    assert b"secret-prompt" not in first
    assert b"secret-prompt" in second


def test_a_span_without_content_keeps_its_dropped_counts() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        span_limits=SpanLimits(max_span_attributes=2, max_events=1, max_links=1)
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    linked = tracer.start_span("linked").get_span_context()
    span = tracer.start_span("chat", links=[Link(linked), Link(linked), Link(linked)])
    # Set first and last, the content attribute stays whether the limit drops the oldest
    # attributes, as newer OpenTelemetry does, or the newest, as older OpenTelemetry does.
    span.set_attribute("gen_ai.input.messages", "secret")
    span.set_attributes({"a": 1, "b": 2})
    span.set_attribute("gen_ai.input.messages", "secret")
    for name in ("first", "second", "third"):
        span.add_event(name)
    span.end()
    (recorded,) = exporter.get_finished_spans()

    stripped = span_without_content(recorded)

    assert "gen_ai.input.messages" in (recorded.attributes or {})
    assert "gen_ai.input.messages" not in (stripped.attributes or {})
    assert (stripped.dropped_attributes, stripped.dropped_events, stripped.dropped_links) == (
        recorded.dropped_attributes,
        recorded.dropped_events,
        recorded.dropped_links,
    )
    assert recorded.dropped_attributes and recorded.dropped_events and recorded.dropped_links


def _answer(capture: str | None, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    if capture is not None:
        response.headers["x-telemetry-dev-capture"] = capture
    return response


@pytest.mark.parametrize("newer", ["on", "off"])
def test_a_late_answer_to_an_earlier_request_does_not_overwrite_a_newer_one(newer: str) -> None:
    policy = CapturePolicy()
    probes: list[str] = []
    earlier, later = policy.sent(), policy.sent()
    policy.observe(_answer(newer), later)
    policy.observe(_answer("off" if newer == "on" else "on"), earlier)

    # The answer is known, so allows() does not probe.
    assert policy.allows(lambda: probes.append("probe")) == (newer == "on")
    assert probes == []


def test_a_retry_sent_after_another_exports_request_gives_the_newer_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = CapturePolicy()
    session = export_module.otlp_session(policy)
    # The export's first attempt gets a 503; while it waits to retry, another export answers on;
    # then the project turns capture off, and the retry answers off.
    replies = [_answer(None, 503), _answer("off")]

    def reply(*args: Any, **kwargs: Any) -> requests.Response:
        return replies.pop(0)

    def another_export_answers(_: float) -> None:
        policy.observe(_answer("on"), policy.sent())

    monkeypatch.setattr(requests.Session, "request", reply)
    monkeypatch.setattr(export_module, "_sleep", another_export_answers)

    session.post("https://ingest.example/v1/traces", data=b"")

    probes: list[str] = []
    assert not policy.allows(lambda: probes.append("probe"))
    assert probes == []


def test_a_forked_child_probes_again(monkeypatch: pytest.MonkeyPatch) -> None:
    # The child's copy of the parent's probe state can never finish, so the child probes itself.
    policy = CapturePolicy()
    probes: list[str] = []
    assert not policy.allows(lambda: probes.append("parent"))
    monkeypatch.setattr(_capture_policy.os, "getpid", lambda: -1)
    assert not policy.allows(lambda: probes.append("child"))
    assert probes == ["parent", "child"]


def test_no_posts_when_disabled() -> None:
    with otlp_capture_server() as capture:
        client = telemetry_dev.init(
            base_url=capture.url,
            log_level="silent",
            disable_atexit=True,
        )
        assert client.enabled is False
        handle = telemetry_dev.start_span("nope", type="generation", input="x")
        assert handle.traceparent() is None
        handle.update(output="y")
        handle.end()
        telemetry_dev.update_current_span(output="y")
        telemetry_dev.log("nope")
        telemetry_dev.flush()
        telemetry_dev.shutdown()
        assert capture.requests == []


def test_a_log_exporter_without_an_api_key_posts_no_spans() -> None:
    logs = InMemoryLogRecordExporter()
    with otlp_capture_server() as capture:
        telemetry_dev.init(
            base_url=capture.url,
            log_exporter=logs,
            log_level="silent",
            disable_atexit=True,
        )
        with telemetry_dev.start_span("offline"):
            telemetry_dev.log("offline")
        assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=True)
        assert capture.requests == []
        assert capture.probes == []
    (record,) = logs.get_finished_logs()
    assert record.log_record.trace_id


def test_a_lone_surrogate_in_a_name_or_a_message_does_not_lose_the_batch() -> None:
    # As os.fsdecode gives for a file name that is not UTF-8.
    text = "read \udcff.txt"
    with otlp_capture_server() as capture:
        telemetry_dev.init(
            api_key="td_live_wire", base_url=capture.url, log_level="silent", disable_atexit=True
        )
        telemetry_dev.start_span("whole").end()
        telemetry_dev.start_span(text).end()
        telemetry_dev.start_span("renamed").update(name=text).end()
        telemetry_dev.log("whole")
        telemetry_dev.log(text, event_name=text)
        assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=True)

        spans = ExportTraceServiceRequest()
        for request in capture.requests_for("/v1/traces"):
            spans.MergeFromString(request.decompressed())
        logs = ExportLogsServiceRequest()
        for request in capture.requests_for("/v1/logs"):
            logs.MergeFromString(request.decompressed())

    replaced = "read \ufffd.txt"
    assert [
        span.name
        for resource in spans.resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ] == ["whole", replaced, replaced]
    assert [
        (record.body.string_value, record.event_name)
        for resource in logs.resource_logs
        for scope in resource.scope_logs
        for record in scope.log_records
    ] == [("whole", ""), (replaced, replaced)]


def test_env_api_key_and_base_url_reach_the_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    with otlp_capture_server() as capture:
        monkeypatch.setenv("TELEMETRY_DEV_API_KEY", "td_live_env")
        monkeypatch.setenv("TELEMETRY_DEV_BASE_URL", f"{capture.url}//")
        client = telemetry_dev.init(
            export_mode="immediate", log_level="silent", disable_atexit=True
        )
        assert client.enabled is True
        telemetry_dev.start_span("env").end()
        telemetry_dev.flush()
        (request,) = capture.requests_for("/v1/traces")
        assert request.headers["authorization"] == "Bearer td_live_env"
        telemetry_dev.shutdown()
