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
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.proto.common.v1.common_pb2 import KeyValue

import telemetry_dev
from telemetry_dev import _capture_policy
from telemetry_dev._capture_policy import CapturePolicy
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
