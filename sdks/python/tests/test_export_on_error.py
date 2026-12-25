from __future__ import annotations

# pyright: reportPrivateUsage=false
import atexit
import ctypes
import json
import logging
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import opentelemetry.sdk._logs.export as log_export
import pytest
import requests
from google.rpc.status_pb2 import Status
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    LogRecordExporter,
    LogRecordExportResult,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    Gauge,
    InMemoryMetricReader,
    Metric,
    MetricExportResult,
    MetricsData,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import INVALID_SPAN_CONTEXT, NonRecordingSpan
from opentelemetry.util._once import Once
from opentelemetry.util.types import AttributeValue

import telemetry_dev
import telemetry_dev._client as client_module
import telemetry_dev._export as export_module
import telemetry_dev._prompts as prompts_module
import telemetry_dev._spans as spans_module
from telemetry_dev._capture import CaptureBudget, stream_budget
from telemetry_dev._export import (
    ExportFailures,
    ExportQueueBudget,
    IngestError,
    ReportingLogExporter,
    ReportingSpanExporter,
    _log_bound,
    _span_bound,
    _span_with_attributes,
    after_export,
    exporting,
)
from telemetry_dev._metrics import (
    GuardedOTLPMetricExporter,
    MetricsRecorder,
    OutputChunkAggregation,
)
from telemetry_dev._spans import output_chunk_aggregate
from telemetry_dev.otel import TelemetrySpanProcessor
from tests.otlp_capture import otlp_capture_server

_EMPTY_ATTRIBUTES: Mapping[str, AttributeValue] = {}


class FakeSpanExporter(SpanExporter):
    def __init__(self, outcome: SpanExportResult | BaseException) -> None:
        self._outcome = outcome
        self.export_calls = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.export_calls += 1
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def shutdown(self) -> None:
        pass


class FakeLogExporter(LogRecordExporter):
    def __init__(self, outcome: LogRecordExportResult | BaseException) -> None:
        self._outcome = outcome
        self.export_calls = 0

    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        self.export_calls += 1
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def shutdown(self, **_kwargs: Any) -> None:
        pass


def _metrics_data_with_data_points(count: int) -> MetricsData:
    return MetricsData(
        resource_metrics=[
            ResourceMetrics(
                resource=Resource(_EMPTY_ATTRIBUTES),
                scope_metrics=[
                    ScopeMetrics(
                        scope=InstrumentationScope("test"),
                        metrics=[
                            Metric(
                                name="requests",
                                description=None,
                                unit="1",
                                data=Gauge(
                                    data_points=[
                                        NumberDataPoint(
                                            attributes=_EMPTY_ATTRIBUTES,
                                            start_time_unix_nano=1,
                                            time_unix_nano=2,
                                            value=index,
                                        )
                                        for index in range(count)
                                    ]
                                ),
                            )
                        ],
                        schema_url="",
                    )
                ],
                schema_url="",
            )
        ]
    )


def test_span_export_failure_result_reports_error_and_passes_result_through() -> None:
    errors: list[BaseException] = []
    inner = FakeSpanExporter(SpanExportResult.FAILURE)

    result = ReportingSpanExporter(inner, ExportFailures(errors.append)).export(())

    assert result is SpanExportResult.FAILURE
    assert inner.export_calls == 1
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert str(errors[0]) == "telemetry.dev trace export failed"


def test_span_export_exception_reports_original_error_and_returns_failure() -> None:
    errors: list[BaseException] = []
    boom = ConnectionError("span transport down")
    inner = FakeSpanExporter(boom)

    result = ReportingSpanExporter(inner, ExportFailures(errors.append)).export(())

    assert result is SpanExportResult.FAILURE
    assert inner.export_calls == 1
    assert errors == [boom]


def test_span_export_success_does_not_report_error() -> None:
    errors: list[BaseException] = []
    inner = FakeSpanExporter(SpanExportResult.SUCCESS)

    result = ReportingSpanExporter(inner, ExportFailures(errors.append)).export(())

    assert result is SpanExportResult.SUCCESS
    assert inner.export_calls == 1
    assert errors == []


def test_log_export_failure_result_reports_error_and_passes_result_through() -> None:
    errors: list[BaseException] = []
    inner = FakeLogExporter(LogRecordExportResult.FAILURE)

    result = ReportingLogExporter(inner, ExportFailures(errors.append)).export(())

    assert result is LogRecordExportResult.FAILURE
    assert inner.export_calls == 1
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert str(errors[0]) == "telemetry.dev log export failed"


def test_log_export_exception_reports_original_error_and_returns_failure() -> None:
    errors: list[BaseException] = []
    boom = ConnectionError("log transport down")
    inner = FakeLogExporter(boom)

    result = ReportingLogExporter(inner, ExportFailures(errors.append)).export(())

    assert result is LogRecordExportResult.FAILURE
    assert inner.export_calls == 1
    assert errors == [boom]


def test_log_export_success_does_not_report_error() -> None:
    errors: list[BaseException] = []
    inner = FakeLogExporter(LogRecordExportResult.SUCCESS)

    result = ReportingLogExporter(inner, ExportFailures(errors.append)).export(())

    assert result is LogRecordExportResult.SUCCESS
    assert inner.export_calls == 1
    assert errors == []


def test_metric_export_failure_result_reports_error_and_passes_result_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[BaseException] = []
    calls: list[MetricsData] = []

    def export_failure(
        self: OTLPMetricExporter,
        metrics_data: MetricsData,
        timeout_millis: float | None = 10_000,
        **kwargs: Any,
    ) -> MetricExportResult:
        calls.append(metrics_data)
        return MetricExportResult.FAILURE

    monkeypatch.setattr(OTLPMetricExporter, "export", export_failure)
    exporter = GuardedOTLPMetricExporter(
        "http://example.test/v1/metrics", failures=ExportFailures(errors.append)
    )
    metrics_data = _metrics_data_with_data_points(1)

    result = exporter.export(metrics_data)

    assert result is MetricExportResult.FAILURE
    assert calls == [metrics_data]
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert str(errors[0]) == "telemetry.dev metric export failed"


def test_metric_export_exception_reports_original_error_and_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[BaseException] = []
    calls: list[MetricsData] = []
    boom = TimeoutError("metric transport down")

    def export_raises(
        self: OTLPMetricExporter,
        metrics_data: MetricsData,
        timeout_millis: float | None = 10_000,
        **kwargs: Any,
    ) -> MetricExportResult:
        calls.append(metrics_data)
        raise boom

    monkeypatch.setattr(OTLPMetricExporter, "export", export_raises)
    exporter = GuardedOTLPMetricExporter(
        "http://example.test/v1/metrics", failures=ExportFailures(errors.append)
    )
    metrics_data = _metrics_data_with_data_points(1)

    result = exporter.export(metrics_data)

    assert result is MetricExportResult.FAILURE
    assert calls == [metrics_data]
    assert errors == [boom]


def test_metric_export_success_does_not_report_error(monkeypatch: pytest.MonkeyPatch) -> None:
    errors: list[BaseException] = []
    calls: list[MetricsData] = []

    def export_success(
        self: OTLPMetricExporter,
        metrics_data: MetricsData,
        timeout_millis: float | None = 10_000,
        **kwargs: Any,
    ) -> MetricExportResult:
        calls.append(metrics_data)
        return MetricExportResult.SUCCESS

    monkeypatch.setattr(OTLPMetricExporter, "export", export_success)
    exporter = GuardedOTLPMetricExporter(
        "http://example.test/v1/metrics", failures=ExportFailures(errors.append)
    )
    metrics_data = _metrics_data_with_data_points(1)

    result = exporter.export(metrics_data)

    assert result is MetricExportResult.SUCCESS
    assert calls == [metrics_data]
    assert errors == []


def test_metric_export_skips_empty_collections_without_reporting_or_ending_a_failure_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[BaseException] = []
    calls: list[MetricsData] = []

    def export_failure(
        self: OTLPMetricExporter,
        metrics_data: MetricsData,
        timeout_millis: float | None = 10_000,
        **kwargs: Any,
    ) -> MetricExportResult:
        calls.append(metrics_data)
        return MetricExportResult.FAILURE

    monkeypatch.setattr(OTLPMetricExporter, "export", export_failure)
    exporter = GuardedOTLPMetricExporter(
        "http://example.test/v1/metrics", failures=ExportFailures(errors.append)
    )
    empty = _metrics_data_with_data_points(0)
    failing = _metrics_data_with_data_points(1)

    assert exporter.export(empty) is MetricExportResult.SUCCESS
    assert errors == []
    assert exporter.export(failing) is MetricExportResult.FAILURE
    # The empty collection sends no request, so the series of failures continues.
    assert exporter.export(empty) is MetricExportResult.SUCCESS
    assert exporter.export(failing) is MetricExportResult.FAILURE

    assert calls == [failing, failing]
    assert len(errors) == 1


def test_an_ingest_outage_is_one_report_until_an_export_reaches_the_ingest_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    errors: list[BaseException] = []

    with otlp_capture_server() as ingest:
        ingest.status = 503
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            export_mode="immediate",
            log_level="error",
            disable_atexit=True,
            on_error=errors.append,
        )

        # One outage stops traces, logs, and metrics.
        telemetry_dev.start_span("chat", type="generation").end()
        telemetry_dev.log("first outage")
        telemetry_dev.flush()
        assert {request.path for request in ingest.requests} == {
            "/v1/logs",
            "/v1/metrics",
            "/v1/traces",
        }
        # A flush with no new metrics sends no metric request, and the series continues.
        metric_requests = len(ingest.requests_for("/v1/metrics"))
        telemetry_dev.flush()
        assert len(ingest.requests_for("/v1/metrics")) == metric_requests
        telemetry_dev.log("still in the first outage")
        assert len(errors) == 1
        outage = telemetry_dev.flush()
        assert (outage.ok, outage.reason) == (False, "export_failed")
        assert isinstance(outage.error, IngestError) and outage.error.status == 503

        ingest.status = 200
        telemetry_dev.log("the ingest is back")
        assert telemetry_dev.flush() == telemetry_dev.FlushResult(ok=True)
        ingest.status = 503
        telemetry_dev.log("second outage")
        telemetry_dev.log("still in the second outage")
        telemetry_dev.shutdown()

    assert len(errors) == 2
    assert str(errors[0]) == "telemetry.dev trace ingest failed: 503"
    assert str(errors[1]) == "telemetry.dev log ingest failed: 503"
    logged = [record for record in caplog.records if record.name == "telemetry_dev"]
    assert len(logged) == 2


_NO_TELEMETRY = "This API key cannot send telemetry. Create a key with Send telemetry access."


@pytest.mark.parametrize(
    ("status", "content_type", "body", "message", "rejected"),
    [
        (
            403,
            "application/x-protobuf",
            Status(code=7, message=_NO_TELEMETRY).SerializeToString(),
            f"telemetry.dev trace ingest failed: 403 {_NO_TELEMETRY}",
            403,
        ),
        (
            401,
            "application/json",
            json.dumps({"code": 16, "message": "API key was not accepted"}).encode(),
            "telemetry.dev trace ingest failed: 401 API key was not accepted",
            401,
        ),
        # Bytes that read as a protobuf Status, from a proxy that answers with text.
        (400, "text/plain", b"\x12\x04oops", "telemetry.dev trace ingest failed: 400", None),
    ],
)
def test_a_refused_export_reports_the_message_of_the_ingest(
    status: int,
    content_type: str,
    body: bytes,
    message: str,
    rejected: int | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    errors: list[BaseException] = []

    with otlp_capture_server() as ingest:
        ingest.status = status
        ingest.error_type = content_type
        ingest.error_body = body
        client = telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            export_mode="immediate",
            log_level="error",
            disable_atexit=True,
            on_error=errors.append,
        )
        telemetry_dev.start_span("step").end()
        result = telemetry_dev.flush()
        assert [str(error) for error in errors] == [message]
        assert result == telemetry_dev.FlushResult(
            ok=False, reason="export_failed", error=errors[0]
        )
        failures = client.export_failures
        assert (failures.rejected and failures.rejected.status) == rejected
        # One line with what to do, without a traceback.
        advice = (
            ". Check TELEMETRY_DEV_API_KEY or api_key: the key may be mistyped, revoked, or for "
            "another server."
        )
        assert [r.getMessage() for r in caplog.records if r.name == "telemetry_dev"] == [
            f"telemetry-dev: {message}{advice if status == 401 else ''}"
        ]

        # An export that reaches the ingest ends the rejection.
        ingest.status = 200
        telemetry_dev.start_span("step").end()
        telemetry_dev.flush()
        assert failures.rejected is None
        telemetry_dev.shutdown()


def _record_retry_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr(export_module, "_sleep", waits.append)
    return waits


@pytest.mark.parametrize(
    ("status", "retry_after", "waits"),
    [
        (503, None, [0.1, 0.5]),
        (429, "1", [1.0, 1.0]),
        # Past the 2 s cap, as an exhausted monthly quota: the export ends at once.
        (429, "5", []),
        (429, "3600", []),
        (400, None, []),
    ],
)
def test_a_refusal_that_may_pass_soon_is_tried_twice_more_within_seconds(
    status: int,
    retry_after: str | None,
    waits: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorded = _record_retry_waits(monkeypatch)
    with otlp_capture_server() as ingest:
        ingest.status = status
        ingest.retry_after = retry_after
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            log_level="error",
            disable_atexit=True,
            metric_reader=InMemoryMetricReader(),
        )
        telemetry_dev.start_span("step").end()
        result = telemetry_dev.flush()
        assert recorded == waits
        assert len(ingest.requests_for("/v1/traces")) == len(waits) + 1
        assert isinstance(result.error, IngestError) and result.error.status == status
        # As in TS, the error says why the retries were skipped.
        assert str(result.error).endswith(f"; retry-after {retry_after} exceeds 2s retry cap") == (
            retry_after is not None and float(retry_after) > 2
        )
        telemetry_dev.shutdown()
    # One line of this SDK, and none of OpenTelemetry's exporter.
    assert [r.name for r in caplog.records] == ["telemetry_dev"]


def test_a_retry_after_date_without_a_zone_is_read_as_gmt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _record_retry_waits(monkeypatch)
    # Read as local time west of GMT, the asctime form of an hour ago would be hours ahead, past
    # the cap, and the export would end without its retries.
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        with otlp_capture_server() as ingest:
            ingest.status = 503
            ingest.retry_after = time.strftime(
                "%a %b %d %H:%M:%S %Y", time.gmtime(time.time() - 3600)
            )
            telemetry_dev.init(
                api_key="[REDACTED:api-key]",
                base_url=ingest.url,
                log_level="silent",
                disable_atexit=True,
                metric_reader=InMemoryMetricReader(),
            )
            telemetry_dev.start_span("step").end()
            telemetry_dev.flush()
            telemetry_dev.shutdown()
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
    assert recorded == [0.0, 0.0]


def test_an_ingest_that_cannot_be_reached_ends_the_export_within_seconds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recorded = _record_retry_waits(monkeypatch)
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    telemetry_dev.init(
        api_key="td_live_test",
        base_url=f"http://127.0.0.1:{port}",
        log_level="error",
        disable_atexit=True,
        metric_reader=InMemoryMetricReader(),
    )
    telemetry_dev.start_span("step").end()
    result = telemetry_dev.flush()
    assert recorded == [0.1, 0.5]
    assert result.reason == "export_failed"
    assert str(result.error).startswith(
        "telemetry.dev trace export did not reach the ingest (HTTPConnectionPool("
    )
    assert [r.getMessage() for r in caplog.records] == [f"telemetry-dev: {result.error}"]


def test_an_ingest_that_does_not_answer_in_time_is_not_reported_as_unreached() -> None:
    with socket.socket() as silent:
        # Connections complete in the backlog, and no answer comes.
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=f"http://127.0.0.1:{silent.getsockname()[1]}",
            log_level="silent",
            disable_atexit=True,
            timeout=0.3,
            metric_reader=InMemoryMetricReader(),
        )
        telemetry_dev.start_span("step").end()
        result = telemetry_dev.flush()
    assert str(result.error).startswith("telemetry.dev trace export failed (")
    assert "timed out" in str(result.error)


# Immediate mode exports when the span ends, before the flush starts.
@pytest.mark.parametrize("export_mode", ["batched", "immediate"])
def test_a_failed_export_of_an_exporter_override_fails_only_the_next_flush(
    monkeypatch: pytest.MonkeyPatch, export_mode: Literal["batched", "immediate"]
) -> None:
    monkeypatch.delenv("TELEMETRY_DEV_API_KEY", raising=False)
    errors: list[BaseException] = []
    spans = FakeSpanExporter(SpanExportResult.FAILURE)
    telemetry_dev.init(
        log_level="silent",
        disable_atexit=True,
        on_error=errors.append,
        span_exporter=spans,
        export_mode=export_mode,
    )
    telemetry_dev.start_span("refused").end()
    result = telemetry_dev.flush()
    assert (result.ok, result.reason, str(result.error)) == (
        False,
        "export_failed",
        "telemetry.dev trace exporter override failed to export",
    )
    assert errors == [result.error]

    # No ingest can tell this SDK that exports pass again: the next flush stands on its own.
    spans._outcome = SpanExportResult.SUCCESS
    telemetry_dev.start_span("delivered").end()
    assert telemetry_dev.flush().ok
    telemetry_dev.shutdown()


def test_a_log_exporter_override_with_the_deprecated_result_fails_the_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deprecated = getattr(log_export, "LogExportResult", None)
    if deprecated is None or deprecated is LogRecordExportResult:
        pytest.skip("this OpenTelemetry has no separate LogExportResult")
    monkeypatch.delenv("TELEMETRY_DEV_API_KEY", raising=False)
    errors: list[BaseException] = []
    telemetry_dev.init(
        log_level="silent",
        disable_atexit=True,
        on_error=errors.append,
        span_exporter=FakeSpanExporter(SpanExportResult.SUCCESS),
        log_exporter=FakeLogExporter(deprecated.FAILURE),
    )
    telemetry_dev.log("refused")
    result = telemetry_dev.flush()
    telemetry_dev.shutdown()
    assert (result.ok, str(result.error)) == (
        False,
        "telemetry.dev log exporter override failed to export",
    )
    assert errors == [result.error]


def test_shutdown_reports_a_failed_final_export_of_an_exporter_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TELEMETRY_DEV_API_KEY", raising=False)
    errors: list[BaseException] = []
    telemetry_dev.init(
        log_level="silent",
        disable_atexit=True,
        on_error=errors.append,
        span_exporter=FakeSpanExporter(SpanExportResult.FAILURE),
    )
    # Batched: the span waits in the queue, so shutdown makes the export.
    telemetry_dev.start_span("queued").end()
    telemetry_dev.shutdown()
    assert [str(error) for error in errors] == [
        "telemetry.dev trace exporter override failed to export"
    ]


def test_a_span_exporter_that_fails_to_shut_down_does_not_lose_the_queued_logs_and_metrics() -> (
    None
):
    class BadShutdown(FakeSpanExporter):
        def shutdown(self) -> None:
            raise RuntimeError("shutdown failed")

    with otlp_capture_server() as ingest:
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            span_exporter=BadShutdown(SpanExportResult.SUCCESS),
        )
        telemetry_dev.start_span("chat", type="generation").end()
        telemetry_dev.log("queued")
        telemetry_dev.shutdown()
        assert {request.path for request in ingest.requests} == {"/v1/logs", "/v1/metrics"}


@pytest.mark.parametrize("during_probe", [True, False])
def test_an_interrupt_during_an_export_is_raised(
    monkeypatch: pytest.MonkeyPatch, during_probe: bool
) -> None:
    errors: list[BaseException] = []
    context = otel_context.get_current()
    request = requests.Session.request

    def interrupted(self: requests.Session, *args: Any, **kwargs: Any) -> requests.Response:
        if not during_probe and "x-telemetry-dev-capture-probe" in kwargs.get("headers", {}):
            return request(self, *args, **kwargs)
        raise KeyboardInterrupt

    with otlp_capture_server() as ingest:
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            export_mode="immediate",
            log_level="silent",
            disable_atexit=True,
            on_error=errors.append,
        )
        provider = TracerProvider()
        provider.add_span_processor(
            TelemetrySpanProcessor(
                api_key="td_live_test", base_url=ingest.url, export_mode="immediate"
            )
        )
        with monkeypatch.context() as patch:
            patch.setattr(requests.Session, "request", interrupted)
            with pytest.raises(KeyboardInterrupt):
                telemetry_dev.start_span("chat", type="generation").end()
            with pytest.raises(KeyboardInterrupt):
                telemetry_dev.log("interrupted")
            # The metrics of the span.
            with pytest.raises(KeyboardInterrupt):
                telemetry_dev.flush()
            attributes = {"gen_ai.operation.name": "chat"}
            with pytest.raises(KeyboardInterrupt):
                provider.get_tracer("byo").start_span("chat", attributes=attributes).end()
            with pytest.raises(KeyboardInterrupt):
                provider.force_flush()
        # An app that catches the interrupt goes on in the context that it had.
        assert otel_context.get_current() == context
        provider.shutdown()
        telemetry_dev.shutdown()
    assert errors == []


def test_an_interrupt_in_an_exporter_override_does_not_fail_the_next_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TELEMETRY_DEV_API_KEY", raising=False)
    errors: list[BaseException] = []
    telemetry_dev.init(
        log_level="silent",
        disable_atexit=True,
        on_error=errors.append,
        span_exporter=FakeSpanExporter(KeyboardInterrupt()),
        export_mode="immediate",
    )
    with pytest.raises(KeyboardInterrupt):
        telemetry_dev.start_span("interrupted").end()
    assert telemetry_dev.flush().ok
    assert errors == []
    telemetry_dev.shutdown()


def test_a_flush_reports_a_failure_of_an_override_next_to_a_refusal_of_the_ingest() -> None:
    errors: list[BaseException] = []
    with otlp_capture_server() as ingest:
        ingest.path_status["/v1/logs"] = 400
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            on_error=errors.append,
            span_exporter=FakeSpanExporter(SpanExportResult.FAILURE),
            metric_reader=InMemoryMetricReader(),
        )
        telemetry_dev.start_span("span").end()
        telemetry_dev.log("refused")
        result = telemetry_dev.flush()
        telemetry_dev.shutdown()
    # Each failure once: the refusal from the log exporter, and the override's failure.
    assert sorted(str(error) for error in errors) == [
        "telemetry.dev log ingest failed: 400",
        "telemetry.dev trace exporter override failed to export",
    ]
    # The ingest's refusal stands until an export passes, so it is the result.
    assert (result.ok, str(result.error)) == (False, "telemetry.dev log ingest failed: 400")


@pytest.mark.parametrize(
    ("api_key", "timeout", "key_advice"),
    [
        # A key read from a file with its final newline.
        ("td_live_secret\n", 10.0, True),
        # A zero-width space pasted with the key, which http.client cannot encode.
        ("td_live_secret\u200b", 10.0, True),
        # A valid key: the ValueError of a negative timeout is not about the key.
        ("td_live_secret", -1.0, False),
    ],
)
def test_an_api_key_that_is_not_a_valid_header_is_not_in_the_failure(
    caplog: pytest.LogCaptureFixture, api_key: str, timeout: float, key_advice: bool
) -> None:
    caplog.set_level(logging.DEBUG)
    errors: list[BaseException] = []
    with otlp_capture_server() as ingest:
        telemetry_dev.init(
            api_key=api_key,
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            on_error=errors.append,
            timeout=timeout,
            metric_reader=InMemoryMetricReader(),
        )
        telemetry_dev.start_span("step").end()
        result = telemetry_dev.flush()
        telemetry_dev.shutdown()
    assert result.reason == "export_failed" and errors
    for error in [result.error, *errors]:
        assert "td_live_secret" not in str(error)
        assert "network" not in str(error)
    # The error names its type, and what to check only when the key caused it, on every
    # OpenTelemetry version.
    assert str(result.error).startswith("telemetry.dev trace export failed (")
    assert ("TELEMETRY_DEV_API_KEY" in str(result.error)) is key_advice
    assert "td_live_secret" not in caplog.text


def test_a_retry_that_fails_otherwise_does_not_report_the_earlier_unreached_ingest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _record_retry_waits(monkeypatch)
    failures = iter(
        [
            # The capture probe, which is not retried.
            requests.exceptions.ConnectionError("probe refused"),
            requests.exceptions.ConnectionError("refused"),
            requests.exceptions.ChunkedEncodingError(),
        ]
    )

    def request(*_args: object, **_kwargs: object) -> requests.Response:
        raise next(failures)

    monkeypatch.setattr(requests.Session, "request", request)
    telemetry_dev.init(
        api_key="[REDACTED:api-key]",
        log_level="silent",
        disable_atexit=True,
        metric_reader=InMemoryMetricReader(),
    )
    telemetry_dev.start_span("step").end()
    result = telemetry_dev.flush()
    assert str(result.error) == "telemetry.dev trace export failed (ChunkedEncodingError)"


def test_an_ingest_url_without_a_scheme_names_the_ingest_url() -> None:
    telemetry_dev.init(
        api_key="[REDACTED:api-key]",
        base_url="api.telemetry.dev",
        log_level="silent",
        disable_atexit=True,
        metric_reader=InMemoryMetricReader(),
    )
    telemetry_dev.start_span("step").end()
    result = telemetry_dev.flush()
    assert "TELEMETRY_DEV_BASE_URL or base_url" in str(result.error)


def test_a_retry_wait_that_outlasts_the_timeout_ends_with_the_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The wait fits in the timeout, and the sleep overshoots it.
    def overshoot(_wait: float) -> None:
        time.sleep(0.6)

    monkeypatch.setattr(export_module, "_sleep", overshoot)
    with otlp_capture_server() as ingest:
        ingest.status = 503
        telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            timeout=0.5,
            metric_reader=InMemoryMetricReader(),
        )
        telemetry_dev.start_span("step").end()
        result = telemetry_dev.flush()
        assert len(ingest.requests_for("/v1/traces")) == 1
        telemetry_dev.shutdown()
    assert isinstance(result.error, IngestError) and result.error.status == 503


def test_an_export_with_no_response_does_not_report_an_earlier_refusal_of_its_thread() -> None:
    errors: list[BaseException] = []

    with otlp_capture_server() as ingest:
        ingest.path_status["/v1/traces"] = 401
        client = telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            timeout=0.5,
            on_error=errors.append,
        )
        # A flush exports on the thread that calls it. The span exports run on one thread, and the
        # log export on another.
        with ThreadPoolExecutor(1) as span_thread:
            telemetry_dev.start_span("refused").end()
            span_thread.submit(telemetry_dev.flush).result()
            # A log reaches the ingest on another thread, which ends the refusal.
            telemetry_dev.log("reaches the ingest")
            telemetry_dev.flush()
            assert client.export_failures.rejected is None
            # The next span export on the span thread gets no response before its timeout.
            ingest.post_delay = 1.0
            telemetry_dev.start_span("times out").end()
            span_thread.submit(telemetry_dev.flush).result()
            ingest.post_delay = 0
        telemetry_dev.shutdown()

    assert str(errors[0]) == "telemetry.dev trace ingest failed: 401"
    # The generic message, or the timeout itself from the exporter versions that raise it. The
    # timeout's message names the server's port, which can contain "401".
    assert len(errors) == 2
    assert getattr(errors[1], "status", None) is None


def test_a_failure_during_a_slow_report_on_another_thread_is_quiet_and_does_not_wait() -> None:
    errors: list[BaseException] = []
    first_report_started = threading.Event()
    second_failure_done = threading.Event()

    def slow_on_error(error: BaseException) -> None:
        errors.append(error)
        if len(errors) == 1:
            first_report_started.set()
            second_failure_done.wait(timeout=5)

    failures = ExportFailures(slow_on_error)
    spans = ReportingSpanExporter(FakeSpanExporter(SpanExportResult.FAILURE), failures)
    logs = ReportingLogExporter(FakeLogExporter(LogRecordExportResult.FAILURE), failures)

    span_thread = threading.Thread(target=spans.export, args=((),))
    span_thread.start()
    assert first_report_started.wait(timeout=5)
    assert logs.export(()) is LogRecordExportResult.FAILURE
    # The second export did not wait for the first on_error call.
    assert span_thread.is_alive()
    second_failure_done.set()
    span_thread.join(timeout=5)

    assert len(errors) == 1


def test_a_flush_reports_a_refused_signal_even_when_another_reaches_the_ingest_after_it() -> None:
    with otlp_capture_server() as ingest:
        # A flush exports traces, then logs, then metrics.
        ingest.path_status["/v1/logs"] = 400
        telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
        )
        telemetry_dev.start_span("chat", type="generation", model="gpt-4o").end()
        telemetry_dev.log("refused")
        result = telemetry_dev.flush()
        assert ingest.requests_for("/v1/metrics")
        telemetry_dev.shutdown()
    assert isinstance(result.error, IngestError) and result.error.status == 400


def test_a_flush_from_on_error_does_not_hide_the_refusal_of_the_flush_that_failed() -> None:
    def flush_on_error(_error: BaseException) -> None:
        telemetry_dev.flush()

    with otlp_capture_server() as ingest:
        ingest.path_status["/v1/traces"] = 400
        telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            on_error=flush_on_error,
        )
        telemetry_dev.start_span("refused").end()
        # The log export, after the refused trace export, reaches the ingest.
        telemetry_dev.log("delivered")
        result = telemetry_dev.flush()
        assert ingest.requests_for("/v1/logs")
        telemetry_dev.shutdown()
    assert isinstance(result.error, IngestError) and result.error.status == 400


def test_an_outage_that_stops_byo_traces_and_metrics_is_one_report() -> None:
    errors: list[BaseException] = []

    with otlp_capture_server() as ingest:
        # The exporters do not retry a 400, thus each export stops after one request.
        ingest.status = 400
        processor = TelemetrySpanProcessor(
            api_key="td_live_test",
            base_url=ingest.url,
            export_mode="immediate",
            on_error=errors.append,
        )
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(processor)
        span = provider.get_tracer("user-app").start_span("chat")
        span.set_attribute("gen_ai.operation.name", "chat")
        span.end()
        # The shutdown sends the metrics.
        provider.shutdown()

    assert sorted(request.path for request in ingest.requests) == ["/v1/metrics", "/v1/traces"]
    assert len(errors) == 1
    assert str(errors[0]) == "telemetry.dev trace ingest failed: 400"


_MAX_BODY_BYTES = 16 * 1024 * 1024


def test_batches_over_the_ingest_limit_are_split_into_requests_that_fit_and_time_out_alone() -> (
    None
):
    errors: list[BaseException] = []
    with otlp_capture_server() as ingest:
        # Two requests take longer than one timeout, so a timeout over the whole export fails this.
        ingest.post_delay = 0.6
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            log_level="error",
            disable_atexit=True,
            timeout=1.0,
            on_error=errors.append,
        )
        # Two 9 MB spans: together they exceed the 16 MiB limit, each one fits.
        for name in ("first", "second"):
            telemetry_dev.start_span(name, attributes={"payload": "p" * 9_000_000}).end()
        telemetry_dev.flush()
        telemetry_dev.shutdown()

        bodies = [request.decompressed() for request in ingest.requests_for("/v1/traces")]
        assert errors == []
        assert len(bodies) == 2
        for body in bodies:
            assert len(body) <= _MAX_BODY_BYTES
            assert body.count(b"p" * 9_000_000) == 1


@pytest.mark.parametrize("kind", ["span", "log"])
def test_a_record_over_the_ingest_limit_is_sent_with_its_longest_attribute_cut(
    kind: str,
) -> None:
    errors: list[BaseException] = []
    attributes = {"first": "a" * 10_000_000, "other": "z" * 9_000_000, "keep": "kept"}
    with otlp_capture_server() as ingest:
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            export_mode="immediate",
            log_level="error",
            disable_atexit=True,
            on_error=errors.append,
        )
        if kind == "span":
            telemetry_dev.start_span("oversized", attributes=attributes).end()
        else:
            telemetry_dev.log("oversized", attributes=attributes)
        telemetry_dev.shutdown()

        requests = ingest.requests_for("/v1/traces" if kind == "span" else "/v1/logs")
        assert len(requests) == 1
        body = requests[0].decompressed()
        # Only the excess is cut: the request ends up just under the limit, not far below it.
        assert _MAX_BODY_BYTES - 64 < len(body) <= _MAX_BODY_BYTES
        assert b"z" * 9_000_000 in body
        assert b"a...[truncated]" in body
        assert b"kept" in body
        # The flag's key followed by its value, an AnyValue with bool_value true.
        assert b"telemetry.dev.capture.truncated\x12\x02\x10\x01" in body
        assert any("longest values were truncated" in str(error) for error in errors)


def test_a_log_record_whose_message_is_over_the_ingest_limit_is_sent_with_its_message_cut() -> None:
    errors: list[BaseException] = []
    with otlp_capture_server() as ingest:
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            export_mode="immediate",
            log_level="error",
            disable_atexit=True,
            on_error=errors.append,
        )
        telemetry_dev.log("b" * 17_000_000, attributes={"keep": "kept"})
        telemetry_dev.shutdown()

        requests = ingest.requests_for("/v1/logs")
        assert len(requests) == 1
        body = requests[0].decompressed()
        assert _MAX_BODY_BYTES - 64 < len(body) <= _MAX_BODY_BYTES
        assert b"b...[truncated]" in body
        assert b"kept" in body
        assert b"telemetry.dev.capture.truncated\x12\x02\x10\x01" in body
        assert any("longest values were truncated" in str(error) for error in errors)


def test_a_span_that_fits_once_its_multi_byte_text_is_cut_is_sent_not_dropped() -> None:
    finished = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(finished))
    provider.get_tracer("test").start_span("oversized").end()
    span = finished.get_finished_spans()[0]

    def with_payload(length: int) -> ReadableSpan:
        return _span_with_attributes(span, {"payload": ["p" * length], "emoji": "\U0001f916" * 100})

    # The array cannot be cut. Cutting the emoji to the marker removes 386 bytes but only 186
    # UTF-16 units, so the count of units alone says the span still does not fit.
    base = encode_spans([with_payload(16_000_000)]).ByteSize()
    record = with_payload(16_000_000 + _MAX_BODY_BYTES - base + 300)
    sent: list[bytes] = []

    class Capture(FakeSpanExporter):
        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            sent.append(encode_spans(spans).SerializeToString())
            return SpanExportResult.SUCCESS

    exporter = ReportingSpanExporter(Capture(SpanExportResult.SUCCESS), ExportFailures(None))
    assert exporter.export([record]) is SpanExportResult.SUCCESS
    assert len(sent) == 1
    assert len(sent[0]) <= _MAX_BODY_BYTES
    assert b"telemetry.dev.capture.truncated\x12\x02\x10\x01" in sent[0]
    assert "\U0001f916".encode() not in sent[0]
    provider.shutdown()


def _random_value(rng: random.Random, depth: int = 0) -> Any:
    alphabet = 'a"\\\n\x01é東\U0001f916'
    kind = rng.randrange(7 if depth < 3 else 4)
    if kind == 0:
        return "".join(rng.choice(alphabet) for _ in range(rng.randrange(40)))
    if kind == 1:
        return rng.choice([True, False, -(2**63), 2**63 - 1, 0])
    if kind == 2:
        return rng.choice([0.0, -1.5e308, float("nan")])
    if kind == 3:
        return rng.randbytes(rng.randrange(20))
    if kind == 4:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {f"k{index}東": _random_value(rng, depth + 1) for index in range(rng.randrange(4))}


def test_the_size_bound_of_a_record_is_at_least_its_encoded_size() -> None:
    rng = random.Random(149)
    finished = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource({"service.name": "東" * 50, "n": 1}))
    provider.add_span_processor(SimpleSpanProcessor(finished))
    tracer = provider.get_tracer("scope東", "1.0")
    # In each of these records, one part holds 5,000 four-byte characters, whose bound has little
    # room to spare, so a bound that leaves that part out is below the encoded size.
    robots = "\U0001f916" * 5_000
    tracer.start_span("value", attributes={"robots": robots}).end()
    tracer.start_span("ascii", attributes={"ascii": "a" * 20_000}).end()
    tracer.start_span("ascii key", attributes={"a" * 20_000: 1}).end()
    tracer.start_span("key", attributes={robots: 1}).end()
    tracer.start_span("array", attributes={"robots": [robots, "b"]}).end()
    event = tracer.start_span("event")
    event.add_event("e", {"x": robots})
    event.end()
    tracer.start_span(
        "link", links=[trace.Link(trace.SpanContext(1, 1, False), {"l": robots})]
    ).end()
    resource_provider = TracerProvider(resource=Resource({"robots": robots}))
    resource_provider.add_span_processor(SimpleSpanProcessor(finished))
    resource_provider.get_tracer("resource").start_span("resource").end()
    resource_provider.get_tracer("scope", attributes={"robots": robots}).start_span("scope").end()
    for index in range(200):
        attributes = {f"a{key}": _random_value(rng, 2) for key in range(rng.randrange(5))}
        link_context = trace.SpanContext(index + 1, index + 1, False)
        span = tracer.start_span(
            "\U0001f916" * rng.randrange(20),
            attributes={
                key: value
                for key, value in attributes.items()
                if not isinstance(value, bytes | dict)
            },
            links=[trace.Link(link_context, {"l": "東" * rng.randrange(10)})],
        )
        span.add_event("e" + "東" * rng.randrange(10), {"x": "\U0001f916" * rng.randrange(10)})
        span.set_status(trace.Status(trace.StatusCode.ERROR, "東" * rng.randrange(10)))
        span.end()
    logs = InMemoryLogRecordExporter()
    client = telemetry_dev.init(
        api_key="[REDACTED:api-key]",
        log_level="silent",
        disable_atexit=True,
        log_exporter=logs,
        export_mode="immediate",
    )
    for _ in range(200):
        telemetry_dev.log(
            "東" * rng.randrange(10),
            attributes={"body": "\U0001f916" * rng.randrange(10)},
        )
        assert client._logger_provider is not None
        client._logger_provider.get_logger("raw").emit(
            body=_random_value(rng), severity_text="東" * rng.randrange(5)
        )
    telemetry_dev.log("long", attributes={"robots": robots})
    assert client._logger_provider is not None
    raw = client._logger_provider.get_logger("raw")
    for body in (robots, "a" * 20_000, b"\xff" * 20_000, {"map": {robots: [robots]}}):
        raw.emit(body=body)
    telemetry_dev.shutdown()
    # The first client's shutdown stopped its exporter.
    resource_logs = InMemoryLogRecordExporter()
    telemetry_dev.init(
        api_key="td_live_test",
        log_level="silent",
        disable_atexit=True,
        log_exporter=resource_logs,
        export_mode="immediate",
        service_name=robots,
    )
    telemetry_dev.log("resource")
    telemetry_dev.shutdown()

    spans = finished.get_finished_spans()
    records = [*logs.get_finished_logs(), *resource_logs.get_finished_logs()]
    assert len(spans) == 209 and len(records) == 406
    for span in spans:
        bound = _span_bound(span)
        assert bound is not None and bound >= encode_spans([span]).ByteSize()
    for record in records:
        bound = _log_bound(record)
        assert bound is not None and bound >= encode_logs([record]).ByteSize()
    provider.shutdown()


def test_a_batch_that_surely_fits_is_sent_without_encoding_it_to_measure_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measured: list[int] = []

    def counting(records: Any) -> Any:
        measured.append(len(records))
        return encode_spans(records)

    monkeypatch.setattr(telemetry_dev._export, "encode_spans", counting)
    finished = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(finished))
    for name in ("small", "large"):
        provider.get_tracer("test").start_span(name, attributes={"payload": "é" * 5_000_000}).end()
    small, large = finished.get_finished_spans()
    small = _span_with_attributes(small, {"payload": "small"})
    inner = FakeSpanExporter(SpanExportResult.SUCCESS)
    exporter = ReportingSpanExporter(inner, ExportFailures(None))

    assert exporter.export([small] * 64) is SpanExportResult.SUCCESS
    # 5 MB of ASCII text is 5 MB as a bound, so two such spans are sent without measuring.
    ascii_span = _span_with_attributes(small, {"payload": "p" * 5_000_000})
    assert exporter.export([ascii_span, ascii_span]) is SpanExportResult.SUCCESS
    assert measured == []
    # A bound over the limit measures the batch: 10 MB of "é" is 20 MB as a bound.
    assert exporter.export([small, large]) is SpanExportResult.SUCCESS
    assert measured == [2]
    assert inner.export_calls == 3
    # A span the bound cannot read is measured instead of failing its batch.
    unreadable = ReadableSpan("unreadable", trace.SpanContext(1, 1, False), status=None)  # pyright: ignore[reportArgumentType]
    assert exporter.export([unreadable]) is SpanExportResult.SUCCESS
    assert measured == [2, 1]
    provider.shutdown()


@pytest.mark.parametrize("kind", ["span", "log"])
def test_a_split_batch_stops_at_its_first_failed_request(kind: str) -> None:
    errors: list[BaseException] = []
    with otlp_capture_server() as ingest:
        ingest.status = 400
        telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            on_error=errors.append,
        )
        # Two 9 MB records: together they exceed the 16 MiB limit, so the batch splits in two.
        for name in ("first", "second"):
            if kind == "span":
                telemetry_dev.start_span(name, attributes={"payload": "p" * 9_000_000}).end()
            else:
                telemetry_dev.log(name, attributes={"payload": "p" * 9_000_000})
        telemetry_dev.flush()
        telemetry_dev.shutdown()

        assert len(ingest.requests_for("/v1/traces" if kind == "span" else "/v1/logs")) == 1
        label = "trace" if kind == "span" else kind
        failed = f"telemetry.dev {label} ingest failed: 400"
        assert len([error for error in errors if failed in str(error)]) == 1


@pytest.mark.parametrize("kind", ["span", "log"])
def test_a_batch_whose_only_record_is_dropped_does_not_end_a_failure_series(kind: str) -> None:
    errors: list[BaseException] = []
    with otlp_capture_server() as ingest:
        ingest.status = 400
        telemetry_dev.init(
            api_key="[REDACTED:api-key]",
            base_url=ingest.url,
            export_mode="immediate",
            log_level="silent",
            disable_atexit=True,
            on_error=errors.append,
        )

        def record(name: str, attributes: dict[str, Any] | None = None) -> None:
            if kind == "span":
                telemetry_dev.start_span(name, attributes=attributes).end()
            else:
                telemetry_dev.log(name, attributes=attributes)

        record("fails")
        # Nothing in it can be cut, so it is dropped without a request.
        record("dropped", {"payload": ["p" * 17_000_000]})
        record("fails again")
        telemetry_dev.shutdown()

        assert len(ingest.requests_for("/v1/traces" if kind == "span" else "/v1/logs")) == 2
        assert any("exceeds max export size, dropped" in str(error) for error in errors)
        label = "trace" if kind == "span" else kind
        failed = f"telemetry.dev {label} ingest failed: 400"
        assert len([error for error in errors if failed in str(error)]) == 1

    # The processors ignore an export's result, so check that the drop alone does not fail.
    spans = InMemorySpanExporter()
    logs = InMemoryLogRecordExporter()
    telemetry_dev.init(
        api_key="td_live_test",
        export_mode="immediate",
        log_level="silent",
        disable_atexit=True,
        span_exporter=spans,
        log_exporter=logs,
    )
    record("dropped", {"payload": ["p" * 17_000_000]})
    telemetry_dev.shutdown()
    assert len(spans.get_finished_spans() if kind == "span" else logs.get_finished_logs()) == 1
    if kind == "span":
        span_inner = FakeSpanExporter(SpanExportResult.SUCCESS)
        span_exporter = ReportingSpanExporter(span_inner, ExportFailures(None))
        assert span_exporter.export(spans.get_finished_spans()) is SpanExportResult.SUCCESS
        assert span_inner.export_calls == 0
    else:
        log_inner = FakeLogExporter(LogRecordExportResult.SUCCESS)
        log_exporter = ReportingLogExporter(log_inner, ExportFailures(None))
        assert log_exporter.export(logs.get_finished_logs()) is LogRecordExportResult.SUCCESS
        assert log_inner.export_calls == 0


def test_spans_past_max_queue_bytes_are_dropped_and_reported_once_until_the_queue_drains() -> None:
    errors: list[BaseException] = []
    exporter = InMemorySpanExporter()
    processor = TelemetrySpanProcessor(
        exporter,
        # Nothing exports before force_flush(), so every span waits in the queue.
        schedule_delay_millis=1_000_000,
        max_queue_bytes=2_500,
        metrics=False,
        on_error=errors.append,
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("test")

    def end_spans(count: int) -> None:
        for _ in range(count):
            tracer.start_span("tool", attributes={"input": "i" * 1_000}).end()

    # Two spans of 1,000 characters fit in 2,500; the third and later are dropped.
    end_spans(4)
    assert ["span export queue is full" in str(error) for error in errors] == [True]
    processor.force_flush()
    assert len(exporter.get_finished_spans()) == 2

    # The flush freed the queue, so new spans are admitted and a new drop is reported again.
    end_spans(3)
    processor.force_flush()
    assert len(exporter.get_finished_spans()) == 4
    assert len(errors) == 2

    # A span larger than max_queue_bytes still enters an empty queue.
    tracer.start_span("tool", attributes={"input": "i" * 5_000}).end()
    processor.force_flush()
    assert len(exporter.get_finished_spans()) == 5
    assert len(errors) == 2
    provider.shutdown()


class _SampleByName(Sampler):
    def should_sample(
        self, parent_context: Any, trace_id: int, name: str, *args: Any, **kwargs: Any
    ) -> SamplingResult:
        return SamplingResult(
            Decision.RECORD_AND_SAMPLE if name == "sampled" else Decision.RECORD_ONLY
        )

    def get_description(self) -> str:
        return "sample by name"


def test_spans_recorded_without_sampling_take_no_room_in_the_export_queue() -> None:
    errors: list[BaseException] = []
    exporter = InMemorySpanExporter()
    processor = TelemetrySpanProcessor(
        exporter,
        schedule_delay_millis=1_000_000,
        max_queue_size=2,
        max_export_batch_size=2,
        metrics=False,
        on_error=errors.append,
    )
    provider = TracerProvider(sampler=_SampleByName())
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("test")

    # The batch processor drops these itself, so a budget that counted them would never free them.
    for _ in range(3):
        tracer.start_span("recorded").end()
    tracer.start_span("sampled").end()
    processor.force_flush()

    assert [span.name for span in exporter.get_finished_spans()] == ["sampled"]
    assert errors == []
    provider.shutdown()


class _BlockingSpanExporter(InMemorySpanExporter):
    def __init__(self) -> None:
        super().__init__()
        self.exporting = threading.Event()
        self.release = threading.Event()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.exporting.set()
        self.release.wait(10)
        return super().export(spans)


def test_spans_past_max_queue_size_are_dropped_and_reported_without_evicting_queued_spans() -> None:
    errors: list[BaseException] = []
    exporter = _BlockingSpanExporter()
    processor = TelemetrySpanProcessor(
        exporter,
        max_queue_size=2,
        max_export_batch_size=1,
        metrics=False,
        on_error=errors.append,
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("test")

    tracer.start_span("0").end()
    # Span 0 is out of the queue and its export waits, so spans 1 and 2 fill the queue.
    assert exporter.exporting.wait(10)
    for name in ("1", "2", "3"):
        tracer.start_span(name).end()
    assert ["span export queue is full" in str(error) for error in errors] == [True]
    exporter.release.set()
    processor.force_flush()

    # The batch processor's own queue would keep span 3 and evict span 1.
    assert [span.name for span in exporter.get_finished_spans()] == ["0", "1", "2"]
    provider.shutdown()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_starts_with_an_empty_export_queue() -> None:
    errors: list[BaseException] = []
    exporter = InMemorySpanExporter()
    processor = TelemetrySpanProcessor(
        exporter,
        schedule_delay_millis=1_000_000,
        max_queue_bytes=1_000,
        metrics=False,
        on_error=errors.append,
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("test")
    # The parent's queue is full by size when it forks.
    tracer.start_span("parent", attributes={"input": "i" * 1_000}).end()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            # The child's batch processor drops the parent's queue, so the queue has room again.
            tracer.start_span("child", attributes={"input": "i" * 1_000}).end()
            processor.force_flush()
            names = [span.name for span in exporter.get_finished_spans()]
            code = 0 if names == ["child"] and errors == [] else 2
        finally:
            # The child must not return into pytest.
            os._exit(code)
    deadline = time.monotonic() + 10
    while (waited := os.waitpid(pid, os.WNOHANG)) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("The forked process did not end in 10 s")
        time.sleep(0.01)
    assert os.waitstatus_to_exitcode(waited[1]) == 0
    provider.shutdown()


def test_batched_logs_past_the_queue_bound_are_dropped_and_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("telemetry_dev._client.DEFAULT_MAX_QUEUE_BYTES", 2_500)
    errors: list[BaseException] = []
    logs = InMemoryLogRecordExporter()
    telemetry_dev.init(
        api_key="td_live_test",
        log_level="error",
        disable_atexit=True,
        span_exporter=InMemorySpanExporter(),
        log_exporter=logs,
        on_error=errors.append,
    )

    for _ in range(4):
        telemetry_dev.log("l" * 1_000)
    telemetry_dev.flush()

    assert len(logs.get_finished_logs()) == 2
    assert ["log export queue is full" in str(error) for error in errors] == [True]
    telemetry_dev.shutdown()


def _wait_until(condition: Callable[[], bool], seconds: float = 10) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.parametrize("kind", ["span", "log", "metric"])
def test_an_on_error_that_flushes_during_an_export_does_not_hang_and_flushes_after_it(
    kind: str,
) -> None:
    reports: list[BaseException] = []

    def on_error(error: BaseException) -> None:
        # The SDK calls this inside the export, while the batch processor or the metric reader
        # holds its export lock. The span gives the metric reader new data to export, as other
        # threads can at any time. Its trace export fails too, so that a trace export that reaches
        # the ingest does not end the series of failed exports before the deferred flush.
        reports.append(error)
        ingest.path_status["/v1/traces"] = 400
        telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
        telemetry_dev.flush(timeout_s=2)

    with otlp_capture_server() as ingest:
        if kind == "metric":
            ingest.path_status["/v1/metrics"] = 400
        else:
            ingest.status = 400
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            timeout=1.0,
            on_error=on_error,
        )
        if kind == "log":
            telemetry_dev.log("failed export")
        # A chat span records metrics, which only a flush sends before the 60 s interval.
        telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
        if kind != "metric":
            # The batch processor exports on its own, and the flush that on_error asks for runs
            # once that failed export ends.
            assert _wait_until(lambda: len(ingest.requests_for("/v1/metrics")) == 1)
        flushed = threading.Event()

        def flush() -> None:
            telemetry_dev.flush(timeout_s=3)
            flushed.set()

        threading.Thread(target=flush, daemon=True).start()
        assert flushed.wait(10)
        if kind == "metric":
            # The flush that on_error asked for ran: it sends the metrics of the span that
            # on_error ended, which only a flush sends before the 60 s interval.
            assert _wait_until(lambda: len(ingest.requests_for("/v1/metrics")) == 2)
        assert len(reports) == 1
        telemetry_dev.shutdown()


@pytest.mark.parametrize("kind", ["span", "log", "metric"])
def test_an_on_error_that_shuts_down_during_an_export_ends_the_client_without_hanging(
    kind: str,
) -> None:
    reports: list[BaseException] = []

    def on_error(error: BaseException) -> None:
        reports.append(error)
        if kind == "metric":
            # New metric data, which only the shutdown sends. Its trace export fails too, so
            # that it continues the series of failed exports.
            ingest.path_status["/v1/traces"] = 400
            telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
        telemetry_dev.shutdown(timeout_s=2)

    with otlp_capture_server() as ingest:
        # The exporters do not retry a 400. The other signals reach the ingest.
        ingest.path_status[
            {"span": "/v1/traces", "log": "/v1/logs", "metric": "/v1/metrics"}[kind]
        ] = 400
        client = telemetry_dev.init(
            api_key="td_live_test",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            timeout=1.0,
            on_error=on_error,
        )
        telemetry_dev.log("queued log")
        # A chat span records metrics, which only a flush or the shutdown sends before the 60 s
        # interval.
        telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
        if kind == "metric":
            # The flush makes the metric export. It runs on another thread, so that a flush that
            # waits for itself does not stop the test.
            threading.Thread(
                target=telemetry_dev.flush, kwargs={"timeout_s": 3}, daemon=True
            ).start()
        assert _wait_until(lambda: len(reports) == 1)
        assert telemetry_dev.get_client() is None
        # The deferred shutdown runs once the export ends. It sends the queued logs and the
        # metrics, and in the metric row also the metrics of the span that on_error ended.
        metric_requests = 2 if kind == "metric" else 1
        assert _wait_until(lambda: len(ingest.requests_for("/v1/metrics")) == metric_requests)
        assert len(ingest.requests_for("/v1/logs")) == 1
        processor = client.processor
        assert processor is not None
        # A processor that is shut down does not flush.
        assert _wait_until(lambda: processor.force_flush(100) is False)
        assert len(reports) == 1


_EXIT_AFTER_ON_ERROR_SHUTS_DOWN = """
import sys
import threading

import telemetry_dev

reported = threading.Event()


def on_error(error):
    telemetry_dev.shutdown(timeout_s=5)
    reported.set()


telemetry_dev.init(
    api_key="td_test", base_url=sys.argv[1], log_level="silent", timeout=2.0, on_error=on_error
)
telemetry_dev.log("queued log")
# More spans than one batch of 64, so that the batch processor exports at once.
for _ in range(100):
    telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
assert reported.wait(10)
# The main thread returns while the deferred shutdown runs.
"""


def test_a_process_that_exits_after_on_error_shuts_down_sends_the_queued_telemetry_first() -> None:
    with otlp_capture_server() as ingest:
        ingest.path_status["/v1/traces"] = 400
        # Each request takes this long, so the deferred shutdown still runs when the main thread
        # of the process returns.
        ingest.post_delay = 0.3
        result = subprocess.run(
            [sys.executable, "-c", _EXIT_AFTER_ON_ERROR_SHUTS_DOWN, ingest.url],
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr.decode()
        paths = {request.path for request in ingest.requests}
    assert paths == {"/v1/traces", "/v1/logs", "/v1/metrics"}


def test_a_shutdown_from_on_error_runs_at_exit_when_its_thread_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[BaseException] = []
    at_exit: list[Callable[[], object]] = []
    start = threading.Thread.start

    def start_or_fail(self: threading.Thread) -> None:
        if self.name == "telemetry-dev-after-export":
            raise RuntimeError("can't start new thread")
        start(self)

    def on_error(error: BaseException) -> None:
        reports.append(error)
        telemetry_dev.shutdown(timeout_s=2)

    with otlp_capture_server() as ingest:
        ingest.path_status["/v1/traces"] = 400
        telemetry_dev.init(
            api_key="td_test",
            base_url=ingest.url,
            log_level="silent",
            disable_atexit=True,
            timeout=1.0,
            on_error=on_error,
        )
        monkeypatch.setattr(threading.Thread, "start", start_or_fail)
        monkeypatch.setattr(atexit, "register", at_exit.append)
        telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
        assert _wait_until(lambda: len(at_exit) == 1)
        assert telemetry_dev.get_client() is None
        # Only the shutdown sends the metrics, and it waits for the exit.
        assert ingest.requests_for("/v1/metrics") == []
        at_exit[0]()
        assert len(ingest.requests_for("/v1/metrics")) == 1
        assert len(reports) == 1


@pytest.mark.parametrize(("shutdown", "daemon"), [(True, False), (False, True)])
def test_only_a_deferred_shutdown_holds_the_process_open(shutdown: bool, daemon: bool) -> None:
    # A flush can wait for a whole queue in an outage, so the process exit must not wait for it;
    # the shutdown at exit sends what is left.
    ran_on: list[bool] = []
    done = threading.Event()

    def export() -> None:
        with exporting():
            after_export(
                object(),
                lambda: (ran_on.append(threading.current_thread().daemon), done.set()),
                shutdown=shutdown,
            )

    # Export threads of OpenTelemetry are daemons, and a new thread inherits that.
    exporter = threading.Thread(target=export, daemon=True)
    exporter.start()
    exporter.join(10)

    assert done.wait(10)
    assert ran_on == [daemon]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.parametrize("hooks", [True, False], ids=["hooks", "no hooks"])
def test_a_forked_process_runs_the_work_that_its_parent_has_pending(hooks: bool) -> None:
    key = object()
    release = threading.Event()
    with exporting():
        assert after_export(key, lambda: release.wait(10))
    ran = threading.Event()
    pid = os.fork() if hooks else _fork_without_hooks()
    if pid == 0:
        code = 1
        try:
            # The child has the key of the parent, but not its thread.
            with exporting():
                after_export(key, ran.set)
            code = 0 if ran.wait(5) else 2
        finally:
            # The child must not return into pytest.
            os._exit(code)
    release.set()
    # A fork hook that deadlocks the child fails the test instead of hanging the suite.
    deadline = time.monotonic() + 10
    while (waited := os.waitpid(pid, os.WNOHANG)) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("The forked process did not end in 10 s")
        time.sleep(0.01)
    assert os.waitstatus_to_exitcode(waited[1]) == 0


def _fork_without_hooks() -> int:
    """fork() of the C library, as C code that forks calls it: no os.register_at_fork hook runs.
    PyDLL keeps the GIL across the call, so the child has it."""
    return ctypes.PyDLL(None).fork()


_SDK_LOCKS = (
    "client",
    "export queue budget",
    "export failures",
    "after export",
    "output chunk states",
    "output chunk aggregation",
    "custom reader report",
    "stream budget",
)


def _sdk_lock(name: str) -> tuple[Callable[[], Any], Callable[[], object]]:
    """A lock that a thread can hold at a fork: how to get it, and a call that takes it."""
    if name == "client":
        return client_module._lock, lambda: telemetry_dev.init(enabled=False)
    if name == "export queue budget":
        budget = ExportQueueBudget(10, 1_000, "span", None)
        return budget._lock, lambda: budget.release([])
    if name == "export failures":
        failures = ExportFailures(None)
        return failures._lock, failures.clear
    if name == "after export":
        return export_module._pending_lock, _after_export_in_an_export
    if name == "output chunk states":
        return spans_module._OUTPUT_CHUNK_STATES_LOCK, lambda: output_chunk_aggregate(
            NonRecordingSpan(INVALID_SPAN_CONTEXT)
        )
    if name == "output chunk aggregation":
        aggregation = OutputChunkAggregation()
        return aggregation._lock, aggregation.drain_points
    if name == "prompt cache":
        return prompts_module._cache_lock, lambda: _take(prompts_module._cache_lock())
    if name == "stream budget":
        return stream_budget._lock, _reserve_in_a_stream
    assert name == "custom reader report"
    recorder = MetricsRecorder(MeterProvider().get_meter("test"))
    lock = recorder._custom_reader_limitation_lock
    return lock, lambda: _take(lock())


def _after_export_in_an_export() -> None:
    with exporting():
        after_export(object(), lambda: None)


def _reserve_in_a_stream() -> None:
    budget = CaptureBudget.for_stream()
    assert budget.reserve_bytes(1)
    budget.release()


def _take(lock: Any) -> None:
    with lock:
        pass


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.parametrize(
    ("name", "hooks"),
    [
        pytest.param(name, hooks, id=f"{name}, {'hooks' if hooks else 'no hooks'}")
        for name in _SDK_LOCKS
        for hooks in (True, False)
    ]
    # With hooks, the fork waits for the thread that holds the lock of the prompt cache.
    + [pytest.param("prompt cache", False, id="prompt cache, no hooks")],
)
def test_a_forked_child_does_not_wait_for_a_lock_that_a_thread_of_the_parent_held(
    name: str, hooks: bool
) -> None:
    lock_of, take = _sdk_lock(name)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with lock_of():
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(10)
        pid = os.fork() if hooks else _fork_without_hooks()
        if pid == 0:
            code = 1
            try:
                # The child has the lock as the holder left it, but not the holder.
                take()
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
    ("owner", "call"),
    [("byo", "flush"), ("byo", "shutdown"), ("global", "flush"), ("global", "shutdown")],
)
def test_an_on_error_that_flushes_or_shuts_down_a_tracer_provider_during_an_export_does_not_hang(
    owner: str, call: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports: list[BaseException] = []
    raised: list[BaseException] = []
    byo_provider = TracerProvider(shutdown_on_exit=False)

    def end_chat_span() -> None:
        if owner == "global":
            telemetry_dev.start_span("chat", type="generation", model="m", provider="p").end()
        else:
            span = byo_provider.get_tracer("user-app").start_span("chat")
            span.set_attribute("gen_ai.operation.name", "chat")
            span.end()

    def on_error(error: BaseException) -> None:
        reports.append(error)
        # The span gives the deferred call new data to send. Its trace export fails too, so that
        # it continues the series of failed exports.
        ingest.path_status["/v1/traces"] = 400
        end_chat_span()
        try:
            provider = trace.get_tracer_provider() if owner == "global" else byo_provider
            assert isinstance(provider, TracerProvider)
            if call == "flush":
                provider.force_flush(2_000)
            else:
                provider.shutdown()
        except BaseException as exc:
            raised.append(exc)

    with otlp_capture_server() as ingest:
        if owner == "byo":
            # The meter provider of the processor waits for the metric reader, which holds its
            # lock during a metric export, so only the guard of the processor itself can defer
            # the call.
            ingest.path_status["/v1/metrics"] = 400
        else:
            ingest.status = 400
        stamping = None
        if owner == "global":
            monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
            monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
            stamping = telemetry_dev.init(
                api_key="td_test",
                base_url=ingest.url,
                register_global=True,
                log_level="silent",
                disable_atexit=True,
                timeout=1.0,
                on_error=on_error,
            ).processor
        else:
            byo_provider.add_span_processor(
                TelemetrySpanProcessor(
                    api_key="td_test",
                    base_url=ingest.url,
                    metrics=True,
                    on_error=on_error,
                )
            )
        provider = trace.get_tracer_provider() if owner == "global" else byo_provider
        assert isinstance(provider, TracerProvider)
        end_chat_span()
        flushed = threading.Event()

        def flush() -> None:
            # In the byo rows, this flush makes the metric export.
            provider.force_flush(3_000)
            flushed.set()

        threading.Thread(target=flush, daemon=True).start()
        assert flushed.wait(10)
        assert len(reports) == 1
        assert raised == []
        if call == "shutdown":
            # The deferred shutdown ran once the export ended.
            if stamping is not None:
                assert _wait_until(lambda: stamping.force_flush(100) is False)
            else:
                # It sends the metrics of the span that on_error ended.
                assert _wait_until(lambda: len(ingest.requests_for("/v1/metrics")) == 2)
        assert len(reports) == 1
        provider.shutdown()
