from __future__ import annotations

import atexit
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

from opentelemetry import trace
from opentelemetry._logs import Logger as OtelLogger
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk._logs import LoggerProvider, LogRecordProcessor
from opentelemetry.sdk._logs.export import (
    BatchLogRecordProcessor,
    LogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.sampling import Sampler
from opentelemetry.trace import Tracer

from ._capture import DEFAULT_MAX_STREAM_BYTES
from ._capture_policy import CapturePolicy, capture_probe
from ._config import (
    SDK_VERSION,
    LogLevelOption,
    ResolvedConfig,
    SessionMode,
    configure_logger,
    logger,
    report_error,
    resolve_config,
    warn_missing_api_key,
)
from ._context import SessionSampler
from ._export import (
    DEFAULT_MAX_QUEUE_BYTES,
    ExportFailures,
    ExportQueueBudget,
    NoOpSpanExporter,
    ObservedExporter,
    ReportingLogExporter,
    ReportingSpanExporter,
    after_export,
    keeping_context,
    otlp_session,
    resolve_byte_bound,
    shutdown_within,
)
from ._metrics import (
    GuardedOTLPMetricExporter,
    MetricsRecorder,
    OutputChunkAggregation,
    sdk_meter_provider,
)
from ._process_lock import ProcessLock
from ._processor import ExportMode, StampingSpanProcessor
from ._semconv import SCOPE_NAME
from ._serialize import Mask, serialize_content

_lock = ProcessLock(threading.RLock)
_client: Client | None = None
# What flush() says once the last client was shut down: its disabled reason, or shut_down, as
# the client that TS keeps after its shutdown says.
_shut_down_reason: DisabledReason | None = None

DisabledReason = Literal[
    "not_initialized", "disabled", "no_api_key", "invalid_options", "shut_down"
]
"""Why a client sends nothing: ``not_initialized`` (init() was not called), ``disabled``
(``enabled=False``), ``no_api_key``, ``invalid_options`` (init() reported them through
on_error), or ``shut_down``."""


@dataclass(frozen=True)
class FlushResult:
    """Whether telemetry reaches telemetry.dev, as known when a flush returns.

    ``reason`` is a DisabledReason, or ``export_failed`` with ``error``: the last failed export
    since an export last reached the ingest, such as an IngestError with the status and the reason
    of a refusal. A flush that sends nothing new keeps that state.
    """

    ok: bool
    reason: DisabledReason | Literal["export_failed"] | None = None
    error: BaseException | None = None


def _default_scope_filter(span: ReadableSpan) -> bool:
    scope = span.instrumentation_scope
    return scope is not None and scope.name == SCOPE_NAME


_LOG_MAX_QUEUE_SIZE = 2048


def _log_max_queue_size() -> int:
    """The queue size that BatchLogRecordProcessor uses by default, passed to it explicitly
    because the budget must use the same count."""
    try:
        return int(os.environ.get("OTEL_BLRP_MAX_QUEUE_SIZE", _LOG_MAX_QUEUE_SIZE))
    except ValueError:
        return _LOG_MAX_QUEUE_SIZE


class _BoundedLogRecordProcessor(LogRecordProcessor):
    def __init__(self, inner: LogRecordProcessor, budget: ExportQueueBudget) -> None:
        self._inner = inner
        self._budget = budget

    def on_emit(self, log_record: Any) -> None:
        if self._budget.admit(log_record):
            self._inner.on_emit(log_record)

    def shutdown(self, timeout_millis: float | None = None, **_kwargs: Any) -> None:
        shutdown_within(self._inner, timeout_millis)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _bounded_log_processor(
    exporter: LogRecordExporter, on_error: Callable[[BaseException], None] | None
) -> LogRecordProcessor:
    max_queue_size = _log_max_queue_size()
    budget = ExportQueueBudget(max_queue_size, DEFAULT_MAX_QUEUE_BYTES, "log", on_error)
    return _BoundedLogRecordProcessor(
        BatchLogRecordProcessor(budget.releasing(exporter), max_queue_size=max_queue_size),
        budget,
    )


class Client:
    """Holds the telemetry pipelines for one init() call. Obtain via telemetry_dev.init()."""

    def __init__(
        self,
        *,
        config: ResolvedConfig,
        enabled: bool,
        session_mode: SessionMode = "explicit",
        register_global: bool = False,
        export_mode: ExportMode = "batched",
        capture_input: bool = True,
        capture_output: bool = True,
        mask: Mask | None = None,
        max_attribute_length: int = sys.maxsize,
        max_stream_bytes: float | None = DEFAULT_MAX_STREAM_BYTES,
        span_filter: Callable[[ReadableSpan], bool] | None = None,
        sampler: Sampler | None = None,
        on_error: Callable[[BaseException], None] | None = None,
        disable_atexit: bool = False,
        timeout: float = 10.0,
        span_exporter: SpanExporter | None = None,
        log_exporter: LogRecordExporter | None = None,
        metric_reader: MetricReader | None = None,
    ) -> None:
        self.enabled = enabled
        self.config = config
        self.capture_input = capture_input
        self.capture_output = capture_output
        self.mask = mask
        self.max_attribute_length = max_attribute_length
        self.on_error = on_error
        self._process_session_id: str | None = (
            str(uuid.uuid4()) if enabled and session_mode == "process" else None
        )
        self._shutdown = False
        self._atexit_registered = False
        self.disabled_reason: DisabledReason | None = None if enabled else "disabled"

        self.processor: StampingSpanProcessor | None = None
        self.tracer: Tracer | None = None
        self.otel_logger: OtelLogger | None = None
        self._tracer_provider: TracerProvider | None = None
        self._logger_provider: LoggerProvider | None = None
        self._meter_provider: MeterProvider | None = None
        self._output_chunks: OutputChunkAggregation | None = None
        self.export_failures: ExportFailures = ExportFailures(on_error)
        # The last failed export of an exporter override since the previous flush or shutdown,
        # which takes it.
        self._override_lock = ProcessLock(threading.Lock)
        self._override_failure: BaseException | None = None

        if not enabled:
            return

        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "X-Telemetry-Dev-SDK": "telemetry-dev",
        }
        resource = Resource.create(
            {
                "service.name": config.service_name,
                "deployment.environment.name": config.environment,
            }
        )

        # The funnel keeps capped content (marker included) within max_attribute_length, so
        # the backstop can use the same cap for raw attributes set outside the funnel. A zero
        # cap only drops content; as a backstop it would blank every string attribute.
        backstop_length = max_attribute_length or SpanLimits.UNSET
        self._tracer_provider = TracerProvider(
            resource=resource,
            sampler=sampler,
            shutdown_on_exit=False,
            span_limits=SpanLimits(
                max_attribute_length=backstop_length,
                max_span_attribute_length=backstop_length,
            ),
        )
        self._tracer_provider.sampler = SessionSampler(self._tracer_provider.sampler)
        failures = self.export_failures

        # Without an api key (enabled via a test seam), never construct real network
        # exporters — they would POST to the ingest with a bogus Authorization header.
        if metric_reader is None and config.api_key is not None:
            self._output_chunks = OutputChunkAggregation()
            metric_exporter = GuardedOTLPMetricExporter(
                endpoint=f"{config.base_url}/v1/metrics",
                headers=headers,
                compression=Compression.Gzip,
                timeout=timeout,
                preferred_temporality={Histogram: AggregationTemporality.DELTA},
                failures=failures,
            )
            metric_exporter.output_chunks = self._output_chunks
            metric_reader = PeriodicExportingMetricReader(
                metric_exporter, export_interval_millis=60_000
            )
        metrics_recorder: MetricsRecorder | None = None
        if metric_reader is not None:
            self._meter_provider = sdk_meter_provider(metric_reader, resource)
            meter = self._meter_provider.get_meter(SCOPE_NAME, SDK_VERSION)
            metrics_recorder = MetricsRecorder(
                meter, on_error=on_error, output_chunks=self._output_chunks
            )

        # One capture answer for the span and log exporters, so that one probe serves both.
        capture = CapturePolicy()
        if span_exporter is None and config.api_key is None:
            span_exporter = NoOpSpanExporter()
        elif span_exporter is None:
            endpoint = f"{config.base_url}/v1/traces"
            session = otlp_session(capture)
            span_exporter = ReportingSpanExporter(
                OTLPSpanExporter(
                    endpoint=endpoint,
                    headers=headers,
                    compression=Compression.Gzip,
                    timeout=timeout,
                    session=session,
                ),
                failures,
                on_error,
                capture=capture,
                probe=capture_probe(capture, session, endpoint, headers, timeout, "resourceSpans"),
            )
        else:
            # ObservedExporter wraps both kinds of exporter, so it subclasses neither base; it has
            # the export, force_flush, and shutdown that the processors call.
            span_exporter = cast(
                SpanExporter, ObservedExporter(span_exporter, "trace", self._override_failed)
            )
        if span_filter is None and register_global:
            span_filter = _default_scope_filter
        self.processor = StampingSpanProcessor(
            span_exporter,
            export_mode=export_mode,
            max_stream_bytes=max_stream_bytes,
            span_filter=span_filter,
            metrics_recorder=metrics_recorder,
            on_error=on_error,
        )
        self._tracer_provider.add_span_processor(self.processor)
        self.tracer = self._tracer_provider.get_tracer(SCOPE_NAME, SDK_VERSION)

        if log_exporter is None and config.api_key is not None:
            endpoint = f"{config.base_url}/v1/logs"
            session = otlp_session(capture)
            log_exporter = ReportingLogExporter(
                OTLPLogExporter(
                    endpoint=endpoint,
                    headers=headers,
                    compression=Compression.Gzip,
                    timeout=timeout,
                    session=session,
                ),
                failures,
                on_error,
                capture=capture,
                probe=capture_probe(capture, session, endpoint, headers, timeout, "resourceLogs"),
            )
        elif log_exporter is not None:
            log_exporter = cast(
                LogRecordExporter, ObservedExporter(log_exporter, "log", self._override_failed)
            )
        if log_exporter is not None:
            self._logger_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
            if export_mode == "immediate":
                self._logger_provider.add_log_record_processor(
                    SimpleLogRecordProcessor(log_exporter)
                )
            else:
                self._logger_provider.add_log_record_processor(
                    _bounded_log_processor(log_exporter, on_error)
                )
            self.otel_logger = self._logger_provider.get_logger(SCOPE_NAME, SDK_VERSION)

        if register_global:
            try:
                trace.set_tracer_provider(self._tracer_provider)
            except BaseException as exc:
                self.report("failed to register global tracer provider", exc)

        if not disable_atexit:
            atexit.register(self.shutdown)
            self._atexit_registered = True

    def report(self, message: str, exc: BaseException) -> None:
        report_error(self.on_error, message, exc)

    def _override_failed(self, exc: BaseException) -> None:
        with self._override_lock():
            self._override_failure = exc

    def _take_override_failure(self) -> BaseException | None:
        with self._override_lock():
            exc, self._override_failure = self._override_failure, None
        return exc

    def serialize(self, value: Any, key: str, *, keep_end: bool = False) -> str | None:
        return serialize_content(
            value,
            key=key,
            mask=self.mask,
            max_len=self.max_attribute_length,
            on_error=self.on_error,
            keep_end=keep_end,
        )

    @keeping_context()
    def flush(self, timeout_s: float = 10.0) -> FlushResult:
        """Export pending data and return whether telemetry reaches telemetry.dev. A flush that
        on_error calls during an export runs later on a new thread, and returns the state before
        it."""
        if self.disabled_reason is not None:
            return FlushResult(ok=False, reason=self.disabled_reason)
        if self._shutdown:
            return FlushResult(ok=False, reason="shut_down")
        flush_error: BaseException | None = None
        failures = self.export_failures
        failed_since = None
        if not after_export((self, "flush"), lambda: self.flush(timeout_s)):
            failed_since = failures.since()
            # One deadline for the three providers, each of which takes its own timeout.
            deadline = time.monotonic() + timeout_s
            meter = self._meter_provider
            flushes: list[Callable[[int], bool]] = [
                provider.force_flush
                for provider in (self._tracer_provider, self._logger_provider)
                if provider is not None
            ]
            if meter is not None:
                flushes.append(lambda millis: meter.force_flush(timeout_millis=millis))
            try:
                for force_flush in flushes:
                    remaining_millis = int((deadline - time.monotonic()) * 1000)
                    # A provider returns False when its exports outlast the timeout.
                    if remaining_millis <= 0 or not force_flush(remaining_millis):
                        flush_error = TimeoutError(
                            f"telemetry.dev flush did not finish in {timeout_s:g}s; data may "
                            "still be pending"
                        )
                        break
            except Exception as exc:
                self.report("flush failed", exc)
                flush_error = exc
        # A failed export of an exporter override fails this flush only: no export of it says
        # when exports reach the ingest again.
        failed_override = self._take_override_failure()
        if failed_override is not None:
            self.report("exporter override failed", failed_override)
        failure = (
            flush_error or (failed_since and failed_since()) or failed_override or failures.failure
        )
        if failure is not None:
            return FlushResult(ok=False, reason="export_failed", error=failure)
        return FlushResult(ok=True)

    def shutdown(self, timeout_s: float = 10.0) -> None:
        global _client, _shut_down_reason
        with _lock():
            if self._shutdown:
                return
            self._shutdown = True
            if _client is self:
                # The reason first: flush() reads both without the lock.
                _shut_down_reason = self.disabled_reason or "shut_down"
                _client = None
        if self._atexit_registered:
            try:
                atexit.unregister(self.shutdown)
            except BaseException:
                pass
        if not after_export(
            (self, "shutdown"), lambda: self._shut_down_providers(timeout_s), shutdown=True
        ):
            self._shut_down_providers(timeout_s)

    def _shut_down_providers(self, timeout_s: float) -> None:
        meter = self._meter_provider
        shutdowns: list[Callable[[], None]] = [
            provider.shutdown
            for provider in (self._tracer_provider, self._logger_provider)
            if provider is not None
        ]
        if meter is not None:
            shutdowns.append(lambda: meter.shutdown(timeout_millis=int(timeout_s * 1000)))
        for shut_down in shutdowns:
            try:
                shut_down()
            except Exception as exc:
                self.report("shutdown failed", exc)
        failed_override = self._take_override_failure()
        if failed_override is not None:
            self.report("exporter override failed", failed_override)


def init(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    environment: str | None = None,
    service_name: str | None = None,
    enabled: bool = True,
    session_mode: SessionMode = "explicit",
    register_global: bool = False,
    export_mode: ExportMode = "batched",
    log_level: LogLevelOption = "warn",
    capture_input: bool = True,
    capture_output: bool = True,
    mask: Mask | None = None,
    max_attribute_length: int | None = None,
    max_stream_bytes: float | None = DEFAULT_MAX_STREAM_BYTES,
    span_filter: Callable[[ReadableSpan], bool] | None = None,
    sampler: Sampler | None = None,
    on_error: Callable[[BaseException], None] | None = None,
    disable_atexit: bool = False,
    timeout: float = 10.0,
    span_exporter: SpanExporter | None = None,
    log_exporter: LogRecordExporter | None = None,
    metric_reader: MetricReader | None = None,
) -> Client:
    """Initialize the telemetry.dev SDK. Fail-open: a missing API key yields a no-op client and
    one warning per process (``enabled=False`` turns telemetry off without it); internal errors
    are routed to on_error and the 'telemetry_dev' logger, never raised."""
    global _client
    configure_logger(log_level)
    config = resolve_config(
        api_key=api_key,
        base_url=base_url,
        environment=environment,
        service_name=service_name,
    )
    has_seam = span_exporter is not None or log_exporter is not None or metric_reader is not None
    effective_enabled = enabled and (has_seam or config.api_key is not None)
    try:
        if session_mode not in ("explicit", "process"):
            raise ValueError(f"invalid session_mode: {session_mode!r}")
        raw_max_attribute_length: Any = max_attribute_length
        if raw_max_attribute_length is None:
            raw_max_attribute_length = sys.maxsize
        elif (
            isinstance(raw_max_attribute_length, bool)
            or not isinstance(raw_max_attribute_length, int)
            or raw_max_attribute_length < 0
        ):
            raise ValueError("max_attribute_length must be None or a non-negative integer")
        max_stream_bytes = resolve_byte_bound(
            "max_stream_bytes", max_stream_bytes, DEFAULT_MAX_STREAM_BYTES
        )
        client = Client(
            config=config,
            enabled=effective_enabled,
            session_mode=session_mode,
            register_global=register_global,
            export_mode=export_mode,
            capture_input=capture_input,
            capture_output=capture_output,
            mask=mask,
            max_attribute_length=raw_max_attribute_length,
            max_stream_bytes=max_stream_bytes,
            span_filter=span_filter,
            sampler=sampler,
            on_error=on_error,
            disable_atexit=disable_atexit,
            timeout=timeout,
            span_exporter=span_exporter,
            log_exporter=log_exporter,
            metric_reader=metric_reader,
        )
    except BaseException as exc:
        report_error(on_error, "init failed; telemetry disabled", exc)
        client = Client(config=config, enabled=False)
        client.disabled_reason = "invalid_options"
    else:
        if enabled and not effective_enabled:
            warn_missing_api_key()
            client.disabled_reason = "no_api_key"

    global _shut_down_reason
    with _lock():
        previous = _client
        _client = client
        _shut_down_reason = None
    if previous is not None:
        logger.warning("telemetry-dev: init() called again; replacing the previous client")
        try:
            previous.shutdown()
        except Exception as exc:
            report_error(on_error, "failed to shut down the previous client", exc)
    return client


def get_client() -> Client | None:
    return _client


def flush(timeout_s: float = 10.0) -> FlushResult:
    """Force-flush pending traces, logs, and metrics (serverless-friendly), and return whether
    telemetry reaches telemetry.dev. It raises only an interrupt, such as Ctrl-C, not a failure."""
    client = _client
    if client is None:
        return FlushResult(ok=False, reason=_shut_down_reason or "not_initialized")
    return client.flush(timeout_s)


def shutdown(timeout_s: float = 10.0) -> None:
    """Flush and tear down the SDK; resets the singleton to uninitialized."""
    client = _client
    if client is not None:
        client.shutdown(timeout_s)
