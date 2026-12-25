from __future__ import annotations

import atexit
import copy
import inspect
import json
import logging
import math
import os
import threading
import time
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Any, TypeVar, cast

import requests
from opentelemetry import context as otel_context
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk._logs.export import LogRecordExporter, LogRecordExportResult
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from ._capture_policy import (
    CapturePolicy,
    attributes_without_content,
    copy_span,
    span_without_content,
)
from ._config import logger, report_error
from ._process_lock import ProcessLock
from ._serialize import TRUNCATION_MARKER, truncate, utf16_length

# The largest OTLP request the exporters send. The ingest rejects a body over 16 MiB after gzip
# decoding; keep this equal to DECOMPRESSED_BODY_LIMIT in the ingest. A record that alone is
# larger has its longest values cut at export, so provider integrations keep at most this much
# of one value or stream.
MAX_RECORD_BYTES = 16 * 1024 * 1024
_CAPTURE_TRUNCATED = "telemetry.dev.capture.truncated"

_Record = TypeVar("_Record")
_Result = TypeVar("_Result")


# The key of a log record's body among the values that _fit_values may cut.
_BODY: Any = object()


def _fit_values(
    attributes: Mapping[str, Any],
    size: Callable[[dict[str, Any], Any], int],
    body: Any = None,
) -> tuple[dict[str, Any], Any] | None:
    """Cut the longest string values of a record that alone serializes over the body limit.

    The values are the attributes and, for a log record, its body. Adds the truncation flag to
    the attributes. Returns the fitted attributes and body, or None when no string value is left
    to cut.
    """
    values: dict[Any, Any] = {**attributes, _CAPTURE_TRUNCATED: True, _BODY: body}
    lengths = {key: utf16_length(value) for key, value in values.items() if isinstance(value, str)}
    while True:
        fitted = {key: value for key, value in values.items() if key is not _BODY}
        excess_bytes = size(fitted, values[_BODY]) - MAX_RECORD_BYTES
        if excess_bytes <= 0:
            return fitted, values[_BODY]
        # Cut the excess from the longest values before the next serialization, since each
        # serialization of a record this large is costly. Each UTF-16 unit takes at least one
        # UTF-8 byte, so removing excess_bytes units removes at least the excess. Multi-byte text
        # removes more, so when no value is left to cut, the next serialization decides.
        cut_any = False
        while excess_bytes > 0:
            longest_key = max(lengths, key=lengths.__getitem__, default=None)
            if longest_key is None or lengths[longest_key] <= len(TRUNCATION_MARKER):
                break
            cut = min(excess_bytes, lengths[longest_key] - len(TRUNCATION_MARKER))
            values[longest_key] = truncate(values[longest_key], lengths[longest_key] - cut)
            lengths[longest_key] = utf16_length(values[longest_key])
            excess_bytes -= cut
            cut_any = True
        if not cut_any:
            return None


def _span_with_attributes(span: ReadableSpan, attributes: Mapping[str, Any]) -> ReadableSpan:
    return copy_span(span, attributes)


def _fit_span(span: ReadableSpan) -> ReadableSpan | None:
    fitted = _fit_values(
        span.attributes or {},
        lambda attributes, _: encode_spans([_span_with_attributes(span, attributes)]).ByteSize(),
    )
    return None if fitted is None else _span_with_attributes(span, fitted[0])


def _log_with_values(item: Any, attributes: Mapping[str, Any], body: Any) -> Any:
    # Copies keep the caller's record intact. The record type differs across OpenTelemetry
    # releases (LogData, then a frozen ReadableLogRecord), and both hold log_record.
    log_record = copy.copy(item.log_record)
    # A BoundedAttributes, as OpenTelemetry's records hold, keeps the count of attributes that
    # the record dropped at its limits, which is read only from one.
    previous = item.log_record.attributes
    kept = BoundedAttributes(attributes=attributes, immutable=False, extended_attributes=True)
    kept.dropped = previous.dropped if isinstance(previous, BoundedAttributes) else 0
    log_record.attributes = kept
    log_record.body = body
    fitted = copy.copy(item)
    object.__setattr__(fitted, "log_record", log_record)
    return fitted


def _log_without_content(item: Any) -> Any:
    attributes = attributes_without_content(item.log_record.attributes or {})
    return item if attributes is None else _log_with_values(item, attributes, item.log_record.body)


def _record_resource(item: Any) -> Any:
    """The resource of a span or log record. A log record of OpenTelemetry before the frozen
    ReadableLogRecord holds it in log_record."""
    resource = getattr(item, "resource", None)
    if resource is None:
        resource = getattr(getattr(item, "log_record", None), "resource", None)
    return resource


def _follow_capture(
    records: list[Any],
    capture: CapturePolicy | None,
    probe: Callable[[Any], None] | None,
    without_content: Callable[[Any], Any],
) -> list[Any]:
    """The records to export: as recorded, or without content while the project's capture
    answer is off or unknown. Runs outside ``exporting()``, so that the probe's response does not
    count as the export's."""
    if capture is None or probe is None or not records:
        return records
    if capture.allows(lambda: probe(_record_resource(records[0]))):
        return records
    return [without_content(record) for record in records]


def _fit_log(item: Any) -> Any:
    fitted = _fit_values(
        item.log_record.attributes or {},
        lambda attributes, body: encode_logs([_log_with_values(item, attributes, body)]).ByteSize(),
        item.log_record.body,
    )
    return None if fitted is None else _log_with_values(item, *fitted)


# Upper bounds of the protobuf size of OTLP fields, without encoding them. Python counts code
# points, and each takes at most 4 UTF-8 bytes, or 1 in an ASCII string. Each field or message
# also takes a tag and a length of at most 2 and 5 bytes, and a number at most 10; the constants
# round those up.
_FIELD_BOUND = 16
_RECORD_BOUND = 256
_EVENT_BOUND = 64
_LINK_BOUND = 128
_MAX_BOUND_DEPTH = 32


def _text_bound(text: str | None) -> int:
    text = text or ""
    return _FIELD_BOUND + (len(text) if text.isascii() else 4 * len(text))


def _value_bound(value: object, depth: int = 0) -> int | None:
    """At least the encoded size of ``value`` as an OTLP AnyValue, or None for a value that the
    encoder may treat in a way this does not cover."""
    if depth > _MAX_BOUND_DEPTH:
        return None
    if value is None or isinstance(value, bool | int | float):
        return _FIELD_BOUND
    if isinstance(value, str):
        return _text_bound(value)
    if isinstance(value, bytes):
        return _FIELD_BOUND + len(value)
    total = _FIELD_BOUND
    # Sequence first, as the encoder tests them.
    if isinstance(value, Sequence):
        for item in cast("Sequence[object]", value):
            item_bound = _value_bound(item, depth + 1)
            if item_bound is None:
                return None
            total += _FIELD_BOUND + item_bound
        return total
    if isinstance(value, Mapping):
        for key, item in cast("Mapping[object, object]", value).items():
            item_bound = _value_bound(item, depth + 1)
            if not isinstance(key, str) or item_bound is None:
                return None
            total += _FIELD_BOUND + _text_bound(key) + item_bound
        return total
    return None


def _sum_bounds(bounds: Sequence[int | None]) -> int | None:
    return None if None in bounds else sum(cast("Sequence[int]", bounds))


def _origin_bound(resource: Any, scope: Any) -> int | None:
    """The resource and scope of a record. The encoder writes each once per group of records;
    counting them for each record keeps this an upper bound."""
    if scope is None:
        scope_bound: int | None = _FIELD_BOUND
    else:
        scope_bound = _sum_bounds(
            [
                _FIELD_BOUND,
                _text_bound(scope.name),
                _text_bound(scope.version),
                _text_bound(getattr(scope, "schema_url", None)),
                _value_bound(dict(getattr(scope, "attributes", None) or {})),
            ]
        )
    return _sum_bounds(
        [
            scope_bound,
            _value_bound(dict(resource.attributes)),
            _text_bound(getattr(resource, "schema_url", None)),
        ]
    )


def _span_bound(span: ReadableSpan) -> int | None:
    bounds: list[int | None] = [
        _RECORD_BOUND,
        _text_bound(span.name),
        _text_bound(span.context.trace_state.to_header() if span.context else None),
        _text_bound(span.status.description),
        _value_bound(dict(span.attributes or {})),
        _origin_bound(span.resource, span.instrumentation_scope),
    ]
    for event in span.events:
        bounds += [
            _EVENT_BOUND,
            _text_bound(event.name),
            _value_bound(dict(event.attributes or {})),
        ]
    for link in span.links:
        bounds += [
            _LINK_BOUND,
            _text_bound(link.context.trace_state.to_header()),
            _value_bound(dict(link.attributes or {})),
        ]
    return _sum_bounds(bounds)


def _log_bound(item: Any) -> int | None:
    record = item.log_record
    return _sum_bounds(
        [
            _RECORD_BOUND,
            _text_bound(record.severity_text),
            _text_bound(getattr(record, "event_name", None)),
            _value_bound(record.body),
            _value_bound(dict(record.attributes or {})),
            _origin_bound(item.resource, getattr(item, "instrumentation_scope", None)),
        ]
    )


def _fits_by_bound(records: Sequence[_Record], bound: Callable[[_Record], int | None]) -> bool:
    """Whether the records surely fit in one request, which spares an encode to measure them."""
    total = 0
    for record in records:
        try:
            record_bound = bound(record)
        except Exception:
            # The bound only spares an encode, so a record it cannot read is measured instead.
            return False
        if record_bound is None:
            return False
        total += record_bound
        if total > MAX_RECORD_BYTES:
            return False
    return True


class _Dropped(Enum):
    DROPPED = "dropped"


def _send_within_limit(
    records: Sequence[_Record],
    *,
    bound: Callable[[_Record], int | None],
    size: Callable[[Sequence[_Record]], int],
    fit: Callable[[_Record], _Record | None],
    send: Callable[[Sequence[_Record]], _Result],
    failure: _Result,
    label: str,
    on_error: Callable[[BaseException], None] | None,
) -> _Result | _Dropped:
    """Send records in requests of at most MAX_RECORD_BYTES, like the TypeScript exporter.

    Stops at the first failed request. Returns DROPPED when no request was sent because every
    record was dropped: that is not a failure, but nothing reached the ingest either.
    """
    if not records or _fits_by_bound(records, bound) or size(records) <= MAX_RECORD_BYTES:
        return send(records)
    if len(records) > 1:
        middle = (len(records) + 1) // 2
        delivered: _Result | _Dropped = _Dropped.DROPPED
        for part in (records[:middle], records[middle:]):
            result = _send_within_limit(
                part,
                bound=bound,
                size=size,
                fit=fit,
                send=send,
                failure=failure,
                label=label,
                on_error=on_error,
            )
            if result is failure:
                return failure
            if result is not _Dropped.DROPPED:
                delivered = result
        return delivered
    fitted = fit(records[0])
    if fitted is None:
        # A record the ingest can never accept is dropped instead of failing the batch forever.
        message = f"{label} record exceeds max export size, dropped"
        report_error(on_error, message, ValueError(message))
        return _Dropped.DROPPED
    message = f"{label} record exceeds max export size; its longest values were truncated"
    report_error(on_error, message, ValueError(message))
    return send([fitted])


DEFAULT_MAX_QUEUE_BYTES = 64 * 1024 * 1024


def resolve_byte_bound(name: str, value: object, default: int) -> int:
    """``value`` as a byte bound, or ``default`` when it is None. ``math.inf`` means no bound,
    and a float with no fraction, such as ``1e8``, counts as its integer. Raises ValueError for
    anything else that is not a non-negative integer."""
    if value is None:
        return default
    if isinstance(value, float) and value >= 0:
        if value == math.inf:
            return cast(int, value)
        if value.is_integer():
            return int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be None, a non-negative integer, or math.inf")
    return value


def _value_size(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, (list, tuple)):
        return sum(_value_size(item) for item in cast("Sequence[Any]", value))
    return 0


def _attributes_size(attributes: Mapping[str, Any] | None) -> int:
    return sum(_value_size(value) for value in (attributes or {}).values())


def _record_size(record: Any) -> int:
    """The length of the record's string attribute values, event attributes, and body."""
    log_record = getattr(record, "log_record", None)
    if log_record is not None:
        return _attributes_size(log_record.attributes) + _value_size(log_record.body)
    return _attributes_size(record.attributes) + sum(
        _attributes_size(event.attributes) for event in record.events
    )


class ExportQueueBudget:
    """Bounds the records that wait in a batch processor's queue by count and by the size of
    their text, since a count alone does not bound memory once values are sent whole.

    The processor calls admit() before it queues a record, and the exporter from releasing()
    releases each batch it receives. The count limit equals the processor's max_queue_size, so
    the processor never drops a record the budget counted. A record over the size limit is still
    admitted into an empty queue, so that one large record is not dropped forever. The first drop
    of a series is reported to on_error. Records are admitted on application threads and released
    on the export thread, so the counters hold a lock.
    """

    def __init__(
        self,
        max_count: int,
        max_size: int,
        label: str,
        on_error: Callable[[BaseException], None] | None,
    ) -> None:
        self._max_count = max_count
        self._max_size = max_size
        self._label = label
        self._on_error = on_error
        self._lock = ProcessLock(threading.Lock)
        self._count = 0
        self._size = 0
        self._reported = False
        if hasattr(os, "register_at_fork"):
            # The batch processor clears its queue in a forked child, so the budget starts over.
            reset = weakref.WeakMethod(self._reset)
            os.register_at_fork(after_in_child=lambda: (method := reset()) and method())

    def _reset(self) -> None:
        self._count = 0
        self._size = 0
        self._reported = False

    def admit(self, record: Any) -> bool:
        size = _record_size(record)
        with self._lock():
            full = self._count >= self._max_count or (
                self._count > 0 and self._size + size > self._max_size
            )
            if not full:
                self._reported = False
                self._count += 1
                self._size += size
                return True
            report = not self._reported
            self._reported = True
        if report:
            message = (
                f"the {self._label} export queue is full ({self._max_count} records or "
                f"{self._max_size} bytes); dropping {self._label} records until it drains"
            )
            report_error(self._on_error, message, RuntimeError(message))
        return False

    def release(self, records: Sequence[Any]) -> None:
        size = sum(_record_size(record) for record in records)
        with self._lock():
            self._count = max(self._count - len(records), 0)
            self._size = max(self._size - size, 0)

    def releasing(self, exporter: SpanExporter | LogRecordExporter) -> Any:
        """Wraps an exporter so that each batch it receives leaves the budget. The wrapper has
        the methods that the batch processors call, for spans and for logs."""
        return _ReleasingExporter(self, exporter)


class _ReleasingExporter:
    def __init__(
        self, budget: ExportQueueBudget, exporter: SpanExporter | LogRecordExporter
    ) -> None:
        self._budget = budget
        self._exporter = exporter

    def export(self, batch: Any) -> Any:
        self._budget.release(batch)
        return self._exporter.export(batch)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        inner_flush = getattr(self._exporter, "force_flush", None)
        return inner_flush(timeout_millis) if inner_flush is not None else True

    def shutdown(self) -> None:
        self._exporter.shutdown()


def shutdown_within(inner: Any, timeout_millis: float | None) -> None:
    """Shuts down a wrapped log processor or exporter, passing on the deadline it was given.

    OpenTelemetry 1.46 passes ``timeout_millis`` to log processors and exporters; 1.39, the
    lowest supported version, passes nothing and its objects take no argument. A wrapper only
    receives a deadline from a version whose inner objects accept one.
    """
    if timeout_millis is None:
        inner.shutdown()
    else:
        inner.shutdown(timeout_millis=timeout_millis)


_export_state = threading.local()


@contextmanager
def exporting() -> Generator[None]:
    """Marks the current thread as inside an export of this SDK while the block runs."""
    if not getattr(_export_state, "depth", 0):
        _set_outcome()
    _export_state.depth = getattr(_export_state, "depth", 0) + 1
    try:
        yield
    finally:
        _export_state.depth -= 1


@contextmanager
def keeping_context() -> Generator[None]:
    """Restores the current OpenTelemetry context after the block. The processors and the metric
    reader of OpenTelemetry suppress instrumentation in the context during an export, and an
    interrupt such as Ctrl-C passes them before they detach it."""
    token = otel_context.attach(otel_context.get_current())
    try:
        yield
    finally:
        otel_context.detach(token)


def _set_outcome(
    *,
    refused: requests.Response | None = None,
    unreached: requests.exceptions.RequestException | None = None,
    request_error: BaseException | None = None,
) -> None:
    """Records how the current request of this thread's export ended; at most one is set. A
    request error keeps only its type name and whether a header value caused it, because its
    message can quote the API key."""
    _export_state.refused = refused
    _export_state.unreached = unreached
    _export_state.request_error = (
        None
        if request_error is None
        else (type(request_error).__name__, _is_header_value_error(request_error))
    )


def _is_header_value_error(exc: BaseException) -> bool:
    # The check of requests, the check of http.client (with older requests), and a character
    # outside Latin-1, which http.client cannot encode. Other ValueErrors, such as a negative
    # timeout, are not about the key.
    return isinstance(exc, requests.exceptions.InvalidHeader | UnicodeEncodeError) or (
        type(exc) is ValueError and str(exc).startswith("Invalid header value")
    )


class IngestError(RuntimeError):
    """A failed export, with the HTTP status that the ingest answered."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


# The retries of the TypeScript transport: a refusal that may pass soon, or a request that did
# not reach the ingest, is tried twice more, after 0.1 s and 0.5 s or after a Retry-After of at
# most 2 s. A longer Retry-After, such as that of an exhausted monthly quota, ends the export at
# once. Unlike the TypeScript transport, which retries any rejection of fetch, only a request
# that did not connect, a connect timeout included, is tried again: a read timeout or another
# request error ends the export.
_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
_sleep = time.sleep
_RETRY_DELAYS_S = (0.1, 0.5)
_MAX_RETRY_AFTER_S = 2.0


class _ExportEnded(requests.exceptions.RequestException):
    """Ends a request after the retries of this SDK. It is not a ConnectionError, so the OTLP
    exporter of OpenTelemetry, which would retry with backoff for up to its timeout, gives up at
    once; the exporters of this SDK report it as the failure of their export."""


class _OtlpSession(requests.Session):
    capture: CapturePolicy | None = None

    # OpenTelemetry's exporters call post() before 1.45 and request() since; post() calls
    # request().
    def request(self, method: str, url: str | bytes, *args: Any, **kwargs: Any) -> Any:
        if args or method != "POST":
            return super().request(method, url, *args, **kwargs)
        timeout = kwargs.get("timeout")
        deadline = None if not isinstance(timeout, int | float) else time.monotonic() + timeout
        for attempt in range(len(_RETRY_DELAYS_S) + 1):
            retry_after: float | None = None
            try:
                # Each attempt takes its own order: a retry sent after another export's request
                # gives the newer answer.
                sent = None if self.capture is None else self.capture.sent()
                response = super().request(method, url, **kwargs)
                if self.capture is not None and sent is not None:
                    self.capture.observe(response, sent)
            except requests.exceptions.ConnectionError as exc:
                _set_outcome(unreached=exc)
                ending: requests.exceptions.RequestException = exc
            except (
                requests.exceptions.Timeout,
                requests.exceptions.MissingSchema,
                requests.exceptions.InvalidSchema,
                requests.exceptions.InvalidURL,
            ) as exc:
                _set_outcome(unreached=exc)
                raise _ExportEnded(str(exc)) from exc
            except (requests.exceptions.RequestException, ValueError) as exc:
                # Another error, such as an API key that is not a valid header value (requests,
                # or http.client with older requests), can quote the key: only its type is kept,
                # and it does not count as an unreached ingest.
                _set_outcome(request_error=exc)
                raise _ExportEnded(type(exc).__name__) from None
            else:
                _set_outcome(refused=None if response.ok else response)
                if response.ok:
                    return response
                ending = _ExportEnded(response=response)
                if response.status_code not in _RETRYABLE_STATUSES:
                    raise ending
                retry_after = _retry_after_s(response)
            wait = retry_after if retry_after is not None else _RETRY_DELAYS_S[min(attempt, 1)]
            if (
                attempt == len(_RETRY_DELAYS_S)
                or wait > _MAX_RETRY_AFTER_S
                or (deadline is not None and time.monotonic() + wait >= deadline)
            ):
                if isinstance(ending, _ExportEnded):
                    raise ending
                raise _ExportEnded(str(ending)) from ending
            _sleep(wait)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # requests rejects a timeout of 0 or less with a ValueError.
                    if isinstance(ending, _ExportEnded):
                        raise ending
                    raise _ExportEnded(str(ending)) from ending
                kwargs["timeout"] = remaining
        raise AssertionError("unreachable")  # pragma: no cover


def _retry_after_s(response: requests.Response) -> float | None:
    """The Retry-After of the response in seconds, in its number or HTTP-date form."""
    value = response.headers.get("retry-after", "").strip()
    if value.isdigit():
        return float(value)
    try:
        date = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    # HTTP dates are in GMT; the asctime form parses without a zone.
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return max(0.0, date.timestamp() - time.time())


def otlp_session(capture: CapturePolicy | None = None) -> requests.Session:
    """A session for an OTLP exporter of this SDK. It retries as the TypeScript transport does
    (but among request errors, only a failed connection), and keeps the last response of an
    export that the ingest refused, so that the failure names the reason that the ingest gave.
    The OTLP exporter sends on the thread of the export, thus the response is kept for that
    thread. With ``capture``, each response updates the project's capture answer, unless a
    response to a request sent later already did."""
    session = _OtlpSession()
    session.hooks["response"].append(_keep_refused)
    session.capture = capture
    return session


def _keep_refused(response: requests.Response, *args: Any, **kwargs: Any) -> None:
    _export_state.refused = None if response.ok else response


def export_failure(label: str, exc: BaseException) -> BaseException:
    """The failure to report for an exception that an export raised: the refusal or the
    unreached ingest of the export when this SDK's session ended it, else the exception."""
    return export_error(label) if isinstance(exc, _ExportEnded) else exc


class _QuietInsideExports(logging.Filter):
    """Drops the log lines of OpenTelemetry's OTLP exporters on a thread inside an export of this
    SDK once its session saw the refusal, the unreached ingest, or the request error, which this
    SDK's exporters report once with what to do. A failure before any request, such as an
    encoding error, keeps OpenTelemetry's line, and the lines of the same exporters that an
    application runs itself stay."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            getattr(_export_state, "depth", 0)
            and (
                getattr(_export_state, "refused", None) is not None
                or getattr(_export_state, "unreached", None) is not None
                or getattr(_export_state, "request_error", None) is not None
            )
        )


# importlib.reload runs this module again; the filter of the first run stays.
if "_quiet_filter" not in globals():
    _quiet_filter = _QuietInsideExports()
    for _name in ("trace_exporter", "_log_exporter", "metric_exporter"):
        logging.getLogger(f"opentelemetry.exporter.otlp.proto.http.{_name}").addFilter(
            _quiet_filter
        )


def export_error(label: str) -> RuntimeError:
    """The error of a failed export of this thread: the status and the message of the response
    that the ingest refused it with, when there was one."""
    response: requests.Response | None = getattr(_export_state, "refused", None)
    if response is None:
        unreached = getattr(_export_state, "unreached", None)
        request_error: tuple[str, bool] | None = getattr(_export_state, "request_error", None)
        if request_error is not None:
            name, header_value = request_error
            return RuntimeError(
                f"telemetry.dev {_LABELS.get(label, label)} export failed ({name})"
                + (
                    ". Check TELEMETRY_DEV_API_KEY or api_key for a line break, a control "
                    "character, or a character pasted by mistake, such as a zero-width space."
                    if header_value
                    else ""
                )
            )
        if unreached is None:
            # No request of this SDK's session ended the export: OpenTelemetry's exporter failed
            # for another reason, such as encoding, and logged why.
            return RuntimeError(f"telemetry.dev {_LABELS.get(label, label)} export failed")
        what = (
            "did not reach the ingest"
            if isinstance(unreached, requests.exceptions.ConnectionError)
            else "failed"
        )
        return RuntimeError(
            f"telemetry.dev {_LABELS.get(label, label)} export {what} ({unreached}). Check the "
            "network and the ingest URL (TELEMETRY_DEV_BASE_URL or base_url)."
        )
    reason = _status_message(response)
    retry_after = _retry_after_s(response)
    retry_detail = (
        f"; retry-after {response.headers['retry-after'].strip()} exceeds "
        f"{_MAX_RETRY_AFTER_S:g}s retry cap"
        if retry_after is not None and retry_after > _MAX_RETRY_AFTER_S
        else ""
    )
    return IngestError(
        f"telemetry.dev {_LABELS.get(label, label)} ingest failed: {response.status_code}"
        + (f" {reason}" if reason else "")
        + retry_detail,
        response.status_code,
    )


# The labels of the TypeScript transport, so that both SDKs report a failure the same way.
_LABELS = {"span": "trace"}


def _status_message(response: requests.Response) -> str | None:
    """The message of the JSON or protobuf Status of an OTLP error response, as the telemetry.dev
    ingest sends it, such as "This API key cannot send telemetry. Create a key with Send
    telemetry access." None for another content type, or a body that cannot be read."""
    content_type = response.headers.get("content-type", "")
    try:
        # The exporter has read the whole body; a cut could split the Status.
        body = response.content
        if "json" in content_type:
            message = json.loads(body).get("message")
        elif "protobuf" in content_type:
            # Imported here, so that a protobuf stack that cannot load it loses only the message.
            from google.rpc.status_pb2 import Status

            message = Status.FromString(body).message
        else:
            return None
    except Exception:
        return None
    return message.strip() or None if isinstance(message, str) else None


# The keys of the work items whose thread has not finished, each with the process of its thread.
# A fork that runs no hooks, as uWSGI's fork of its workers by default, copies the keys but not
# the threads, so a key of another process does not count.
_pending_lock = ProcessLock(threading.Lock)
_pending: dict[object, int] = {}


def _reset_pending_in_child() -> None:
    """Drops the keys of the parent, which no longer count in the child, so that it does not
    keep them."""
    _pending.clear()


# os.register_at_fork cannot remove a hook, and importlib.reload runs this module again with the
# same globals, so the hook of the first run stays. Windows has no fork.
if hasattr(os, "register_at_fork") and "_pending_fork_hook" not in globals():
    _pending_fork_hook = True
    os.register_at_fork(after_in_child=_reset_pending_in_child)


def after_export(key: object, work: Callable[[], object], *, shutdown: bool = False) -> bool:
    """Runs work on a new thread when this thread is inside an export of this SDK.

    The batch processors and the metric reader hold a lock while they export, and flush and
    shutdown wait for that lock. An on_error callback runs inside the export, so a flush or
    shutdown it calls would wait for its own thread forever. On the new thread, the work waits
    until the export ends, unless the exporter holds no lock, as in immediate mode. A work item
    with the same key that has not finished yet takes the place of this one, so a burst of
    reports starts one thread.

    A ``shutdown`` runs on a non-daemon thread, so the process exits only after it, and at exit
    if the thread cannot start; it is bounded by the timeouts of the shutdown. A flush runs on a
    daemon thread: it can wait for every queued record to be sent, which in an outage has no
    bound, and the shutdown at exit sends what is left. Returns whether this thread must skip
    the work.
    """
    if not getattr(_export_state, "depth", 0):
        return False
    pid = os.getpid()
    with _pending_lock():
        if _pending.get(key) == pid:
            return True
        _pending[key] = pid

    def discard() -> None:
        with _pending_lock():
            if _pending.get(key) == pid:
                del _pending[key]

    def run() -> None:
        try:
            work()
        finally:
            discard()

    try:
        # Set explicitly: a new thread inherits daemon from the export thread, which is a daemon.
        threading.Thread(target=run, name="telemetry-dev-after-export", daemon=not shutdown).start()
    except BaseException:
        # Running the work here waits for this thread, and returning False does the same.
        if shutdown:
            # The key stays pending until exit, so a burst of reports registers one exit handler.
            logger.warning(
                "telemetry-dev: could not start a thread for a shutdown; it runs at exit"
            )
            atexit.register(run)
        else:
            discard()
            logger.warning("telemetry-dev: could not start a thread for a flush")
    return True


class ExportFailures:
    """Reports the first failed export of a series to on_error and the SDK logger.

    The series stops when an export reaches the ingest, and the next failed export starts a new
    series. During an outage, each batch is a failed export, and one report for each batch is too
    many. The exporters of one client or TelemetrySpanProcessor use one instance, so an outage
    that stops traces, logs, and metrics is one report. Exporters run on background threads, thus
    report() and clear() hold a lock.
    """

    def __init__(self, on_error: Callable[[BaseException], None] | None) -> None:
        self._on_error = on_error
        self._lock = ProcessLock(threading.Lock)
        self._reported = False
        self._rejected: IngestError | None = None
        self._failure: BaseException | None = None
        self._reports = 0
        self._last_report: BaseException | None = None

    @property
    def failure(self) -> BaseException | None:
        """The last failed export since an export reached the ingest."""
        return self._failure

    @property
    def rejected(self) -> IngestError | None:
        """The last export that the ingest refused with 401 (the API key is not valid) or 403
        (the key cannot send telemetry) since an export reached the ingest."""
        return self._rejected

    def report(self, message: str, exc: BaseException) -> None:
        with self._lock():
            self._failure = self._last_report = exc
            self._reports += 1
            if isinstance(exc, IngestError) and exc.status in (401, 403):
                self._rejected = exc
            if self._reported:
                return
            self._reported = True
        # report_error runs outside the lock. Thus a slow on_error does not stop other exporters,
        # and an on_error that sends telemetry does not deadlock.
        # A failure built from the response, or from no response, was never raised: its
        # traceback would add only its type. A raised exception keeps its traceback.
        report_error(
            self._on_error,
            _failure_line(message, exc),
            exc,
            traceback_shown=exc.__traceback__ is not None,
        )

    def clear(self) -> None:
        """Records that an export reached the ingest, so that report() sends the next failure."""
        with self._lock():
            self._reported = False
            self._rejected = None
            self._failure = None

    def since(self) -> Callable[[], BaseException | None]:
        """Marks a point, such as the start of a flush. The returned function gives the last
        failed export since that point, which an export of another signal that reaches the ingest
        later does not clear."""
        mark = self._reports

        def failed_since() -> BaseException | None:
            return None if self._reports == mark else self._last_report

        return failed_since


def _failure_line(message: str, exc: BaseException) -> str:
    """The log line of a failed export. A refusal of the ingest carries its own advice, except
    for a key that it does not accept (TS parity)."""
    if isinstance(exc, IngestError):
        if exc.status == 401:
            return (
                f"{exc}. Check TELEMETRY_DEV_API_KEY or api_key: the key may be mistyped, "
                "revoked, or for another server."
            )
        return str(exc)
    # A raised exception is logged with its traceback, which names it after the message.
    return message if exc.__traceback__ is not None else str(exc)


class ReportingSpanExporter(SpanExporter):
    """Reports export failures through its ExportFailures (TS parity). The OTLP exporter of
    OpenTelemetry only logs them."""

    def __init__(
        self,
        inner: SpanExporter,
        failures: ExportFailures,
        on_error: Callable[[BaseException], None] | None = None,
        capture: CapturePolicy | None = None,
        probe: Callable[[Any], None] | None = None,
    ) -> None:
        self._inner = inner
        self._failures = failures
        self._on_error = on_error
        self._capture = capture
        self._probe = probe

    def export(self, spans: Any) -> SpanExportResult:
        try:
            records = _follow_capture(list(spans), self._capture, self._probe, span_without_content)
        except Exception as exc:
            self._failures.report("span export failed", export_failure("span", exc))
            return SpanExportResult.FAILURE
        with exporting():
            try:
                result = _send_within_limit(
                    records,
                    bound=_span_bound,
                    size=lambda batch: encode_spans(batch).ByteSize(),
                    fit=_fit_span,
                    send=self._inner.export,
                    failure=SpanExportResult.FAILURE,
                    label="span",
                    on_error=self._on_error,
                )
            except Exception as exc:
                self._failures.report("span export failed", export_failure("span", exc))
                return SpanExportResult.FAILURE
            if result is _Dropped.DROPPED:
                # Every record was dropped: the export did not fail, and the series goes on.
                return SpanExportResult.SUCCESS
            if result is SpanExportResult.FAILURE:
                self._failures.report("span export failed", export_error("span"))
            else:
                self._failures.clear()
            return result

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)

    def shutdown(self) -> None:
        self._inner.shutdown()


class NoOpSpanExporter(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class ObservedExporter:
    """Wraps a span or log exporter that the application passed instead of this SDK's, so that a
    flush sees its failed exports: OpenTelemetry's processors drop the result of an export.

    on_failure receives each failed export. It is not a failure of the ingest, so it does not
    start or end a series of ExportFailures: no export of this exporter says when exports reach
    the ingest again.
    """

    def __init__(self, inner: Any, label: str, on_failure: Callable[[BaseException], None]) -> None:
        self._inner = inner
        self._label = label
        self._on_failure = on_failure

    def export(self, batch: Any) -> Any:
        try:
            result = self._inner.export(batch)
        except Exception as exc:
            self._on_failure(exc)
            raise
        # By name: a log exporter written against OpenTelemetry's deprecated LogExporter returns
        # LogExportResult, a separate enum whose FAILURE equals no LogRecordExportResult member.
        if isinstance(result, Enum) and result.name == "FAILURE":
            self._on_failure(
                RuntimeError(f"telemetry.dev {self._label} exporter override failed to export")
            )
        return result

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        inner_flush = getattr(self._inner, "force_flush", None)
        return inner_flush(timeout_millis) if inner_flush is not None else True

    def shutdown(self, timeout_millis: float | None = None, **_kwargs: Any) -> None:
        # A span exporter, and a log exporter of OpenTelemetry before 1.46, takes no deadline.
        try:
            accepts = "timeout_millis" in inspect.signature(self._inner.shutdown).parameters
        except (TypeError, ValueError):  # a builtin or C-extension method has no signature
            accepts = False
        shutdown_within(self._inner, timeout_millis if accepts else None)


class ReportingLogExporter(LogRecordExporter):
    """Log-exporter twin of ReportingSpanExporter."""

    def __init__(
        self,
        inner: LogRecordExporter,
        failures: ExportFailures,
        on_error: Callable[[BaseException], None] | None = None,
        capture: CapturePolicy | None = None,
        probe: Callable[[Any], None] | None = None,
    ) -> None:
        self._inner = inner
        self._failures = failures
        self._on_error = on_error
        self._capture = capture
        self._probe = probe

    def export(self, batch: Any) -> LogRecordExportResult:
        try:
            records = _follow_capture(list(batch), self._capture, self._probe, _log_without_content)
        except Exception as exc:
            self._failures.report("log export failed", export_failure("log", exc))
            return LogRecordExportResult.FAILURE
        with exporting():
            try:
                result = _send_within_limit(
                    records,
                    bound=_log_bound,
                    size=lambda records: encode_logs(records).ByteSize(),
                    fit=_fit_log,
                    send=self._inner.export,
                    failure=LogRecordExportResult.FAILURE,
                    label="log",
                    on_error=self._on_error,
                )
            except Exception as exc:
                self._failures.report("log export failed", export_failure("log", exc))
                return LogRecordExportResult.FAILURE
            if result is _Dropped.DROPPED:
                # Every record was dropped: the export did not fail, and the series goes on.
                return LogRecordExportResult.SUCCESS
            if result is LogRecordExportResult.FAILURE:
                self._failures.report("log export failed", export_error("log"))
            else:
                self._failures.clear()
            return result

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        inner_flush = getattr(self._inner, "force_flush", None)
        return inner_flush(timeout_millis) if inner_flush is not None else True

    def shutdown(self, timeout_millis: float | None = None, **_kwargs: Any) -> None:
        shutdown_within(self._inner, timeout_millis)
