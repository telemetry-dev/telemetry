from __future__ import annotations

import weakref
from collections.abc import Callable, Mapping
from typing import Any, Literal

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)

from ._capture import DEFAULT_MAX_STREAM_BYTES, stream_budget
from ._config import report_error
from ._context import propagated_attributes
from ._export import (
    DEFAULT_MAX_QUEUE_BYTES,
    ExportQueueBudget,
    _span_with_attributes,  # pyright: ignore[reportPrivateUsage]
    after_export,
    keeping_context,
    resolve_byte_bound,
)
from ._metrics import MetricsRecorder

_SANDBOX_KEYS = ("sandbox.provider", "sandbox.id", "sandbox.session.id", "sandbox.template.id")


def _without_replaced_scope_sandbox(span: ReadableSpan, scope: Mapping[str, Any]) -> ReadableSpan:
    """A span that names a sandbox of its own, such as a model call that ran OpenAI's hosted
    container inside an E2B scope, ran there and not in the scope's sandbox. A sandbox is one
    identity, so the export drops the scope's ids whose values the span kept, as an inner
    ``propagate_attributes`` sandbox replaces the outer one; the provider stays, since the span's
    provider is its own either way. A span that only adds the id the scope lacked keeps the scope's
    sandbox. The ended span is shared with the host's other processors, so the export gets a copy
    instead of an edit."""
    attributes = span.attributes or {}
    replaced = attributes.get("sandbox.provider") != scope.get("sandbox.provider") or (
        "sandbox.id" in scope and attributes.get("sandbox.id") != scope["sandbox.id"]
    )
    if not replaced:
        return span
    kept = {
        key: value
        for key, value in attributes.items()
        if key == "sandbox.provider" or key not in scope or value != scope[key]
    }
    return _span_with_attributes(span, kept)


ExportMode = Literal["batched", "immediate"]


class StampingSpanProcessor(SpanProcessor):
    """Stamps propagated attributes, filters spans, records metrics, then exports."""

    def __init__(
        self,
        span_exporter: SpanExporter,
        *,
        export_mode: ExportMode = "batched",
        max_export_batch_size: int = 64,
        schedule_delay_millis: float = 1000,
        max_queue_size: int = 2048,
        max_queue_bytes: float | None = DEFAULT_MAX_QUEUE_BYTES,
        max_stream_bytes: float | None = DEFAULT_MAX_STREAM_BYTES,
        export_timeout_millis: float = 30000,
        span_filter: Callable[[ReadableSpan], bool] | None = None,
        metrics_recorder: MetricsRecorder | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        max_queue_bytes = resolve_byte_bound(
            "max_queue_bytes", max_queue_bytes, DEFAULT_MAX_QUEUE_BYTES
        )
        stream_budget.max_bytes = resolve_byte_bound(
            "max_stream_bytes", max_stream_bytes, DEFAULT_MAX_STREAM_BYTES
        )
        self._span_filter = span_filter
        self._metrics_recorder = metrics_recorder
        self._on_error = on_error
        self._budget: ExportQueueBudget | None = None
        # The ``sandbox.*`` attributes each open span got from its scope, by trace and span id: the
        # ReadableSpan that ``on_end`` receives is not the span that started. A span dropped without
        # ending removes its entry when it is collected.
        self._scope_sandboxes: dict[tuple[int, int], dict[str, Any]] = {}
        if export_mode == "immediate":
            self._inner: SpanProcessor = SimpleSpanProcessor(span_exporter)
        else:
            self._budget = ExportQueueBudget(max_queue_size, max_queue_bytes, "span", on_error)
            self._inner = BatchSpanProcessor(
                self._budget.releasing(span_exporter),
                max_queue_size=max_queue_size,
                schedule_delay_millis=schedule_delay_millis,
                max_export_batch_size=max_export_batch_size,
                export_timeout_millis=export_timeout_millis,
            )

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        try:
            attrs = propagated_attributes(parent_context)
            if attrs:
                span.set_attributes(attrs)
                sandbox = {k: attrs[k] for k in _SANDBOX_KEYS if k in attrs}
                context = span.get_span_context()
                if sandbox:
                    key = (context.trace_id, context.span_id)
                    self._scope_sandboxes[key] = sandbox
                    weakref.finalize(span, self._scope_sandboxes.pop, key, None)
        except BaseException as exc:
            report_error(self._on_error, "failed to stamp propagated attributes", exc)
        self._inner.on_start(span, parent_context)

    @keeping_context()
    def on_end(self, span: ReadableSpan) -> None:
        try:
            context = span.context
            scope = (
                self._scope_sandboxes.pop((context.trace_id, context.span_id), None)
                if context
                else None
            )
            if scope is not None:
                span = _without_replaced_scope_sandbox(span, scope)
        except BaseException as exc:
            report_error(self._on_error, "failed to drop a replaced sandbox", exc)
        if self._span_filter is not None:
            try:
                if not self._span_filter(span):
                    return
            except BaseException as exc:
                # Fail open: a broken filter must not drop telemetry.
                report_error(self._on_error, "span_filter raised; exporting span anyway", exc)
        # Metrics are recorded only for exported spans (after the filter), matching the TS SDK.
        if self._metrics_recorder is not None:
            self._metrics_recorder.record_span(span)
        # The batch processor drops unsampled spans itself, so the budget does not count them.
        sampled = span.context is not None and span.context.trace_flags.sampled
        if self._budget is not None and sampled and not self._budget.admit(span):
            return
        self._inner.on_end(span)

    def shutdown(self) -> None:
        if not after_export((self, "shutdown"), self._inner.shutdown, shutdown=True):
            self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        if after_export((self, "flush"), lambda: self._inner.force_flush(timeout_millis)):
            return False
        return self._inner.force_flush(timeout_millis)
