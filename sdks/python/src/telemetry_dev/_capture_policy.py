"""The project's capture answer, which the exporters follow (TS parity: otel/src/capture.ts).

The ingest answers each OTLP success with whether the project stores content of the request's
environments, ``on`` or ``off``. The exporters ask for it before their first export and, while
it is off or unknown, leave out the content attributes in CONTENT_KEYS and exception text; names,
log bodies, and other attributes are left to the ingest's own capture rules.
"""

from __future__ import annotations

import gzip
import itertools
import json
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import requests
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.util import BoundedList

from ._process_lock import ProcessLock
from ._serialize import json_dumps

CAPTURE_HEADER = "x-telemetry-dev-capture"
CAPTURE_PROBE_HEADER = "x-telemetry-dev-capture-probe"
CAPTURE_OMITTED = "telemetry.dev.capture.omitted"

# A probe that has no answer by then leaves content out of the export that waits for it, whose
# own answer then serves the next exports. Short, because a flush waits for the probe and then
# the export.
PROBE_TIMEOUT_S = 2.0

# The content attributes that the telemetry.dev SDKs and the AI SDK record, which the exporters
# leave out while capture is off. Each but ``ai.schema`` is content to the ingest too, which drops
# it, and every other content key, as a backstop. docs/sdk-conformance.md lists them; the
# TypeScript SDK has the same list.
CONTENT_KEYS = frozenset(
    {
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.output.type",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.tool.description",
        "td.prompt.variables",
        "process.command_line",
        "process.working_directory",
        # The paths that the pi, omp, and Cursor integrations send outside their capture settings.
        "pi.cwd",
        "omp.cwd",
        "cursor.workspace",
        "cursor.file_path",
        "google_genai.response.grounding_metadata",
        "google_genai.response.url_context_metadata",
        "google_genai.response.block_reason_message",
        "ai.prompt",
        "ai.prompt.messages",
        "ai.prompt.tools",
        "ai.schema",
        "ai.toolCall.args",
        "ai.toolCall.result",
        "ai.response.text",
        "ai.response.object",
        "ai.response.toolCalls",
        "ai.response.reasoning",
        "ai.response.files",
        "ai.response.providerMetadata",
        "ai.value",
        "ai.values",
        "ai.embedding",
        "ai.embeddings",
        "ai.documents",
        "ai.ranking",
        "ai.evaluation.questions",
        "ai.evaluation.state",
        "ai.evaluation.answers",
    }
)

# An exception's text can echo the input or the output, as with the SDK's own capture flags.
_EXCEPTION_CONTENT_KEYS = ("exception.message", "exception.stacktrace")
_TOOL_DEFINITIONS = "gen_ai.tool.definitions"


class CapturePolicy:
    """The answer that the exporters of one client or TelemetrySpanProcessor share, so that one
    probe serves them all. Exporters run on background threads."""

    def __init__(self) -> None:
        self._capture: bool | None = None
        self._lock = ProcessLock(threading.Lock)
        # The process that probed and the event that its probe sets when done. A forked child
        # probes again: a copy of an event that the parent's probe was to set never gets set.
        self._probe: tuple[int, threading.Event] | None = None
        self._sent = itertools.count()
        self._answered_by = -1

    def sent(self) -> int:
        """The order of a request that is being sent, which ``observe`` takes with its
        response."""
        with self._lock():
            return next(self._sent)

    def observe(self, response: requests.Response, sent: int, probe: bool = False) -> None:
        """Reads the answer of an OTLP response to the request of order ``sent``. An answer to a
        request sent before the one whose answer applies is stale and is ignored. A success
        without the header comes from an ingest that does not send it and applies capture itself,
        so content may go. So does the empty payload 400 that such an ingest gives the probe; any
        other 400 to the probe, such as one for a body it cannot decode, leaves the answer
        unknown."""
        header = response.headers.get(CAPTURE_HEADER, "").strip().lower()
        if header in ("on", "off"):
            answer = header == "on"
        elif response.ok or (probe and _is_empty_payload_400(response)):
            answer = True
        else:
            return
        with self._lock():
            if sent < self._answered_by:
                return
            self._capture = answer
            self._answered_by = sent

    def allows(self, probe: Callable[[], None]) -> bool:
        """Whether an export may carry content. The first export runs ``probe`` and the exports
        that start meanwhile wait for it. A failed probe is not repeated: content stays out
        until the response of an export gives the answer, so a refused key or an outage does not
        double each export."""
        if self._capture is not None:
            return self._capture
        pid = os.getpid()
        with self._lock():
            state = self._probe
            first = state is None or state[0] != pid
            if state is None or first:
                state = self._probe = (pid, threading.Event())
            done = state[1]
        if first:
            try:
                probe()
            except Exception:
                pass
            finally:
                done.set()
        else:
            done.wait(PROBE_TIMEOUT_S)
        return bool(self._capture)


def _is_empty_payload_400(response: requests.Response) -> bool:
    if response.status_code != 400:
        return False
    try:
        message = cast("dict[str, Any]", response.json()).get("message")
    except Exception:
        return False
    return isinstance(message, str) and message.startswith("Request contains no ")


def capture_probe(
    capture: CapturePolicy,
    session: requests.Session,
    endpoint: str,
    headers: Mapping[str, str],
    timeout: float,
    field: str,
) -> Callable[[Any], None]:
    """A probe of the ingest at ``endpoint``: a request with the records' resource and no
    records, which asks only for the capture answer of the resource's environment. JSON, so that
    no encoder has to write a resource alone, and gzipped: the OTLP exporter that owns ``session``
    sets ``Content-Encoding: gzip`` on each of its requests. ``field`` is ``resourceSpans`` or
    ``resourceLogs``."""

    def probe(resource: Any) -> None:
        resource_attributes: Mapping[str, Any] = getattr(resource, "attributes", None) or {}
        attributes = [
            {"key": key, "value": value}
            for key, raw in resource_attributes.items()
            if (value := _otlp_json_value(raw)) is not None
        ]
        # One attempt, past the retries of this SDK's session: a failed probe only leaves content
        # out of the export that waits for it, so retrying would only delay that export.
        sent = capture.sent()
        response = requests.Session.request(
            session,
            "POST",
            endpoint,
            data=gzip.compress(
                json.dumps(
                    {field: [{"resource": {"attributes": attributes}}]}, allow_nan=False
                ).encode()
            ),
            headers={
                **headers,
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
                CAPTURE_PROBE_HEADER: "1",
            },
            timeout=min(timeout, PROBE_TIMEOUT_S),
        )
        capture.observe(response, sent, probe=True)

    return probe


def _otlp_json_value(value: Any) -> dict[str, Any] | None:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    # JSON has no NaN or Infinity: json.dumps(allow_nan=False) would raise and fail the probe.
    if isinstance(value, float):
        return {"doubleValue": value} if math.isfinite(value) else None
    if isinstance(value, str):
        return {"stringValue": value}
    return None


def attributes_without_content(attributes: Mapping[str, Any]) -> dict[str, Any] | None:
    """The attributes without content, marked with CAPTURE_OMITTED, or None when they hold
    none."""
    changed = False
    kept: dict[str, Any] = {}
    for key, value in attributes.items():
        if key in CONTENT_KEYS or key in _EXCEPTION_CONTENT_KEYS:
            changed = True
            continue
        if key == _TOOL_DEFINITIONS:
            definitions = tool_list(value)
            names = None if definitions is None else tool_definition_names(definitions)
            if names != value:
                changed = True
            if names is not None:
                kept[key] = names
            continue
        kept[key] = value
    if not changed:
        return None
    kept[CAPTURE_OMITTED] = "project"
    return kept


def span_without_content(span: ReadableSpan) -> ReadableSpan:
    """The span without its content attributes and exception text, or the span itself when it
    holds none. Ended spans are shared with the host's other processors, so this is a copy."""
    attributes = attributes_without_content(span.attributes or {})
    events: list[Event] = []
    events_changed = False
    for event in span.events:
        event_attributes = event.attributes or {}
        if any(key in event_attributes for key in _EXCEPTION_CONTENT_KEYS):
            events_changed = True
            event = Event(
                event.name,
                {k: v for k, v in event_attributes.items() if k not in _EXCEPTION_CONTENT_KEYS},
                event.timestamp,
            )
        events.append(event)
    if attributes is None and not events_changed:
        return span
    if attributes is None:
        attributes = {**(span.attributes or {}), CAPTURE_OMITTED: "project"}
    return copy_span(span, attributes, events)


def copy_span(
    span: ReadableSpan, attributes: Mapping[str, Any], events: Sequence[Event] | None = None
) -> ReadableSpan:
    """A copy of an ended span with other attributes, and other events when given. It keeps the
    counts of attributes, events, and links that the span dropped at its limits, which
    ReadableSpan reads only from the bounded containers of a live span."""
    kept_attributes = BoundedAttributes(attributes=attributes)
    kept_attributes.dropped = span.dropped_attributes
    kept_events = _bounded(span.events if events is None else events, span.dropped_events)
    kept_links = _bounded(span.links, span.dropped_links)
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=kept_attributes,
        events=kept_events,
        links=kept_links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _bounded(items: Sequence[Any], dropped: int) -> Sequence[Any]:
    bounded: BoundedList[Any] = BoundedList(None)
    bounded.extend(items)
    bounded.dropped = dropped
    return bounded


def tool_list(value: Any) -> list[Any] | None:
    """The tools of a ``gen_ai.tool.definitions`` value: JSON text, a list of one JSON text per
    tool, or a list of tool objects. None for any other value."""
    try:
        if isinstance(value, str):
            parsed = json.loads(value)
            return cast("list[Any]", parsed) if isinstance(parsed, list) else None
        if isinstance(value, (list, tuple)):
            items = cast("Sequence[Any]", value)
            if all(isinstance(item, str) for item in items):
                return [json.loads(item) for item in items]
            return list(items)
    except (ValueError, RecursionError):
        pass
    return None


def tool_definition_names(definitions: list[Any]) -> str | None:
    """Each listed tool's type and name, as JSON text, which is what a span keeps of
    ``gen_ai.tool.definitions`` with input capture off. None for a list with no names."""
    names: list[dict[str, str]] = []
    for definition in definitions:
        if not isinstance(definition, dict):
            continue
        fields = cast("dict[str, Any]", definition)
        kept = {key: fields[key] for key in ("type", "name") if isinstance(fields.get(key), str)}
        # OpenAI's Chat Completions form nests the name under ``function``.
        function = fields.get("function")
        if "name" not in kept and isinstance(function, dict):
            nested = cast("dict[str, Any]", function).get("name")
            if isinstance(nested, str):
                kept["name"] = nested
        if kept:
            names.append(kept)
    return json_dumps(names) if names else None
