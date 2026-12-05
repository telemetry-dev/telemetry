"""telemetry.dev SDK for Python — OpenTelemetry-native GenAI tracing, logs, and metrics.

Quickstart::

    import telemetry_dev

    telemetry_dev.init()  # reads TELEMETRY_DEV_API_KEY

    with telemetry_dev.start_span("chat gpt-6-luna", type="generation", model="gpt-6-luna",
                                  provider="openai", input=messages) as span:
        ...
        span.update(output=completion, usage={"input_tokens": 11, "output_tokens": 7})
"""

from ._capture import CaptureBudget
from ._client import Client, DisabledReason, FlushResult, flush, get_client, init, shutdown
from ._config import SDK_VERSION as __version__
from ._config import LogLevelOption
from ._context import SandboxRef, get_traceparent, propagate_attributes, sandbox_attributes
from ._experiments import (
    AsyncScorer,
    DatasetItem,
    ExperimentError,
    ExperimentItem,
    ExperimentResult,
    ExperimentScore,
    Scorer,
    ScorerResult,
    run_experiment,
    run_experiment_async,
)
from ._export import MAX_RECORD_BYTES, IngestError
from ._logs import log
from ._observe import observe
from ._prompts import (
    ChatPrompt,
    Prompt,
    PromptError,
    PromptModel,
    TextPrompt,
    get_prompt,
    get_prompt_async,
    prompt_attributes_for,
    with_prompt,
)
from ._scores import ScoreError, score, score_async
from ._semconv import LogLevel, SpanType
from ._serialize import AttributeValue, Mask, MaskContext
from ._spans import (
    NOT_GIVEN,
    SpanHandle,
    Usage,
    start_span,
    update_current_span,
)
from .otel import TelemetrySpanProcessor

__all__ = [
    "MAX_RECORD_BYTES",
    "NOT_GIVEN",
    "AsyncScorer",
    "AttributeValue",
    "CaptureBudget",
    "ChatPrompt",
    "Client",
    "DatasetItem",
    "DisabledReason",
    "ExperimentError",
    "ExperimentItem",
    "ExperimentResult",
    "ExperimentScore",
    "FlushResult",
    "IngestError",
    "LogLevel",
    "LogLevelOption",
    "Mask",
    "MaskContext",
    "Prompt",
    "PromptError",
    "PromptModel",
    "SandboxRef",
    "ScoreError",
    "Scorer",
    "ScorerResult",
    "SpanHandle",
    "SpanType",
    "TelemetrySpanProcessor",
    "TextPrompt",
    "Usage",
    "__version__",
    "flush",
    "get_client",
    "get_prompt",
    "get_prompt_async",
    "get_traceparent",
    "init",
    "log",
    "observe",
    "prompt_attributes_for",
    "propagate_attributes",
    "run_experiment",
    "run_experiment_async",
    "sandbox_attributes",
    "score",
    "score_async",
    "shutdown",
    "start_span",
    "update_current_span",
    "with_prompt",
]
