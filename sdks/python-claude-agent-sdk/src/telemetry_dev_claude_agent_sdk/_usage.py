"""Token accounting: exact tokens from stream events, and the rest from ``model_usage``."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, cast

_CONTEXT_TAG = re.compile(r"\[[^\]]*\]$")


@dataclass(frozen=True)
class Tokens:
    """Tokens in Anthropic's terms: ``input`` leaves out cache reads and cache writes."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_creation: int = 0

    def __add__(self, other: Tokens) -> Tokens:
        return Tokens(
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
            self.cache_creation + other.cache_creation,
        )

    def empty(self) -> bool:
        return all(getattr(self, f.name) == 0 for f in fields(self))

    def span_usage(self) -> dict[str, int]:
        """Span usage: input tokens include cache reads and writes, as on the other Anthropic
        spans."""
        return {
            "input_tokens": self.input + self.cache_read + self.cache_creation,
            "output_tokens": self.output,
            "cache_read_input_tokens": self.cache_read,
            "cache_creation_input_tokens": self.cache_creation,
        }


NO_TOKENS = Tokens()


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if math.isfinite(value) and value >= 0 else None


def _record(value: object) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], value) if isinstance(value, Mapping) else {}


def message_tokens(usage: object, current: Tokens = NO_TOKENS) -> Tokens:
    """Tokens of a Messages API ``usage``, as in ``message_start`` and ``message_delta`` events,
    over ``current``: a field the usage leaves out keeps its value, as ``message_delta`` repeats
    only some."""
    record = _record(usage)

    def pick(key: str, kept: int) -> int:
        counted = _count(record.get(key))
        return kept if counted is None else counted

    return Tokens(
        pick("input_tokens", current.input),
        pick("output_tokens", current.output),
        pick("cache_read_input_tokens", current.cache_read),
        pick("cache_creation_input_tokens", current.cache_creation),
    )


def _model_tokens(usage: object) -> Tokens:
    record = _record(usage)
    return Tokens(
        _count(record.get("inputTokens")) or 0,
        _count(record.get("outputTokens")) or 0,
        _count(record.get("cacheReadInputTokens")) or 0,
        _count(record.get("cacheCreationInputTokens")) or 0,
    )


def model_key(model: str) -> str:
    """A model name without a context tag such as ``[1m]``, which some ``model_usage`` keys
    carry."""
    return _CONTEXT_TAG.sub("", model)


def _by_model(model_usage: Mapping[str, object] | None) -> dict[str, Tokens]:
    """The totals of ``model_usage`` by model name without its context tag: a query can report one
    model under both ``name`` and ``name[1m]``, and the ``chat`` spans record either under
    ``name``."""
    out: dict[str, Tokens] = {}
    for model, usage in (model_usage or {}).items():
        key = model_key(model)
        out[key] = out.get(key, NO_TOKENS) + _model_tokens(usage)
    return out


class UsageLedger:
    """``model_usage`` of each result is a running total of the query: it grows from one result
    to the next, and the first result of a resumed session also holds the spend of the earlier
    session. The ledger keeps the last total and gives the growth of each model that no ``chat``
    span recorded, such as the tokens of subagents."""

    def __init__(self, resumed: bool) -> None:
        self._resumed = resumed
        self._last: dict[str, Tokens] | None = None

    def unrecorded(
        self, model_usage: Mapping[str, object] | None, recorded: Mapping[str, Tokens]
    ) -> dict[str, Tokens]:
        """The tokens of each model since the previous result that ``recorded`` does not hold. A
        result with zero usage, such as a crash before the first model call, changes nothing."""
        totals = _by_model(model_usage)
        if all(tokens.empty() for tokens in totals.values()):
            return {}
        previous, self._last = self._last, totals
        if previous is None and self._resumed:
            return {}
        out: dict[str, Tokens] = {}
        for model, now in totals.items():
            before = (previous or {}).get(model, NO_TOKENS)
            seen = recorded.get(model, NO_TOKENS)
            rest = replace(
                NO_TOKENS,
                **{
                    f.name: max(
                        0, getattr(now, f.name) - getattr(before, f.name) - getattr(seen, f.name)
                    )
                    for f in fields(Tokens)
                },
            )
            if not rest.empty():
                out[model] = rest
        return out
