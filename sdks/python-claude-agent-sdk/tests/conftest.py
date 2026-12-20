from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Iterable
from pathlib import Path
from typing import Any

import anyio
import pytest
import telemetry_dev
from claude_agent_sdk import Transport
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from telemetry_dev_claude_agent_sdk import (
    instrument_claude_agent_sdk,
    uninstrument_claude_agent_sdk,
)

ENV_VARS = (
    "TELEMETRY_DEV_API_KEY",
    "TELEMETRY_DEV_BASE_URL",
    "TELEMETRY_DEV_ENVIRONMENT",
    "OTEL_SERVICE_NAME",
    "CLAUDE_CODE_ENABLE_TELEMETRY",
    "OTEL_TRACES_EXPORTER",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
)

# Streams recorded from Claude Code 2.1.352, with local paths replaced. The TypeScript package
# replays the same recordings.
FIXTURES = Path(__file__).parents[3] / "packages" / "claude-agent-sdk" / "tests" / "fixtures"

Json = dict[str, Any]


def recorded(name: str) -> list[Json]:
    lines = (FIXTURES / f"{name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line]


@pytest.fixture(autouse=True)
def isolate_sdk(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    instrument_claude_agent_sdk()
    yield
    uninstrument_claude_agent_sdk()
    telemetry_dev.shutdown()


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    telemetry_dev.init(
        span_exporter=exporter,
        export_mode="immediate",
        service_name="t",
        environment="test",
        log_level="silent",
        disable_atexit=True,
    )
    return exporter


Script = Callable[["FakeCLI"], Awaitable[None]]


class FakeCLI(Transport):
    """A transport that runs ``script`` in place of Claude Code. The script reads the user messages
    the SDK writes, sends messages in Claude Code's wire format, and sends control requests, such
    as a permission prompt or an SDK MCP tool call; control requests of the SDK get an empty
    success."""

    def __init__(self, script: Script) -> None:
        self._script = script
        self._out_send, self._out = anyio.create_memory_object_stream[Json](1000)
        self._users_send, self._users = anyio.create_memory_object_stream[Json](1000)
        self._answers: dict[str, asyncio.Future[Json]] = {}
        self._task: asyncio.Task[None] | None = None
        self.requests: list[str] = []
        self.users: list[Json] = []

    async def connect(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        async with self._out_send:
            await self._script(self)

    async def write(self, data: str) -> None:
        for line in data.splitlines():
            message: Json = json.loads(line)
            if message["type"] == "control_request":
                self.requests.append(message["request"]["subtype"])
                await self.send(
                    {
                        "type": "control_response",
                        "response": {
                            "subtype": "success",
                            "request_id": message["request_id"],
                            "response": {},
                        },
                    }
                )
            elif message["type"] == "control_response":
                response = message["response"]
                self._answers.pop(response["request_id"]).set_result(response)
            elif message["type"] == "user":
                self.users.append(message)
                await self._users_send.send(message)

    def read_messages(self) -> AsyncIterator[Json]:
        return self._read()

    async def _read(self) -> AsyncIterator[Json]:
        async with self._out:
            async for message in self._out:
                yield message

    async def close(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        pass

    async def next_user(self) -> Json:
        return await self._users.receive()

    async def send(self, *messages: Json) -> None:
        for message in messages:
            await self._out_send.send(message)

    async def send_all(self, messages: Iterable[Json]) -> None:
        await self.send(*messages)

    async def request(self, request: Json) -> Json:
        """A control request of Claude Code, and the SDK's answer."""
        request_id = f"cli_{len(self._answers)}_{request['subtype']}"
        answer = asyncio.get_running_loop().create_future()
        self._answers[request_id] = answer
        await self.send({"type": "control_request", "request_id": request_id, "request": request})
        return await answer


def spans_named(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [span for span in exporter.get_finished_spans() if span.name == name]


def only(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    matches = spans_named(exporter, name)
    assert [span.name for span in matches] == [name]
    return matches[0]


def parent_of(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent is not None else None


def id_of(span: ReadableSpan) -> int:
    context = span.context
    assert context is not None
    return context.span_id


def attr_json(span: ReadableSpan, key: str) -> Any:
    attributes = span.attributes or {}
    return json.loads(str(attributes[key]))
