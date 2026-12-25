from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Sequence
from typing import Any, cast

import httpx2 as httpx
import pytest
from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    OpenAIResponsesModel,
    Runner,
    add_trace_processor,
    agent_span,
    custom_span,
    function_span,
    function_tool,
    response_span,
    task_span,
    trace,
)
from agents.run_config import RunConfig
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.capabilities import Shell
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient
from agents.tracing import SpanError, TracingProcessor
from conftest import MakeProcessor
from openai import AsyncOpenAI
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, Field, field_serializer

import telemetry_dev_openai_agents

Json = dict[str, Any]

USAGE: Json = {
    "input_tokens": 10,
    "output_tokens": 2,
    "total_tokens": 12,
    "input_tokens_details": {"cached_tokens": 4},
    "output_tokens_details": {"reasoning_tokens": 1},
}

MESSAGE: Json = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "done", "annotations": []}],
}


def response(output: list[Json]) -> Json:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": output,
        "usage": USAGE,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def function_call(name: str, args: Json, call_id: str) -> Json:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(args),
        "status": "completed",
    }


def client(bodies: Sequence[Json | str], status: int = 200) -> AsyncOpenAI:
    """An OpenAI client whose requests get the given bodies in order; a string is an SSE stream."""
    queue = list(bodies)

    def handler(request: httpx.Request) -> httpx.Response:
        body = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(body, str):
            return httpx.Response(status, text=body, headers={"content-type": "text/event-stream"})
        return httpx.Response(status, json=body)

    return AsyncOpenAI(
        api_key="sk-test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def responses_model(*outputs: list[Json]) -> OpenAIResponsesModel:
    return OpenAIResponsesModel("gpt-6-luna", client([response(o) for o in outputs]))


def named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [span for span in spans if span.name == name]


def one(spans: Sequence[ReadableSpan], name: str) -> ReadableSpan:
    [span] = named(spans, name)
    return span


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def parent_of(spans: Sequence[ReadableSpan], span: ReadableSpan) -> ReadableSpan:
    assert span.parent is not None
    [parent] = [s for s in spans if s.context and s.context.span_id == span.parent.span_id]
    return parent


@function_tool
async def lookup(city: str) -> str:
    """Look up the weather of a city."""
    # The first call of a test finishes last, so tool spans end in a different order than the
    # model listed their calls.
    await asyncio.sleep(0.05 if city == "Lisbon" else 0)
    return f"sunny in {city}"


async def test_tool_calls_nest_under_their_agent_with_their_call_ids(make: MakeProcessor) -> None:
    _, exporter = make()
    # Two calls of one tool: each tool span takes the call id of the call with its arguments.
    model = responses_model(
        [
            function_call("lookup", {"city": "Lisbon"}, "call_b"),
            function_call("lookup", {"city": "Accra"}, "call_a"),
        ],
        [MESSAGE],
    )

    await Runner.run(Agent(name="assistant", model=model, tools=[lookup]), "go")

    spans = exporter.get_finished_spans()
    agent = one(spans, "invoke_agent assistant")
    assert attrs(agent)["gen_ai.agent.name"] == "assistant"
    assert attrs(agent)["openai_agents.agent.tools"] == ("lookup",)
    tools = named(spans, "execute_tool lookup")
    by_call = {attrs(t)["gen_ai.tool.call.id"]: attrs(t)["gen_ai.tool.call.result"] for t in tools}
    assert by_call == {"call_a": "sunny in Accra", "call_b": "sunny in Lisbon"}
    for tool in tools:
        assert parent_of(spans, parent_of(spans, tool)) == agent
    root = one(spans, "Agent workflow")
    assert root.parent is None
    assert len({s.context.trace_id for s in spans if s.context}) == 1


async def test_only_model_call_spans_carry_token_usage(make: MakeProcessor) -> None:
    _, exporter = make()

    await Runner.run(Agent(name="assistant", model=responses_model([MESSAGE])), "go")

    spans = exporter.get_finished_spans()
    with_usage = [s for s in spans if "gen_ai.usage.input_tokens" in attrs(s)]
    assert [s.name for s in with_usage] == ["chat gpt-6-luna"]
    chat = attrs(with_usage[0])
    assert chat["gen_ai.operation.name"] == "chat"
    assert chat["gen_ai.response.id"] == "resp_1"
    assert (
        chat["gen_ai.usage.input_tokens"],
        chat["gen_ai.usage.output_tokens"],
        chat["gen_ai.usage.cache_read.input_tokens"],
        chat["gen_ai.usage.reasoning.output_tokens"],
    ) == (10, 2, 4, 1)


async def test_chat_completions_calls_carry_model_usage_and_call_ids(
    make: MakeProcessor,
) -> None:
    _, exporter = make()

    def completion(message: Json) -> Json:
        return {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "total_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 2},
            },
        }

    tool_call = {
        "id": "call_cc",
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"city": "Accra"})},
    }
    model = OpenAIChatCompletionsModel(
        "gpt-6-luna",
        client(
            [
                completion({"role": "assistant", "content": None, "tool_calls": [tool_call]}),
                completion({"role": "assistant", "content": "done"}),
            ]
        ),
    )

    await Runner.run(Agent(name="assistant", model=model, tools=[lookup]), "go")

    spans = exporter.get_finished_spans()
    chats = named(spans, "chat gpt-6-luna")
    assert len(chats) == 2
    assert attrs(chats[0])["gen_ai.usage.input_tokens"] == 7
    assert attrs(chats[0])["gen_ai.usage.cache_read.input_tokens"] == 2
    assert attrs(one(spans, "execute_tool lookup"))["gen_ai.tool.call.id"] == "call_cc"


async def test_a_run_that_raises_exports_its_root_and_the_error(make: MakeProcessor) -> None:
    _, exporter = make()
    model = OpenAIResponsesModel(
        "gpt-6-luna",
        client([{"error": {"message": "bad", "type": "invalid_request_error"}}], status=400),
    )

    with pytest.raises(Exception, match="bad"):
        await Runner.run(Agent(name="assistant", model=model), "go")

    spans = exporter.get_finished_spans()
    one(spans, "Agent workflow")
    agent = one(spans, "invoke_agent assistant")
    assert agent.status.status_code == StatusCode.ERROR
    assert attrs(agent)["error.type"] == "Error"


async def test_a_sandbox_command_records_its_exit_code_without_an_error(
    make: MakeProcessor,
) -> None:
    _, exporter = make()
    model = responses_model(
        [function_call("exec_command", {"cmd": "sh -c 'exit 3'"}, "call_1")], [MESSAGE]
    )
    agent = SandboxAgent(name="coder", model=model, instructions="run", capabilities=[Shell()])

    await Runner.run(
        agent,
        "go",
        run_config=RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient())),
    )

    spans = exporter.get_finished_spans()
    tool = one(spans, "execute_tool exec_command")
    assert attrs(tool)["process.exit.code"] == 3
    assert attrs(tool)["gen_ai.tool.call.id"] == "call_1"
    created = attrs(one(spans, "sandbox.create_session"))
    assert created["sandbox.operation"] == "create_session"
    # Every span of the agent from its sandbox session on says where it ran.
    for name in ("sandbox.create_session", "execute_tool exec_command", "invoke_agent coder"):
        assert attrs(one(spans, name))["sandbox.provider"] == "unix_local", name
    assert "sandbox.id" not in attrs(tool)


class _IdClient(UnixLocalSandboxClient):
    """A local client whose sandbox gets its id only when the session starts, as Modal's and
    Vercel's do."""

    def __init__(self, sandbox_id: str = "sbx_test") -> None:
        super().__init__()
        self._sandbox_id = sandbox_id

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        session = await super().create(*args, **kwargs)
        start = session.start

        async def started() -> None:
            await start()
            # Replaces the state object, as the Agents SDK does for a run_as user, so only a
            # reader of the session's current state sees the id.
            state = session.state.model_copy()
            object.__setattr__(state, "sandbox_id", self._sandbox_id)
            session.state = state

        object.__setattr__(session, "start", started)
        shutdown = session.shutdown

        async def shut_down() -> None:
            # Modal clears its id when it shuts down, inside the sandbox.shutdown span.
            object.__setattr__(session.state, "sandbox_id", None)
            await shutdown()

        object.__setattr__(session, "shutdown", shut_down)
        return session


class _DataSpy(TracingProcessor):
    """Records the data of every Agents span, as another trace processor sees it."""

    def __init__(self) -> None:
        # Kept and read after the run, as an exporter that batches spans reads them, so a write
        # to the span data by any processor, including ours after this one, would show.
        self.ended: list[Any] = []

    def on_trace_start(self, trace: Any) -> None: ...
    def on_trace_end(self, trace: Any) -> None: ...
    def on_span_start(self, span: Any) -> None: ...
    def on_span_end(self, span: Any) -> None:
        self.ended.append(span)

    def shutdown(self) -> None: ...
    def force_flush(self) -> None: ...


async def test_an_instrumented_clients_sandbox_id_reaches_spans_but_not_the_agents_data(
    make: MakeProcessor,
) -> None:
    _, exporter = make()
    spy = _DataSpy()
    add_trace_processor(spy)
    model = responses_model([function_call("exec_command", {"cmd": "true"}, "call_1")], [MESSAGE])
    agent = SandboxAgent(name="coder", model=model, instructions="run", capabilities=[Shell()])
    sandbox_client = telemetry_dev_openai_agents.instrument_sandbox_client(_IdClient())

    await Runner.run(
        agent, "go", run_config=RunConfig(sandbox=SandboxRunConfig(client=sandbox_client))
    )

    spans = exporter.get_finished_spans()
    # The create span ends before the session starts, so only the spans after it know the id.
    for name in ("execute_tool exec_command", "invoke_agent coder", "sandbox.shutdown"):
        assert attrs(one(spans, name))["sandbox.id"] == "sbx_test", name
    seen = [json.dumps(span.export(), default=str) for span in spy.ended]
    assert seen
    assert not any("sbx_test" in data for data in seen)


async def test_runs_of_one_agent_in_one_trace_each_keep_their_own_sandbox_id(
    make: MakeProcessor,
) -> None:
    _, exporter = make()

    async def run(command: str, call_id: str, sandbox_id: str) -> None:
        model = responses_model(
            [function_call("exec_command", {"cmd": command}, call_id)], [MESSAGE]
        )
        agent = SandboxAgent(name="coder", model=model, instructions="run", capabilities=[Shell()])
        client = telemetry_dev_openai_agents.instrument_sandbox_client(_IdClient(sandbox_id))
        await Runner.run(agent, "go", run_config=RunConfig(sandbox=SandboxRunConfig(client=client)))

    # The first command ends after the second run has opened its sandbox, so a sandbox kept per
    # agent name for the whole trace would give it the second run's id.
    with trace("two runs"):
        await asyncio.gather(run("sleep 0.3", "call_a", "sbx_a"), run("true", "call_b", "sbx_b"))

    tools = named(exporter.get_finished_spans(), "execute_tool exec_command")
    assert {attrs(t)["gen_ai.tool.call.id"]: attrs(t)["sandbox.id"] for t in tools} == {
        "call_a": "sbx_a",
        "call_b": "sbx_b",
    }


def test_a_model_call_that_ran_a_hosted_tool_records_its_container(make: MakeProcessor) -> None:
    _, exporter = make()
    output: list[dict[str, Any]] = [
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {"type": "code_interpreter_call", "id": "ci_1", "container_id": "cntr_1"},
    ]
    with trace("hosted"):
        with agent_span(name="coder"):
            with custom_span(
                "sandbox.create_session", data={"agent_name": "coder", "backend_id": "unix_local"}
            ):
                pass
            with response_span(response=cast(Any, {"id": "resp_ci", "output": output})):
                pass

    spans = exporter.get_finished_spans()
    assert attrs(one(spans, "chat"))["sandbox.provider"] == "openai"
    assert attrs(one(spans, "chat"))["sandbox.id"] == "cntr_1"
    assert attrs(one(spans, "invoke_agent coder"))["sandbox.provider"] == "unix_local"


def test_a_cleanup_span_without_an_agent_ancestor_gets_its_agents_sandbox(
    make: MakeProcessor,
) -> None:
    _, exporter = make()
    with trace("cleanup"):
        with task_span("run"):
            with custom_span(
                "sandbox.create_session", data={"agent_name": "coder", "backend_id": "unix_local"}
            ):
                pass
            # Cleanup runs under the run's task span after the agent span ended.
            with custom_span("sandbox.shutdown", data={"agent_name": "coder"}):
                pass

    shutdown = attrs(one(exporter.get_finished_spans(), "sandbox.shutdown"))
    assert shutdown["sandbox.provider"] == "unix_local"


def test_a_sandbox_exec_that_exits_non_zero_is_not_an_error(make: MakeProcessor) -> None:
    _, exporter = make()
    # The sandbox session marks an exec that exits non-zero as failed; one that raised has no
    # exit code and stays an error.
    with trace("sandbox"):
        with custom_span(
            "sandbox.exec", data={"process.exit.code": 1, "sandbox.backend": "unix_local"}
        ) as exited:
            exited.set_error(SpanError(message="unsuccessful result", data={"exit_code": 1}))
        with custom_span("sandbox.exec", data={"error.type": "ExecTimeoutError"}) as raised:
            raised.set_error(SpanError(message="timed out", data={}))

    exited_span, raised_span = named(exporter.get_finished_spans(), "sandbox.exec")
    assert attrs(exited_span)["process.exit.code"] == 1
    # No create span came first, as for a session the caller passed to the run.
    assert attrs(exited_span)["sandbox.provider"] == "unix_local"
    assert exited_span.status.status_code != StatusCode.ERROR
    assert raised_span.status.status_code == StatusCode.ERROR
    assert attrs(raised_span)["error.type"] == "ExecTimeoutError"


async def test_with_capture_off_no_attribute_holds_content(make: MakeProcessor) -> None:
    _, exporter = make(capture_input=False, capture_output=False)
    model = responses_model([function_call("lookup", {"city": "Accra"}, "call_1")], [MESSAGE])

    await Runner.run(Agent(name="assistant", model=model, tools=[lookup]), "go")

    spans = exporter.get_finished_spans()
    values = json.dumps([attrs(s) for s in spans], default=str)
    assert "Accra" not in values
    assert "done" not in values
    assert attrs(one(spans, "execute_tool lookup"))["gen_ai.tool.call.id"] == "call_1"


def test_a_flush_ends_idle_roots_at_their_last_span_only(make: MakeProcessor) -> None:
    processor, exporter = make()
    idle, busy = trace("idle"), trace("busy")
    idle.start()
    busy.start()
    with custom_span("step", parent=idle):
        pass
    open_span = custom_span("running", parent=busy)
    open_span.start()

    processor.force_flush()

    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["step", "idle"]
    assert one(spans, "idle").end_time == one(spans, "step").end_time
    open_span.finish()
    busy.finish()


def test_past_the_trace_cap_the_least_recently_active_root_is_ended(
    make: MakeProcessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(telemetry_dev_openai_agents, "MAX_TRACES", 2)
    _, exporter = make()
    first, second = trace("first"), trace("second")
    first.start()
    second.start()
    # A span of the first trace makes the second the least recently active.
    with custom_span("step", parent=first):
        pass

    trace("third").start()

    assert [s.name for s in exporter.get_finished_spans()] == ["step", "second"]


def test_a_span_after_its_trace_ended_nests_under_its_root(make: MakeProcessor) -> None:
    _, exporter = make()
    with trace("done") as finished:
        pass
    with custom_span("late", parent=finished):
        pass

    spans = exporter.get_finished_spans()
    assert parent_of(spans, one(spans, "late")) == one(spans, "done")


def chat_stream(*deltas: Json) -> str:
    """A streamed Chat Completion: one chunk per delta, a finish chunk, then a usage chunk."""
    chunks: list[Json] = [
        {
            "id": "chatcmpl_s",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        for delta, finish in [*((d, None) for d in deltas), ({}, "stop")]
    ]
    chunks.append(
        {
            "id": "chatcmpl_s",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-6-luna",
            "choices": [],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        }
    )
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


async def test_streamed_chat_completions_calls_carry_call_ids(make: MakeProcessor) -> None:
    _, exporter = make()
    tool_call = {
        "index": 0,
        "id": "call_s",
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"city": "Accra"})},
    }
    model = OpenAIChatCompletionsModel(
        "gpt-6-luna",
        client(
            [
                chat_stream({"role": "assistant", "tool_calls": [tool_call]}),
                chat_stream({"role": "assistant", "content": "done"}),
            ]
        ),
    )

    result = Runner.run_streamed(Agent(name="assistant", model=model, tools=[lookup]), "go")
    async for _ in result.stream_events():
        pass

    spans = exporter.get_finished_spans()
    assert attrs(one(spans, "execute_tool lookup"))["gen_ai.tool.call.id"] == "call_s"
    assert attrs(named(spans, "chat gpt-6-luna")[0])["gen_ai.response.model"] == "gpt-6-luna"


async def test_without_sensitive_data_no_content_is_sent_as_null(make: MakeProcessor) -> None:
    _, exporter = make()
    model = responses_model([function_call("lookup", {"city": "Accra"}, "call_1")], [MESSAGE])

    await Runner.run(
        Agent(name="assistant", model=model, tools=[lookup]),
        "go",
        run_config=RunConfig(trace_include_sensitive_data=False),
    )

    spans = exporter.get_finished_spans()
    assert [k for s in spans for k, v in attrs(s).items() if v == "null"] == []
    assert attrs(one(spans, "execute_tool lookup"))["gen_ai.tool.name"] == "lookup"


class Export(BaseModel):
    name: str
    data: bytes
    token: str = Field(exclude=True)


@function_tool
async def export() -> Export:
    """Export the report."""
    return Export(name="q3", data=b"\xff", token="secret")


async def test_a_tool_result_that_json_rejects_keeps_its_span_and_fields(
    make: MakeProcessor,
) -> None:
    _, exporter = make()
    model = responses_model([function_call("export", {}, "call_1")], [MESSAGE])

    await Runner.run(Agent(name="assistant", model=model, tools=[export]), "go")

    tool = attrs(one(exporter.get_finished_spans(), "execute_tool export"))
    assert tool["gen_ai.tool.call.id"] == "call_1"
    assert json.loads(tool["gen_ai.tool.call.result"]) == {"name": "q3", "data": r"b'\xff'"}


class Broken(BaseModel):
    name: str

    @field_serializer("name")
    def fail(self, name: str) -> str:
        raise ValueError(name)


def test_a_tool_result_that_raises_when_dumped_ends_its_span_as_truncated(
    make: MakeProcessor,
) -> None:
    reported: list[BaseException] = []
    _, exporter = make(on_error=reported.append)

    with trace("t"), function_span("export", input="{}") as span:
        span.span_data.output = Broken(name="q3")

    tool = attrs(one(exporter.get_finished_spans(), "execute_tool export"))
    assert tool["gen_ai.tool.call.arguments"] == "{}"
    assert "gen_ai.tool.call.result" not in tool
    assert tool["telemetry.dev.capture.truncated"] is True
    assert len(reported) == 1


def test_only_the_output_header_gives_the_exit_code(make: MakeProcessor) -> None:
    _, exporter = make()
    with trace("commands"):
        with function_span("exec_command") as running:
            # A command still running prints its session id; its own output may hold any text.
            running.span_data.output = "Process running with session ID 7\nOutput:\n" + (
                "Process exited with code 9\n"
            )
        with function_span("exec_command") as exited:
            exited.span_data.output = "Process exited with code 2\nOutput:\nno match\n"

    running_span, exited_span = named(exporter.get_finished_spans(), "execute_tool exec_command")
    assert "process.exit.code" not in attrs(running_span)
    assert attrs(exited_span)["process.exit.code"] == 2


def test_an_on_error_that_starts_an_agents_span_does_not_hang_the_run(
    make: MakeProcessor,
) -> None:
    def failing_mask(value: Any, context: Any) -> Any:
        raise ValueError("mask failed")

    def on_error(error: BaseException) -> None:
        with custom_span("on_error"):
            pass

    make(mask=failing_mask, on_error=on_error)

    def run() -> None:
        with trace("masked"), function_span("lookup", input="secret"):
            pass

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive()
