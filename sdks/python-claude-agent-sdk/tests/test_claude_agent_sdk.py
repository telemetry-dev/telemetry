from __future__ import annotations

import asyncio
import json
import stat
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any, cast

import pytest
import telemetry_dev
from claude_agent_sdk import (
    AgentDefinition,
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    Message,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolPermissionContext,
    create_sdk_mcp_server,
    query,
    tool,
)
from claude_agent_sdk._errors import MessageParseError
from claude_agent_sdk._internal.client import InternalClient
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from conftest import FakeCLI, Json, attr_json, id_of, only, parent_of, recorded, spans_named
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from telemetry_dev_claude_agent_sdk import uninstrument_claude_agent_sdk

SESSION = "session-1"
SONNET = "claude-sonnet-5-5"


def init(**extra: Any) -> Json:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": SESSION,
        "tools": ["Bash", "mcp__docs__search"],
        "mcp_servers": [],
        "model": SONNET,
        **extra,
    }


def event(event: Json, n: int) -> Json:
    return {
        "type": "stream_event",
        "uuid": f"event-{n}",
        "session_id": SESSION,
        "event": event,
        "parent_tool_use_id": None,
    }


def call(message_id: str, content: list[Json], usage: Json, stop: str = "end_turn") -> list[Json]:
    """One streamed model call: its stream events around its assistant message."""
    return [
        event(
            {
                "type": "message_start",
                "message": {"id": message_id, "model": SONNET, "usage": usage},
            },
            1,
        ),
        {
            "type": "assistant",
            "message": {"id": message_id, "model": SONNET, "role": "assistant", "content": content},
            "parent_tool_use_id": None,
            "session_id": SESSION,
        },
        event(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop},
                "usage": {"output_tokens": 5},
            },
            2,
        ),
        event({"type": "message_stop"}, 3),
    ]


def tool_use(tool_use_id: str, name: str, tool_input: Json) -> Json:
    return {"type": "tool_use", "id": tool_use_id, "name": name, "input": tool_input}


def tool_result(tool_use_id: str, content: str, is_error: bool = False) -> Json:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                    "is_error": is_error,
                }
            ],
        },
        "parent_tool_use_id": None,
        "session_id": SESSION,
    }


def result(model_usage: Json | None = None, **extra: Any) -> Json:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 1,
        "duration_api_ms": 1,
        "num_turns": 1,
        "session_id": SESSION,
        "result": "done",
        "stop_reason": "end_turn",
        "total_cost_usd": 0.01,
        "usage": {},
        "modelUsage": model_usage or {},
        "permission_denials": [],
        **extra,
    }


def model_usage(input_tokens: int, output_tokens: int) -> Json:
    return {SONNET: {"inputTokens": input_tokens, "outputTokens": output_tokens}}


async def one_message(text: str, **extra: Any) -> AsyncIterator[Json]:
    yield {"type": "user", "message": {"role": "user", "content": text}, **extra}


async def drain(messages: AsyncIterator[Message]) -> list[Message]:
    return [message async for message in messages]


def usage_of(span: ReadableSpan) -> tuple[Any, Any]:
    attributes = span.attributes or {}
    return attributes.get("gen_ai.usage.input_tokens"), attributes.get("gen_ai.usage.output_tokens")


def usage_spans(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [
        span
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("claude_agent_sdk.usage_only") is True
    ]


@pytest.mark.parametrize("partial", [False, True])
async def test_recorded_turn_has_chat_spans_with_stream_tokens_and_a_usage_span(
    exporter: InMemorySpanExporter,
    partial: bool,
) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send_all(recorded("builtin"))

    seen = await drain(
        query(
            prompt="Run `echo hi` with Bash, then say done.",
            options=ClaudeAgentOptions(system_prompt="Be brief.", include_partial_messages=partial),
            transport=FakeCLI(claude),
        )
    )
    turn = only(exporter, "invoke_agent")
    chats = [
        span
        for span in spans_named(exporter, "chat claude-haiku-5-5")
        if span not in usage_spans(exporter)
    ]

    assert any(isinstance(message, StreamEvent) for message in seen) == partial
    assert isinstance(seen[-1], ResultMessage)
    # From the message_start and message_delta events of each call, cache reads included.
    assert [usage_of(chat) for chat in chats] == [(2 + 15_714, 74), (2 + 531 + 15_714, 3)]
    # modelUsage holds 6 input, 96 output, 15,714 cache read, and 17,593 cache creation tokens;
    # the two calls hold 4, 77, 15,714, and 16,245 of them.
    assert [usage_of(span) for span in usage_spans(exporter)] == [(2 + 1_348, 19)]
    tool_span = only(exporter, "execute_tool Bash")
    assert (tool_span.attributes or {})["gen_ai.tool.call.result"] == "hi"
    assert parent_of(tool_span) == id_of(turn)
    # Children keep the session of their turn, from Claude Code's session ID.
    session = "f1792535-b5e1-4857-85f0-e85e7664a9ad"
    assert (tool_span.attributes or {})["gen_ai.conversation.id"] == session
    assert attr_json(turn, "gen_ai.input.messages") == [
        {"role": "user", "content": "Run `echo hi` with Bash, then say done."}
    ]
    assert (turn.attributes or {})[
        "gen_ai.conversation.id"
    ] == "f1792535-b5e1-4857-85f0-e85e7664a9ad"
    first = chats[0].attributes or {}
    assert first["gen_ai.system_instructions"] == "Be brief."
    assert {"type": "function", "name": "Bash"} in json.loads(str(first["gen_ai.tool.definitions"]))
    assert first["gen_ai.response.finish_reasons"] == ("tool_use",)
    # The second call sees the prompt, the first reply, and the tool result.
    assert [m["role"] for m in attr_json(chats[1], "gen_ai.input.messages")] == [
        "user",
        "assistant",
        "user",
    ]

    history = attr_json(chats[1], "gen_ai.input.messages")
    tool_result_block = history[2]["content"][0]
    assert tool_result_block["content"] == "hi"
    assert tool_result_block["tool_use_id"] == history[1]["content"][0]["id"]


@pytest.mark.parametrize("forward", [False, True])
async def test_recorded_foreground_subagent_nests_under_its_agent_tool_call(
    exporter: InMemorySpanExporter,
    forward: bool,
) -> None:
    messages = recorded("subagent")

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send_all(messages)

    seen = await drain(
        query(
            prompt="Review it.",
            options=ClaudeAgentOptions(forward_subagent_text=forward),
            transport=FakeCLI(claude),
        )
    )
    subagent = only(exporter, "invoke_agent reviewer")
    sub_chats = [
        span
        for span in exporter.get_finished_spans()
        if parent_of(span) == id_of(subagent) and span.name.startswith("chat ")
    ]

    assert parent_of(subagent) == id_of(only(exporter, "execute_tool Agent"))
    assert len(sub_chats) == 1
    # Subagent calls have no stream events: their tokens go on the usage span only.
    assert usage_of(sub_chats[0]) == (None, None)
    assert [usage_of(s) for s in usage_spans(exporter)] == [(13567, 153)]
    subagent_replies = [
        message
        for message in seen
        if isinstance(message, AssistantMessage) and message.parent_tool_use_id is not None
    ]
    if forward:
        assert any(
            isinstance(b, TextBlock) and b.text for reply in subagent_replies for b in reply.content
        )
    else:
        assert not subagent_replies
    assert sum(1 for m in messages if m["type"] == "user" and m["parent_tool_use_id"]) == sum(
        1
        for m in seen
        if type(m).__name__ == "UserMessage" and getattr(m, "parent_tool_use_id", None)
    )


@pytest.mark.parametrize("reset", [False, True])
async def test_recorded_background_subagent_and_the_turn_its_notification_starts(
    exporter: InMemorySpanExporter,
    reset: bool,
) -> None:
    messages = recorded("subagent-background")
    if reset:
        messages.insert(
            0,
            {
                "type": "conversation_reset",
                "new_conversation_id": "new",
                "uuid": "reset",
                "session_id": SESSION,
            },
        )
    uuid = next(m for m in messages if m["type"] == "result")["user_message_uuids"][0]

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send_all(messages)

    async def prompt() -> AsyncIterator[Json]:
        yield {
            "type": "user",
            "uuid": uuid,
            "message": {"role": "user", "content": "Start the reviewer in the background."},
            "parent_tool_use_id": None,
        }

    await drain(query(prompt=prompt(), transport=FakeCLI(claude)))
    turns = spans_named(exporter, "invoke_agent")
    subagent = only(exporter, "invoke_agent reviewer")

    # No turn opens for the subagent's reply, which arrives after the first result.
    assert sorted(str((t.attributes or {})["claude_agent_sdk.turn.origin"]) for t in turns) == [
        "task-notification",
        "user",
    ]
    assert parent_of(subagent) == id_of(only(exporter, "execute_tool Agent"))
    assert "the cat" in str((subagent.attributes or {})["gen_ai.output.messages"])
    assert subagent.start_time is not None and subagent.end_time is not None
    assert subagent.start_time <= subagent.end_time


async def test_recorded_rule_denial_is_a_decision_not_a_failure(
    exporter: InMemorySpanExporter,
) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send_all(recorded("rule-denied"))

    await drain(query(prompt="Run `rm -rf ./nothing` with Bash.", transport=FakeCLI(claude)))
    span = only(exporter, "execute_tool Bash")

    assert span.status.status_code != StatusCode.ERROR
    assert (span.attributes or {})["claude_agent_sdk.permission.decision"] == "deny"
    assert (span.attributes or {})["claude_agent_sdk.permission.source"] == "subcommandResults"


async def test_can_use_tool_decisions_go_on_the_tool_spans(exporter: InMemorySpanExporter) -> None:
    async def can_use_tool(name: str, tool_input: Json, context: ToolPermissionContext) -> Any:
        if tool_input["command"] == "ls":
            return PermissionResultAllow()
        return PermissionResultDeny(message="Not on this machine.")

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(
            init(),
            *call(
                "msg_1",
                [
                    tool_use("toolu_ls", "Bash", {"command": "ls"}),
                    tool_use("toolu_rm", "Bash", {"command": "rm x"}),
                ],
                {"input_tokens": 10},
                stop="tool_use",
            ),
        )
        for tool_use_id, command in (("toolu_ls", "ls"), ("toolu_rm", "rm x")):
            await cli.request(
                {
                    "subtype": "can_use_tool",
                    "tool_name": "Bash",
                    "input": {"command": command},
                    "tool_use_id": tool_use_id,
                }
            )
        await cli.send(
            tool_result("toolu_ls", "a.txt"),
            tool_result("toolu_rm", "Not on this machine.", is_error=True),
            *call("msg_2", [{"type": "text", "text": "done"}], {"input_tokens": 20}),
            result(model_usage(30, 10)),
        )

    async def prompt() -> AsyncIterator[Json]:
        yield {
            "type": "user",
            "message": {"role": "user", "content": "Tidy up."},
            "parent_tool_use_id": None,
        }

    await drain(
        query(
            prompt=prompt(),
            options=ClaudeAgentOptions(can_use_tool=can_use_tool),
            transport=FakeCLI(claude),
        )
    )
    by_id = {
        (s.attributes or {})["gen_ai.tool.call.id"]: s
        for s in spans_named(exporter, "execute_tool Bash")
    }

    allowed, denied = by_id["toolu_ls"], by_id["toolu_rm"]
    assert (allowed.attributes or {})["claude_agent_sdk.permission.decision"] == "allow"
    assert (allowed.attributes or {})["claude_agent_sdk.permission.source"] == "can_use_tool"
    assert denied.status.status_code != StatusCode.ERROR
    assert (denied.attributes or {})["claude_agent_sdk.permission.decision"] == "deny"
    assert (denied.attributes or {})["claude_agent_sdk.permission.reason"] == "Not on this machine."


async def test_client_turns_nest_under_the_span_of_their_query_and_count_tokens_once(
    exporter: InMemorySpanExporter,
) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(
            init(),
            *call("msg_1", [{"type": "text", "text": "Hi."}], {"input_tokens": 10}),
            result(model_usage(10 + 7, 5 + 3)),
        )
        await cli.next_user()
        await cli.send(
            *call("msg_2", [{"type": "text", "text": "Bye."}], {"input_tokens": 20}),
            # A running total: the second turn spent 20 input and 5 output tokens in its call,
            # and 4 more input tokens that no call recorded.
            result(model_usage(17 + 20 + 4, 8 + 5)),
        )

    requests: list[int] = []
    async with ClaudeSDKClient(transport=FakeCLI(claude)) as client:
        with telemetry_dev.start_span("first request") as first:
            requests.append(first.span.get_span_context().span_id)
            await client.query("Hello")
        async for message in client.receive_response():
            # Stopping early ends no turn: the next read goes on with the same turn.
            if isinstance(message, AssistantMessage):
                break
        await drain(client.receive_response())
        with telemetry_dev.start_span("second request") as second:
            requests.append(second.span.get_span_context().span_id)
            await client.query("Goodbye")
        await drain(client.receive_response())

    turns = spans_named(exporter, "invoke_agent")
    assert [parent_of(turn) for turn in turns] == requests
    assert [attr_json(turn, "gen_ai.input.messages")[0]["content"] for turn in turns] == [
        "Hello",
        "Goodbye",
    ]
    assert all(
        (turn.attributes or {}).get("claude_agent_sdk.turn.cancelled") is None for turn in turns
    )
    assert [usage_of(span) for span in usage_spans(exporter)] == [(7, 3), (4, 0)]
    assert [
        usage_of(s)
        for s in spans_named(exporter, f"chat {SONNET}")
        if s not in usage_spans(exporter)
    ] == [(10, 5), (20, 5)]


@pytest.mark.parametrize("explicit", [True, False])
async def test_client_prompts_sent_before_a_read_start_their_own_turns(
    exporter: InMemorySpanExporter,
    explicit: bool,
) -> None:
    async def claude(cli: FakeCLI) -> None:
        first, second = await cli.next_user(), await cli.next_user()
        reply = {"type": "text", "text": "Ok."}
        answer = call("msg_1", [reply], {})
        for message in answer:
            message["user_message_uuids"] = [first["uuid"]]
        await cli.send(
            init(), event({"type": "ping"}, 0), *answer, result(user_message_uuids=[first["uuid"]])
        )
        # An older CLI names the prompt only in user_message_uuid.
        answer = call("msg_2", [reply], {})
        for message in answer:
            message["user_message_uuid"] = second["uuid"]
        await cli.send(*answer, result(user_message_uuid=second["uuid"]))
        c = await cli.next_user()
        await cli.send(
            result(
                subtype="error_max_turns",
                is_error=True,
                errors=["Max turns"],
                user_message_uuids=[c["uuid"]],
            )
        )
        d = await cli.next_user()
        answer = call("msg_4", [tool_use("toolu_1", "Bash", {"command": "sleep 9"})], {})
        for message in answer:
            message["user_message_uuids"] = [d["uuid"]]
        await cli.send(*answer)

    requests: list[int] = []
    async with ClaudeSDKClient(transport=FakeCLI(claude)) as client:
        with telemetry_dev.start_span("request A") as request:
            requests.append(request.span.get_span_context().span_id)
            await client.query("A")
        with telemetry_dev.start_span("request B") as request:
            requests.append(request.span.get_span_context().span_id)
            await client.query(one_message("B", uuid="prompt-b") if explicit else "B")
        first = (await drain(client.receive_response()))[-1]
        second = (await drain(client.receive_response()))[-1]
        assert isinstance(first, ResultMessage) and first.user_message_uuids is None
        assert isinstance(second, ResultMessage) and second.user_message_uuid == (
            "prompt-b" if explicit else None
        )
        # An interrupt between turns cancels nothing: the next turn's failure stays a failure.
        await client.interrupt()
        await client.query("C")
        await drain(client.receive_response())
        await client.query("D")
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                break
        # Disconnecting during turn D cancels it.

    a, b, c, d = spans_named(exporter, "invoke_agent")
    assert [parent_of(a), parent_of(b)] == requests
    inputs = [attr_json(turn, "gen_ai.input.messages")[0]["content"] for turn in (a, b, c, d)]
    assert inputs == list("ABCD")
    assert c.status.status_code == StatusCode.ERROR
    assert (c.attributes or {}).get("claude_agent_sdk.turn.cancelled") is None
    assert d.status.status_code != StatusCode.ERROR
    assert (d.attributes or {})["claude_agent_sdk.turn.cancelled"] is True


async def test_a_prompt_taken_in_during_a_turn_joins_its_input(
    exporter: InMemorySpanExporter,
) -> None:
    def naming(messages: list[Json], uuids: list[str]) -> list[Json]:
        for message in messages:
            message["user_message_uuids"] = uuids
        return messages

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        b, c = await cli.next_user(), await cli.next_user()
        reply = [{"type": "text", "text": "Ok."}]
        # Claude Code names the connect prompt, sent without a UUID, by a UUID of its own, and
        # takes B in while the turn runs.
        await cli.send(init(), *naming(call("msg_1", reply, {}), ["cli-a"]))
        await cli.send(*naming(call("msg_2", reply, {}), ["cli-a", b["uuid"]]))
        await cli.send(result(user_message_uuids=["cli-a", b["uuid"]]))
        await cli.send(*naming(call("msg_3", reply, {}), [c["uuid"]]), result())
        await cli.next_user()
        # A frame the SDK cannot parse makes the read fail.
        await cli.send(*naming(call("msg_4", reply, {}), ["cli-d"]), {"type": "assistant"})

    requests: list[int] = []
    client = ClaudeSDKClient(transport=FakeCLI(claude))
    try:
        for prompt in "ABC":
            with telemetry_dev.start_span(f"request {prompt}") as request:
                requests.append(request.span.get_span_context().span_id)
                if prompt == "A":
                    await client.connect("A")
                else:
                    await client.query(prompt)
        await drain(client.receive_response())
        await drain(client.receive_response())
        await client.interrupt()
        await client.query("D")
        with pytest.raises(MessageParseError):
            await drain(client.receive_response())
    finally:
        await client.disconnect()

    ab, c, d = spans_named(exporter, "invoke_agent")
    assert [m["content"] for m in attr_json(ab, "gen_ai.input.messages")] == ["A", "B"]
    assert [m["content"] for m in attr_json(c, "gen_ai.input.messages")] == ["C"]
    assert [parent_of(ab), parent_of(c)] == [requests[0], requests[2]]
    # The interrupt before turn D does not hide its failure.
    assert d.status.status_code == StatusCode.ERROR
    assert (d.attributes or {}).get("claude_agent_sdk.turn.cancelled") is None


async def test_a_prompt_taken_into_a_task_notification_turn_stays_there(
    exporter: InMemorySpanExporter,
) -> None:
    def naming(messages: list[Json], uuids: list[str]) -> list[Json]:
        for message in messages:
            message["user_message_uuids"] = uuids
        return messages

    async def claude(cli: FakeCLI) -> None:
        a = await cli.next_user()
        reply = [{"type": "text", "text": "Ok."}]
        await cli.send(init(), *naming(call("msg_1", reply, {}), [a["uuid"]]))
        await cli.send(result(user_message_uuids=[a["uuid"]]))
        b, c = await cli.next_user(), await cli.next_user()
        # Claude Code starts a turn for a finished background task, which names no prompt until
        # it takes B in.
        notification = {"origin": {"kind": "task-notification"}}
        await cli.send(*call("msg_2", reply, {}))
        await cli.send(*naming(call("msg_3", reply, {}), [b["uuid"]]))
        await cli.send(result(user_message_uuids=[b["uuid"]], **notification))
        await cli.send(*naming(call("msg_4", reply, {}), [c["uuid"]]))
        await cli.send(result(user_message_uuids=[c["uuid"]]))

    c_request = 0
    async with ClaudeSDKClient(transport=FakeCLI(claude)) as client:
        await client.query("A")
        await drain(client.receive_response())
        with telemetry_dev.start_span("request B"):
            await client.query("B")
        with telemetry_dev.start_span("request C") as request:
            c_request = request.span.get_span_context().span_id
            await client.query("C")
        await drain(client.receive_response())
        await drain(client.receive_response())

    _, notified, c = spans_named(exporter, "invoke_agent")
    assert [m["content"] for m in attr_json(notified, "gen_ai.input.messages")] == ["B"]
    assert (notified.attributes or {})["claude_agent_sdk.turn.origin"] == "task-notification"
    # The notification turn did not start from B's request; C's turn did start from C's.
    assert parent_of(notified) is None
    assert [m["content"] for m in attr_json(c, "gen_ai.input.messages")] == ["C"]
    assert parent_of(c) == c_request


async def test_uninstrument_ends_the_open_turn_of_a_connected_client(
    exporter: InMemorySpanExporter,
) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(init(), *call("msg_1", [{"type": "text", "text": "Hi."}], {}))

    class Client(ClaudeSDKClient):
        def __eq__(self, other: object) -> bool:
            return self is other

    async def wait_for_turn() -> None:
        # The worker schedules span completion on the client's loop before returning.
        while not spans_named(exporter, "invoke_agent"):
            await asyncio.sleep(0.01)

    async with Client(transport=FakeCLI(claude)) as client:
        await client.query("Hello")
        async for message in client.receive_messages():
            if isinstance(message, AssistantMessage):
                break
        else:
            pytest.fail("The stream ended before the assistant replied")
        assert not spans_named(exporter, "invoke_agent")
        await asyncio.to_thread(uninstrument_claude_agent_sdk)
        await asyncio.wait_for(wait_for_turn(), timeout=5)
        turn = only(exporter, "invoke_agent")
        assert (turn.attributes or {})["claude_agent_sdk.turn.cancelled"] is True


@pytest.mark.parametrize(
    "options",
    [
        ClaudeAgentOptions(resume=SESSION),
        ClaudeAgentOptions(extra_args={"resume": SESSION}),
        ClaudeAgentOptions(extra_args={f"resume={SESSION}": None}),
    ],
)
async def test_a_resumed_session_does_not_count_the_spend_before_it(
    exporter: InMemorySpanExporter,
    options: ClaudeAgentOptions,
) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        # The first total holds the spend of the earlier session.
        await cli.send(
            init(), *call("msg_1", [], {"input_tokens": 10}), result(model_usage(500, 50))
        )
        await cli.next_user()
        await cli.send(
            *call("msg_2", [], {"input_tokens": 10}), result(model_usage(500 + 10 + 2, 50 + 5))
        )

    async with ClaudeSDKClient(options, transport=FakeCLI(claude)) as client:
        await client.query("Again")
        await drain(client.receive_response())
        await client.query("Once more")
        await drain(client.receive_response())

    assert [usage_of(span) for span in usage_spans(exporter)] == [(2, 0)]


async def test_stopping_a_query_cancels_its_turn_and_a_failed_result_fails_it(
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate a wall clock behind the monotonic epoch used when the turn started.
    monkeypatch.setattr(
        "telemetry_dev_claude_agent_sdk._tracer._EPOCH",
        time.time_ns() - time.monotonic_ns() + 60_000_000_000,
    )

    async def stopped(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(
            init(), *call("msg_1", [tool_use("toolu_1", "Bash", {"command": "sleep 9"})], {})
        )

    stream = InternalClient().process_query(
        prompt="Wait.", options=ClaudeAgentOptions(), transport=FakeCLI(stopped)
    )
    # process_query is an async generator, though the SDK annotates it as an iterator.
    async with aclosing(cast(AsyncGenerator[Message, None], stream)):
        async for message in stream:
            if isinstance(message, AssistantMessage):
                break

    async def failed(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(
            init(), result(subtype="error_max_turns", is_error=True, errors=["Reached max turns"])
        )

    await drain(query(prompt="Loop.", transport=FakeCLI(failed)))
    cancelled, failure = spans_named(exporter, "invoke_agent")
    for turn in (cancelled, failure):
        assert turn.start_time and turn.end_time and turn.start_time <= turn.end_time

    assert cancelled.status.status_code != StatusCode.ERROR
    assert (cancelled.attributes or {})["claude_agent_sdk.turn.cancelled"] is True
    assert only(exporter, "execute_tool Bash").status.status_code != StatusCode.ERROR
    assert failure.status.status_code == StatusCode.ERROR
    assert (failure.attributes or {})["error.type"] == "error_max_turns"


async def test_failed_write_does_not_join_next_turn(exporter: InMemorySpanExporter) -> None:
    rejected: list[str] = []

    class RejectFirst(FakeCLI):
        async def write(self, data: str) -> None:
            if json.loads(data).get("message", {}).get("content") == "A":
                rejected.append(json.loads(data)["uuid"])
                raise OSError("write failed")
            await super().write(data)

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(init(), result())
        retry = await cli.next_user()
        await cli.send(result(user_message_uuids=[retry["uuid"]]))

    async with ClaudeSDKClient(transport=RejectFirst(claude)) as client:
        for _ in range(70):
            with pytest.raises(OSError, match="write failed"):
                await client.query("A")
        tracer = vars(client)["_telemetry_dev_tracer"]
        assert len(tracer._uncertain) == 64
        assert tracer.generated_ids == set(tracer._uncertain) == set(rejected[-64:])
        assert not tracer._pending
        with pytest.raises(OSError, match="write failed"):
            await client.query(one_message("A", uuid="retry"))
        await client.query("B")
        await drain(client.receive_response())
        with telemetry_dev.start_span("retry") as request:
            await client.query(one_message("A again", uuid="retry"))
        await drain(client.receive_response())
        first, second = spans_named(exporter, "invoke_agent")
        assert parent_of(second) == request.span.get_span_context().span_id
        assert attr_json(first, "gen_ai.input.messages") == [{"role": "user", "content": "B"}]
        assert attr_json(second, "gen_ai.input.messages") == [
            {"role": "user", "content": "A again"}
        ]


@pytest.mark.parametrize("order", ["cancel_first", "ack_first", "blocked_retry", "mid_turn"])
async def test_overlapping_retry_keeps_the_successful_attempt(
    exporter: InMemorySpanExporter,
    order: str,
) -> None:
    writing = asyncio.Event()

    class BlockFirst(FakeCLI):
        async def write(self, data: str) -> None:
            if json.loads(data).get("message", {}).get("content") == "first":
                writing.set()
                await asyncio.Event().wait()
            await super().write(data)

    async def claude(cli: FakeCLI) -> None:
        retry = await cli.next_user()
        if order == "mid_turn":
            frames = call("msg_1", [{"type": "text", "text": "OK"}], {})
            for frame in frames:
                frame["user_message_uuids"] = [retry["uuid"]]
            await cli.send(*frames)
        await cli.send(init(), result(user_message_uuids=[retry["uuid"]]))

    async with ClaudeSDKClient(transport=BlockFirst(claude)) as client:

        async def blocked() -> asyncio.Task[None]:
            task = asyncio.create_task(client.query(one_message("first", uuid="same")))
            await asyncio.wait_for(writing.wait(), timeout=5)
            return task

        first = await blocked() if order in ("cancel_first", "ack_first") else None
        with telemetry_dev.start_span("retry") as request:
            await client.query(one_message("retry", uuid="same"))
        responses = client.receive_response()
        if order == "mid_turn":
            assert isinstance(await anext(responses), AssistantMessage)
        if first is None:
            first = await blocked()
        if order != "cancel_first":
            await drain(responses)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        if order == "cancel_first":
            await drain(responses)
        turn = only(exporter, "invoke_agent")
        assert parent_of(turn) == request.span.get_span_context().span_id
        assert attr_json(turn, "gen_ai.input.messages") == [{"role": "user", "content": "retry"}]


@pytest.mark.parametrize("order", ["BC", "CB"])
@pytest.mark.parametrize("cancel", [True, False])
async def test_consumption_order_after_another_turn(
    exporter: InMemorySpanExporter,
    order: str,
    cancel: bool,
) -> None:
    class CancelAfterDelivery(FakeCLI):
        async def write(self, data: str) -> None:
            await super().write(data)
            if cancel and json.loads(data).get("message", {}).get("content") == "B":
                raise asyncio.CancelledError

    async def claude(cli: FakeCLI) -> None:
        a, b, c = await cli.next_user(), await cli.next_user(), await cli.next_user()
        await cli.send(
            init(),
            result(user_message_uuids=[a["uuid"]]),
            result(user_message_uuids=[m["uuid"] for m in ((b, c) if order == "BC" else (c, b))]),
        )

    async with ClaudeSDKClient(transport=CancelAfterDelivery(claude)) as client:
        await client.query("A")
        parents: dict[str, int] = {}
        for prompt in "BC":
            with telemetry_dev.start_span(f"request {prompt}") as request:
                parents[prompt] = request.span.get_span_context().span_id
                if cancel and prompt == "B":
                    with pytest.raises(asyncio.CancelledError):
                        await client.query(prompt)
                else:
                    await client.query(prompt)
        await drain(client.receive_response())
        second = (await drain(client.receive_response()))[-1]
        assert isinstance(second, ResultMessage) and second.user_message_uuids is None
        _, turn = spans_named(exporter, "invoke_agent")
        assert parent_of(turn) == parents[order[0]]
        assert [m["content"] for m in attr_json(turn, "gen_ai.input.messages")] == list(order)


async def test_server_tool_appears_once(exporter: InMemorySpanExporter) -> None:
    block = {
        "type": "server_tool_use",
        "id": "srv_1",
        "name": "web_search",
        "input": {"query": "docs"},
    }

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        frames = call("msg_1", [block], {})
        frames.insert(
            1, event({"type": "content_block_start", "index": 0, "content_block": block}, 4)
        )
        await cli.send(init(), *frames, result())

    await drain(query(prompt="Search", transport=FakeCLI(claude)))
    assert attr_json(only(exporter, f"chat {SONNET}"), "gen_ai.output.messages")[0]["content"] == [
        block
    ]


async def test_reset_starts_fresh_usage(exporter: InMemorySpanExporter) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(
            init(),
            result(model_usage(100, 50)),
            {
                "type": "conversation_reset",
                "new_conversation_id": "new",
                "uuid": "reset",
                "session_id": SESSION,
            },
            *call("msg_new", [], {"input_tokens": 10}),
            result(model_usage(15, 5), session_id="fresh"),
        )

    await drain(query(prompt="New conversation", transport=FakeCLI(claude)))
    assert [usage_of(s) for s in usage_spans(exporter)] == [(100, 50), (5, 0)]
    assert (spans_named(exporter, "invoke_agent")[-1].attributes or {})[
        "gen_ai.conversation.id"
    ] == "fresh"
    chat = spans_named(exporter, f"chat {SONNET}")[1]
    assert (chat.attributes or {})["gen_ai.conversation.id"] == "fresh"


async def test_partial_output_on_close(exporter: InMemorySpanExporter) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send_all(recorded("builtin"))

    stream = InternalClient().process_query(
        prompt="Run",
        options=ClaudeAgentOptions(extra_args={"include-partial-messages": None}),
        transport=FakeCLI(claude),
    )
    # The SDK types its async generator as an iterator, which omits aclose().
    async with aclosing(cast(AsyncGenerator[Message, None], stream)):
        async for message in stream:
            if (
                isinstance(message, StreamEvent)
                and message.event.get("delta", {}).get("text") == "done"
            ):
                break
        else:
            pytest.fail("Missing streamed text")
    chat = [s for s in exporter.get_finished_spans() if s.name.startswith("chat ")][-1]
    assert attr_json(chat, "gen_ai.output.messages")[0]["content"] == [
        {"type": "text", "text": "done"}
    ]


async def test_background_failure_without_notification(exporter: InMemorySpanExporter) -> None:
    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        for message in recorded("subagent-background"):
            if message.get("subtype") == "task_updated":
                await cli.send({**message, "patch": {"status": "failed"}})
                return
            await cli.send(message)

    await drain(query(prompt="Review", transport=FakeCLI(claude)))
    assert only(exporter, "invoke_agent reviewer").status.status_code == StatusCode.ERROR


async def test_spans_of_a_tool_handler_nest_under_its_tool_call(
    exporter: InMemorySpanExporter,
) -> None:
    name = "mcp__docs__search"

    async def mcp(cli: FakeCLI, n: int, method: str, params: Json) -> Json:
        message = {"jsonrpc": "2.0", "id": n, "method": method, "params": params}
        request = {"subtype": "mcp_message", "server_name": "docs", "message": message}
        return await cli.request(request)

    async def claude(cli: FakeCLI) -> None:
        await cli.next_user()
        await mcp(
            cli,
            1,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "cli", "version": "1"},
            },
        )
        await cli.request(
            {
                "subtype": "mcp_message",
                "server_name": "docs",
                "message": {"jsonrpc": "2.0", "method": "notifications/initialized"},
            }
        )
        await mcp(cli, 2, "tools/list", {})
        await cli.send(
            init(tools=[name]),
            *call("msg_1", [tool_use("toolu_1", name, {"q": "otel"})], {}, stop="tool_use"),
        )
        await mcp(
            cli,
            3,
            "tools/call",
            {
                "name": "search",
                "arguments": {"q": "otel"},
                "_meta": {"claudecode/toolUseId": "toolu_1"},
            },
        )
        await cli.send(tool_result("toolu_1", "found otel"), *call("msg_2", [], {}), result())

    async def run_search(marker: str) -> None:
        @tool("search", "Search the docs", {"q": str})
        async def search(args: Json) -> Json:
            with telemetry_dev.start_span(f"lookup {marker}"):
                return {"content": [{"type": "text", "text": f"found {args['q']}"}]}

        options = ClaudeAgentOptions(
            mcp_servers={"docs": create_sdk_mcp_server("docs", tools=[search])}
        )
        await drain(query(prompt=marker, options=options, transport=FakeCLI(claude)))

    # Both transports reuse the same server name, arguments and tool use ID.
    await asyncio.gather(run_search("A"), run_search("B"))
    tools = spans_named(exporter, f"execute_tool {name}")
    assert len(tools) == 2
    turns = spans_named(exporter, "invoke_agent")
    assert sorted(attr_json(t, "gen_ai.input.messages")[0]["content"] for t in turns) == ["A", "B"]
    for turn in turns:
        marker = attr_json(turn, "gen_ai.input.messages")[0]["content"]
        tool_span = next(s for s in tools if parent_of(s) == id_of(turn))
        assert parent_of(only(exporter, f"lookup {marker}")) == id_of(tool_span)
    assert all((span.attributes or {})["claude_agent_sdk.mcp_server"] == "docs" for span in tools)
    chat = spans_named(exporter, f"chat {SONNET}")[0]
    assert {"type": "function", "name": name, "description": "Search the docs"} in attr_json(
        chat, "gen_ai.tool.definitions"
    )

    async def other_server(cli: FakeCLI) -> None:
        await cli.next_user()
        await cli.send(init(tools=[name]), *call("msg_3", [], {}), result())

    await drain(query(prompt="Search elsewhere.", transport=FakeCLI(other_server)))
    other = spans_named(exporter, f"chat {SONNET}")[-1]
    assert attr_json(other, "gen_ai.tool.definitions") == [{"type": "function", "name": name}]


@pytest.mark.parametrize(
    ("traced", "endpoint", "traces", "expected"),
    [
        (True, "https://api.telemetry.dev", " ", "console"),
        (False, "https://api.telemetry.dev", " ", "otlp,console"),
        (True, "https://api.telemetry.dev", "https://other.example.com", "otlp,console"),
        (True, "https://other.example.com", "https://api.telemetry.dev", "console"),
        # Claude Code's URL parser trims the value.
        (True, "https://api.telemetry.dev ", " ", "console"),
        # The base URL of a self-hosted telemetry.dev, written with its default port.
        (True, "https://Ingest.Example.com:443", " ", "console"),
    ],
)
async def test_claude_code_gets_no_api_key_and_no_second_trace_export(
    traced: bool,
    endpoint: str,
    traces: str,
    expected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    if traced:
        telemetry_dev.init(
            span_exporter=exporter,
            export_mode="immediate",
            base_url="https://ingest.example.com",
            log_level="silent",
            disable_atexit=True,
        )
    monkeypatch.setenv("TELEMETRY_DEV_API_KEY", "td_live_secret")
    monkeypatch.setenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")
    env_file = tmp_path / "env.json"
    cli = tmp_path / "claude"
    replies = [
        m
        for m in recorded("subagent")
        if m["type"] == "assistant" or m.get("subtype") == "task_started"
    ]
    # Only a real subprocess sees the final merge of inherited and explicit variables.
    cli.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"json.dump(dict(os.environ), open({str(env_file)!r}, 'w'))\n"
        "request = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'type': 'control_response', 'response': {'subtype': 'success',"
        " 'request_id': request['request_id'], 'response': {}}}), flush=True)\n"
        "sys.stdin.readline()\n"
        "if '--include-partial-messages' in sys.argv:\n"
        f"    print(json.dumps({event({'type': 'ping'}, 0)!r}), flush=True)\n"
        f"    for reply in {replies!r}: print(json.dumps(reply), flush=True)\n"
        f"print(json.dumps({result(model_usage(100, 10))!r}), flush=True)\n"
    )
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    options = ClaudeAgentOptions(
        cli_path=cli,
        env={
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
            "OTEL_TRACES_EXPORTER": "otlp,console",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": traces,
            "OTEL_EXPORTER_OTLP_ENDPOINT": endpoint,
        },
    )

    seen: list[Message] = []
    if traces.strip():
        options.include_partial_messages = True
        options.resume = SESSION
        transport = SubprocessCLITransport("Hi.", options)
        caller = ClaudeAgentOptions(
            forward_subagent_text=True,
            agents={"reviewer": AgentDefinition(description="Review", prompt="Check the diff.")},
        )
        if expected == "console":
            async with ClaudeSDKClient(options=caller, transport=transport) as client:
                await client.query("Hi.")
                seen = await drain(client.receive_response())
        else:
            seen = await drain(query(prompt="Hi.", options=caller, transport=transport))
        assert any(
            isinstance(b, TextBlock) and b.text
            for m in seen
            if isinstance(m, AssistantMessage) and m.parent_tool_use_id
            for b in m.content
        )
        reviewer = only(exporter, "invoke_agent reviewer")
        assert any(
            parent_of(s) == id_of(reviewer)
            and (s.attributes or {}).get("gen_ai.system_instructions") == "Check the diff."
            for s in exporter.get_finished_spans()
        )
        assert any(isinstance(m, StreamEvent) for m in seen)
        assert not usage_spans(exporter)
    else:
        seen = await drain(query(prompt="Hi.", options=options))
        if traced:
            assert [usage_of(s) for s in usage_spans(exporter)] == [(100, 10)]
    env = json.loads(env_file.read_text())

    assert isinstance(seen[-1], ResultMessage)
    assert env["TELEMETRY_DEV_API_KEY"] == ""
    assert env["OTEL_TRACES_EXPORTER"] == expected
    # The application's options are its own.
    assert options.env["OTEL_TRACES_EXPORTER"] == "otlp,console"
