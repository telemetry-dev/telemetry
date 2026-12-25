from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

import telemetry_dev
import telemetry_dev._api as api_module
import telemetry_dev._experiments as experiments_module
from telemetry_dev import (
    ExperimentError,
    ExperimentItem,
    ExperimentResult,
    ExperimentScore,
    Scorer,
    log,
    propagate_attributes,
    run_experiment,
    run_experiment_async,
    start_span,
)

from .conftest import MakeClient
from .fake_api import (
    EXPERIMENT_ID,
    EXPERIMENT_URL,
    ApiRequest,
    Drop,
    FakeApi,
    Late,
    Reply,
    dataset_item,
    fake_api,
    item_id,
    result,
)

ENV_VARS = (
    "TELEMETRY_DEV_EXPERIMENT_DATASET",
    "TELEMETRY_DEV_EXPERIMENT_MIN_SCORES",
    "TELEMETRY_DEV_EXPERIMENT_RESULTS",
    "CI",
    "GITHUB_ACTIONS",
    "GITHUB_REPOSITORY",
    "GITHUB_SHA",
    "GITHUB_EVENT_PATH",
    "GITHUB_RUN_ID",
    "GITHUB_SERVER_URL",
)


@pytest.fixture(autouse=True)
def clear_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    # GitHub Actions sets CI and GITHUB_* for this suite too.
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def api() -> Generator[FakeApi]:
    with fake_api() as server:
        yield server


def answer(item: ExperimentItem) -> str:
    return f"answer to {item.input['question']}"


def experiment(api: FakeApi, **options: Any) -> ExperimentResult:
    arguments: dict[str, Any] = {
        "api_key": "td_live_test",
        "base_url": api.url,
        "dataset": "support-golden",
        "task": answer,
    }
    arguments.update(options)
    return run_experiment(**arguments)


def answer_with(status: int, body: object, headers: dict[str, str] | None = None) -> Reply:
    return status, body, headers or {}


def test_runs_each_item_of_each_page_posts_batches_of_100_on_one_version_then_completes() -> None:
    with fake_api(
        items=[dataset_item(number) for number in range(1, 76)],
        page_size=50,
        results=[result(itemsTotal=150, itemsDone=146, itemsFailed=4)],
    ) as api:
        outcome = experiment(api, runs_per_item=2, evaluators=["Correctness"])

    routes = api.routes()
    assert routes[:2] == ["GET /v1/datasets/support-golden", "POST /v1/experiments"]
    # The second page and the first post of items run at the same time, in either order.
    assert sorted(routes[2:-2]) == [
        "GET /v1/datasets/support-golden",
        f"POST /v1/experiments/{EXPERIMENT_ID}/items",
        f"POST /v1/experiments/{EXPERIMENT_ID}/items",
    ]
    assert routes[-2:] == [
        f"POST /v1/experiments/{EXPERIMENT_ID}/complete",
        f"GET /v1/experiments/{EXPERIMENT_ID}",
    ]
    # The first page names no version; the next one asks for the version of the first.
    pages = [request for request in api.requests if request.path.startswith("/v1/datasets/")]
    assert pages[0].query == {}
    assert pages[1].query == {"version": "3", "cursor": "50"}
    assert api.requests[1].body == {
        "dataset": "support-golden",
        "datasetVersion": 3,
        "evaluators": ["Correctness"],
        "runsPerItem": 2,
    }
    assert api.requests[1].headers["authorization"] == "Bearer td_live_test"
    assert api.requests[1].headers["x-telemetry-dev-sdk"] == "telemetry-dev"
    # Cloudflare refuses the default Python-urllib User-Agent.
    assert api.requests[1].headers["user-agent"] == (
        f"telemetry-dev-python/{telemetry_dev.__version__}"
    )

    posts = api.posts()
    assert [len(items) for items in posts] == [100, 50]
    runs = [f"{run['itemId']}:{run['runIndex']}" for items in posts for run in items]
    assert len(set(runs)) == 150
    assert f"{item_id(75)}:1" in runs
    first = posts[0][0]
    assert isinstance(first.pop("latencyMs"), int)
    assert first == {"itemId": item_id(1), "runIndex": 0, "output": "answer to q1"}

    assert outcome == ExperimentResult(
        id=EXPERIMENT_ID,
        name="support-golden-v3",
        status="completed",
        check_status=None,
        items_total=150,
        items_done=146,
        items_failed=4,
        error=None,
        scores=(),
        url=EXPERIMENT_URL,
    )


def test_each_item_run_is_its_own_trace_and_each_span_of_the_task_carries_the_item(
    make: MakeClient, api: FakeApi
) -> None:
    # The session parent of a root span needs the key.
    memory = make(api_key="td_live_test", environment="experiment", session_mode="process")

    def task(item: ExperimentItem) -> dict[str, str]:
        with start_span("chat gpt-4o", type="generation"):
            pass
        log("replied")
        return {"reply": f"r{item.number}"}

    # An active span, an ambient session, and the process session would each put the runs in
    # one trace.
    with (
        propagate_attributes(session_id="ambient-session", user_id="u-1"),
        start_span("eval script"),
    ):
        experiment(api, runs_per_item=2, task=task)

    finished = memory.span_exporter.get_finished_spans()
    chats = [span for span in finished if span.name == "chat gpt-4o"]
    roots = [span for span in finished if span.name == "experiment support-golden-v3"]
    assert len(chats) == 4
    assert len(roots) == 4

    def trace_of(span: Any) -> str:
        return f"{span.context.trace_id:032x}"

    assert len({trace_of(span) for span in roots}) == 4
    assert [span.parent is not None and span.parent.is_remote for span in roots] == [True] * 4
    posted = [run for items in api.posts() for run in items]
    for run in posted:
        root = next(span for span in roots if trace_of(span) == run["traceId"])
        chat = next(span for span in chats if trace_of(span) == run["traceId"])
        assert chat.parent is not None
        assert chat.parent.span_id == root.context.span_id
        for span in (root, chat):
            attributes = dict(span.attributes or {})
            assert attributes["td.experiment.id"] == EXPERIMENT_ID
            assert attributes["td.dataset.item_id"] == run["itemId"]
            assert attributes["gen_ai.conversation.id"] == (
                f"{EXPERIMENT_ID}:{run['itemId']}:{run['runIndex']}"
            )
            assert attributes["user.id"] == "u-1"
    records = memory.log_exporter.get_finished_logs()
    assert len(records) == 4
    for record in records:
        trace_id = f"{record.log_record.trace_id:032x}"
        run = next(run for run in posted if run["traceId"] == trace_id)
        attributes = dict(record.log_record.attributes or {})
        assert attributes["td.experiment.id"] == EXPERIMENT_ID
        assert attributes["td.dataset.item_id"] == run["itemId"]
    assert sorted(run["output"] for run in posted) == [
        '{"reply":"r1"}',
        '{"reply":"r1"}',
        '{"reply":"r2"}',
        '{"reply":"r2"}',
    ]


def test_runs_at_most_concurrency_tasks_at_a_time() -> None:
    lock = threading.Lock()
    running = 0
    most = 0

    def task(item: ExperimentItem) -> str:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.05)
        with lock:
            running -= 1
        return "ok"

    with fake_api(items=[dataset_item(number) for number in range(1, 13)]) as api:
        experiment(api, concurrency=3, task=task)

    assert most == 3
    assert len([run for items in api.posts() for run in items]) == 12


def test_a_task_that_raises_fails_only_its_item(api: FakeApi) -> None:
    def task(item: ExperimentItem) -> str:
        if item.number == 1:
            raise ValueError("no reply")
        return "fine"

    experiment(api, task=task)

    failed, passed = [run for items in api.posts() for run in items]
    assert failed["output"] is None
    assert failed["error"] == "ValueError: no reply"
    assert "scores" not in failed
    assert passed["output"] == "fine"
    assert "error" not in passed


def test_scorers_give_scores_and_a_bad_result_drops_only_its_score(make: MakeClient) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)

    def thrown(output: Any, item: ExperimentItem) -> None:
        raise RuntimeError("judge down")

    scorers: dict[str, Scorer] = {
        "exact": lambda output, item: output == f"answer to {item.input['question']}",
        "polite": lambda output, item: False,
        "length": lambda output, item: len(output),
        "tone": lambda output, item: " friendly ",
        "judged": lambda output, item: {"value": 0.25, "reason": "too short"},
        "none": lambda output, item: None,
        "thrown": thrown,
        "mismatched": lambda output, item: {"value": 0.5, "label": "pass"},
        # 33 emoji are 33 characters in Python but 66 UTF-16 units for the API.
        "wide": lambda output, item: "\U0001f600" * 33,
    }

    with fake_api(items=[dataset_item(1)]) as api:
        experiment(api, scorers=scorers)

    assert api.posts()[0][0]["scores"] == [
        {"name": "exact", "value": 1, "label": "pass"},
        {"name": "polite", "value": 0, "label": "fail"},
        {"name": "length", "value": 12},
        {"name": "tone", "label": "friendly"},
        {"name": "judged", "value": 0.25, "reason": "too short"},
    ]
    assert [(getattr(error, "code", None), str(error)) for error in errors] == [
        ("scorer_failed", "The scorer thrown failed on item 1: RuntimeError: judge down"),
        (
            "scorer_failed",
            "The scorer mismatched failed on item 1: TypeError: returned a score that is not "
            "valid: The label pass goes with the value 1",
        ),
        (
            "scorer_failed",
            "The scorer wide failed on item 1: TypeError: returned a score that is not valid: "
            "label must be a string of 1 to 64 characters",
        ),
    ]


def test_an_output_is_cut_to_100000_utf16_units(api: FakeApi) -> None:
    def task(item: ExperimentItem) -> str:
        return "\U0001f600" * 60_000

    experiment(api, task=task)

    output = api.posts()[0][0]["output"]
    assert len(output.encode("utf-16-le")) // 2 <= 100_000
    assert output.endswith("...[truncated]")


def run_both(api: FakeApi, asynchronous: bool, **options: Any) -> ExperimentResult:
    """``experiment`` through run_experiment or run_experiment_async."""
    if not asynchronous:
        return experiment(api, **options)
    arguments: dict[str, Any] = {
        "api_key": "td_live_test",
        "base_url": api.url,
        "dataset": "support-golden",
        "task": answer,
    }
    arguments.update(options)
    return asyncio.run(run_experiment_async(**arguments))


def unknown_item(request: ApiRequest) -> Reply | None:
    if request.path.endswith("/items"):
        return answer_with(
            422, {"error": {"code": "item_not_found", "message": "support-golden v3 has no item"}}
        )
    return None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_failed_post_of_items_stops_new_items_completes_the_experiment_and_raises(
    asynchronous: bool,
) -> None:
    started = 0

    def task(item: ExperimentItem) -> str:
        nonlocal started
        started += 1
        return "ok"

    with fake_api(items=[dataset_item(n) for n in range(1, 301)], override=unknown_item) as api:
        with pytest.raises(ExperimentError) as caught:
            run_both(api, asynchronous, concurrency=1, task=task)

    assert (caught.value.code, caught.value.status) == ("item_not_found", 422)
    # The one worker waits for the post of the first 100, which fails, so no item starts after.
    assert started == 100
    # The complete ends the experiment, which would else stay running.
    assert api.routes()[-2:] == [
        f"POST /v1/experiments/{EXPERIMENT_ID}/items",
        f"POST /v1/experiments/{EXPERIMENT_ID}/complete",
    ]


@pytest.mark.parametrize(
    ("status", "key", "expected", "client_path"),
    [
        # A 401 for the key of the run stops new items. In immediate mode an item exports its
        # trace when it ends, so the refusal arrives before the next item starts.
        (401, "td_live_test", 1, ""),
        # A 401 for another key does not stop the run.
        (401, "td_live_other", 5, ""),
        # A 403 does not stop the run.
        (403, "td_live_test", 5, ""),
        # A 401 from another server does not stop the run.
        (401, "td_live_test", 5, "/staging"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_trace_export_refused_with_401_for_the_key_of_the_run_stops_new_items(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
    key: str,
    expected: int,
    client_path: str,
    asynchronous: bool,
) -> None:
    results = tmp_path / "results.jsonl"
    monkeypatch.setenv("TELEMETRY_DEV_EXPERIMENT_RESULTS", str(results))
    started = 0

    def refuse(request: ApiRequest) -> Reply | None:
        if request.path.endswith("/v1/traces"):
            return answer_with(status, {"message": f"refused with {status}"})
        return None

    def task(item: ExperimentItem) -> str:
        nonlocal started
        started += 1
        return "ok"

    async def async_task(item: ExperimentItem) -> str:
        return task(item)

    with fake_api(items=[dataset_item(n) for n in range(1, 6)], override=refuse) as api:
        telemetry_dev.init(
            api_key=key,
            base_url=api.url + client_path,
            environment="experiment",
            export_mode="immediate",
            log_level="silent",
            disable_atexit=True,
        )
        try:
            outcome: object = run_both(
                api, asynchronous, concurrency=1, task=async_task if asynchronous else task
            )
        except ExperimentError as error:
            outcome = error
        finally:
            telemetry_dev.shutdown()

    assert started == expected
    if expected == 1:
        assert isinstance(outcome, ExperimentError)
        assert (outcome.code, outcome.status, str(outcome)) == (
            "invalid_api_key",
            401,
            "The API key was not accepted, so no more items run: "
            "telemetry.dev trace ingest failed: 401 refused with 401",
        )
        assert api.routes()[-1] == f"POST /v1/experiments/{EXPERIMENT_ID}/complete"
    else:
        assert not isinstance(outcome, BaseException)
        # The action notes that the runs have no traces, with the reason of the ingest.
        line = json.loads(results.read_text())
        assert (line["traced"], line["tracesError"]) == (
            False,
            f"telemetry.dev trace ingest failed: {status} refused with {status}",
        )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_latency_of_an_item_leaves_out_the_export_of_its_span(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(experiments_module, "perf_counter", clock.monotonic)

    def slow_ingest(request: ApiRequest) -> Reply | None:
        if request.path.endswith("/v1/traces"):
            clock.sleep(2)
        return None

    def task(item: ExperimentItem) -> str:
        clock.sleep(0.5)
        return "ok"

    with fake_api(override=slow_ingest) as api:
        telemetry_dev.init(
            api_key="td_live_test",
            base_url=api.url,
            environment="experiment",
            export_mode="immediate",
            log_level="silent",
            disable_atexit=True,
        )
        try:
            run_both(api, asynchronous, concurrency=1, task=task)
        finally:
            telemetry_dev.shutdown()

    assert [run["latencyMs"] for items in api.posts() for run in items] == [500, 500]


def test_a_complete_that_fails_after_a_failed_run_goes_to_on_error(make: MakeClient) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)

    def revoked(request: ApiRequest) -> Reply | None:
        if request.path.endswith(("/items", "/complete")):
            return answer_with(
                401, {"error": {"code": "invalid_api_key", "message": "The API key was revoked"}}
            )
        return None

    with fake_api(override=revoked) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert (caught.value.code, str(caught.value)) == ("invalid_api_key", "The API key was revoked")
    assert api.routes().count(f"POST /v1/experiments/{EXPERIMENT_ID}/complete") == 1
    assert [getattr(error, "code", None) for error in errors] == ["invalid_api_key"]


def test_an_interrupted_run_posts_the_runs_that_finished_and_completes_the_experiment() -> None:
    def task(item: ExperimentItem) -> str:
        if item.number == 3:
            raise KeyboardInterrupt
        return "ok"

    with fake_api(items=[dataset_item(n) for n in range(1, 6)]) as api:
        with pytest.raises(KeyboardInterrupt):
            experiment(api, task=task, concurrency=1)

    assert len([run for items in api.posts() for run in items]) == 2
    assert api.routes()[-2:] == [
        f"POST /v1/experiments/{EXPERIMENT_ID}/items",
        f"POST /v1/experiments/{EXPERIMENT_ID}/complete",
    ]


def test_a_sys_exit_in_a_task_stops_the_other_workers() -> None:
    exiting = threading.Event()

    def task(item: ExperimentItem) -> str:
        if item.number == 2:
            exiting.set()
            sys.exit(1)
        # Holds the other worker at item 1 until the exit.
        exiting.wait(10)
        time.sleep(0.05)
        return "ok"

    with fake_api(items=[dataset_item(n) for n in range(1, 21)]) as api:
        with pytest.raises(SystemExit):
            experiment(api, task=task, concurrency=2)

    assert len([run for items in api.posts() for run in items]) < 19
    assert api.routes()[-1] == f"POST /v1/experiments/{EXPERIMENT_ID}/complete"


@pytest.mark.parametrize("page_fails", [False, True], ids=["cancel", "cancel after a failed page"])
def test_a_cancelled_async_run_posts_the_runs_that_finished_and_stays_cancelled(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch, page_fails: bool
) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)
    second_page = threading.Event()
    stopped = threading.Event()
    stop = experiments_module._stop  # pyright: ignore[reportPrivateUsage]

    def recorded_stop(*args: Any) -> None:
        stop(*args)
        stopped.set()

    monkeypatch.setattr(experiments_module, "_stop", recorded_stop)

    def page(request: ApiRequest) -> Reply | None:
        if request.query.get("cursor"):
            second_page.set()
            if page_fails:
                return answer_with(422, {"error": {"code": "invalid_cursor", "message": "gone"}})
        return None

    async def task(item: ExperimentItem) -> str:
        if item.number == 2:
            await asyncio.sleep(30)
        return "ok"

    async def run(api: FakeApi) -> None:
        running = asyncio.create_task(
            run_experiment_async(
                api_key="td_live_test",
                base_url=api.url,
                dataset="support-golden",
                task=task,
                concurrency=2,
            )
        )
        # The worker of item 1 asks for the second page only after its result is in the batch,
        # and records the refusal of that page before the cancel.
        assert await asyncio.to_thread((stopped if page_fails else second_page).wait, 10)
        running.cancel()
        await running

    items = [dataset_item(n) for n in range(1, 6)]
    with fake_api(items=items, page_size=2, override=page) as api:
        # The cancel reaches the caller, also after an error of the run.
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run(api))

    posted = [run["itemId"] for items in api.posts() for run in items]
    # Without a failed page, the worker of item 1 may run more items before the cancel.
    assert posted[0] == item_id(1)
    assert item_id(2) not in posted
    assert api.routes()[-1] == f"POST /v1/experiments/{EXPERIMENT_ID}/complete"
    # The error that the cancel goes before is reported instead.
    codes = [getattr(error, "code", None) for error in errors]
    assert codes == (["invalid_cursor"] if page_fails else [])


def test_a_result_that_is_being_added_when_the_run_is_cancelled_is_still_posted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adding = threading.Event()
    completed = threading.Event()
    make_batch = experiments_module._batch  # pyright: ignore[reportPrivateUsage]

    def slow_batch(api: Any, created: Any) -> Any:
        batch = make_batch(api, created)
        add = batch.add

        def slow_add(result: dict[str, Any]) -> None:
            adding.set()
            # Until the complete, which a run that does not wait for the add sends first. A run
            # that waits gets here after the timeout instead.
            completed.wait(1)
            add(result)

        monkeypatch.setattr(batch, "add", slow_add)
        return batch

    monkeypatch.setattr(experiments_module, "_batch", slow_batch)

    def complete(request: ApiRequest) -> Reply | None:
        if request.path.endswith("/complete"):
            completed.set()
        return None

    # The worker of item 2 ends at once on the cancel, while the result of item 1 is being added.
    async def task(item: ExperimentItem) -> str:
        if item.number == 2:
            await asyncio.sleep(30)
        return "ok"

    async def run(api: FakeApi) -> None:
        running = asyncio.create_task(
            run_experiment_async(
                api_key="td_live_test",
                base_url=api.url,
                dataset="support-golden",
                task=task,
                concurrency=2,
            )
        )
        assert await asyncio.to_thread(adding.wait, 10)
        running.cancel()
        await running

    with fake_api(items=[dataset_item(1), dataset_item(2)], override=complete) as api:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run(api))

    assert [run["itemId"] for items in api.posts() for run in items] == [item_id(1)]


@pytest.mark.parametrize(
    ("route", "reply", "later", "codes"),
    [
        ("GET /v1/datasets/support-golden", None, [], []),
        ("POST /v1/experiments", None, [f"POST /v1/experiments/{EXPERIMENT_ID}/complete"], []),
        (
            "POST /v1/experiments",
            answer_with(422, {"error": {"code": "evaluator_not_found", "message": "gone"}}),
            [],
            ["evaluator_not_found"],
        ),
        (f"GET /v1/experiments/{EXPERIMENT_ID}", None, [], []),
    ],
    ids=["the dataset", "the create", "a create that fails", "the result"],
)
def test_a_cancel_during_a_request_sends_only_the_complete_of_an_experiment_it_made(
    make: MakeClient, route: str, reply: Reply | None, later: list[str], codes: list[str]
) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)
    requested = threading.Event()
    cancelled = threading.Event()

    def hold(request: ApiRequest) -> Reply | None:
        if request.route != route:
            return None
        requested.set()
        cancelled.wait(10)
        return reply

    async def run(api: FakeApi) -> None:
        running = asyncio.create_task(
            run_experiment_async(
                api_key="td_live_test", base_url=api.url, dataset="support-golden", task=answer
            )
        )
        assert await asyncio.to_thread(requested.wait, 10)
        # Each task, as asyncio.run does when it ends, and on Python 3.10 at Ctrl-C.
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()
        cancelled.set()
        await running

    with fake_api(results=[result(status="running"), result()], override=hold) as api:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run(api))

    # asyncio.run has waited for the threads, so no request comes after this.
    assert api.routes()[api.routes().index(route) + 1 :] == later
    assert [getattr(error, "code", None) for error in errors] == codes


def test_a_post_that_fails_after_an_earlier_error_goes_to_on_error(make: MakeClient) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)

    def refuse(request: ApiRequest) -> Reply | None:
        if request.query.get("cursor"):
            return answer_with(422, {"error": {"code": "invalid_cursor", "message": "refused"}})
        if request.path.endswith("/items"):
            return answer_with(422, {"error": {"code": "item_not_found", "message": "refused"}})
        return None

    items = [dataset_item(n) for n in range(1, 4)]
    with fake_api(items=items, page_size=2, override=refuse) as api:
        # The page fetch fails first, then the post of the two runs that finished before it.
        with pytest.raises(ExperimentError) as caught:
            experiment(api, concurrency=1)

    assert caught.value.code == "invalid_cursor"
    assert [getattr(error, "code", None) for error in errors] == ["item_not_found"]


@pytest.mark.parametrize(
    ("status", "code", "resent"),
    [
        (503, None, True),
        (None, None, True),
        (429, "rate_limited", False),
        (422, None, False),
        (401, None, False),
        (429, "quota_exceeded", False),
    ],
    ids=[
        "503, an outage that outlasts its retries",
        "a network drop",
        "429 rate_limited with a wait of 10 minutes",
        "422, a refusal",
        "401, a refused key",
        "429 quota_exceeded",
    ],
)
def test_a_failed_post_of_4_mib_keeps_the_run_that_set_it_off(
    status: int | None, code: str | None, resent: bool
) -> None:
    # The request layer tries an outage 3 times. A 429 that asks for a wait over a minute is not
    # tried again.
    refusals = 3 if resent else 1

    def fail_first(request: ApiRequest) -> Reply | Drop | None:
        nonlocal refusals
        # Every attempt of the first post fails.
        if not request.path.endswith("/items") or refusals == 0:
            return None
        refusals -= 1
        if status is None:
            return Drop()
        return answer_with(
            status,
            {"error": {"code": code or "refused", "message": "down"}},
            {"retry-after": "600"} if status == 429 else None,
        )

    started = 0

    def task(item: ExperimentItem) -> str:
        nonlocal started
        started += 1
        # About 200 KB of JSON, so that a run of about 21 sets off the post at 4 MiB.
        return "\U0001f600" * 60_000

    with fake_api(items=[dataset_item(n) for n in range(1, 41)], override=fail_first) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api, task=task, concurrency=1)

    assert caught.value.status == status
    first = api.posts()[0]
    # The resend goes in a post of its own, before the runs that the batch still holds.
    assert len(api.posts()) == (5 if resent else 2)
    if resent:
        assert api.posts()[3] == first
    assert len(api.posts()[-1]) == 1
    assert len(api.stored) == (started if resent else started - len(first))
    assert api.requests[-1].path.endswith("/complete")


def test_a_resend_that_fails_again_goes_to_on_error_and_does_not_keep_the_later_runs(
    make: MakeClient,
) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)

    failed = 0

    def first_item(request: ApiRequest) -> Reply | None:
        nonlocal failed
        runs: list[dict[str, Any]] = (
            request.body["items"] if request.path.endswith("/items") else []
        )
        if not any(run["itemId"] == item_id(1) for run in runs):
            return None
        # Which results go in the first post depends on the order the threads add them.
        failed = len(runs)
        return answer_with(500, "upstream")

    started = 0

    def task(item: ExperimentItem) -> str:
        nonlocal started
        started += 1
        return "ok"

    with fake_api(items=[dataset_item(n) for n in range(1, 151)], override=first_item) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api, task=task, concurrency=4)

    assert caught.value.code == "http_500"
    assert started > failed
    assert len(api.stored) == started - failed
    assert [getattr(error, "code", None) for error in errors] == ["http_500"]
    assert api.routes()[-1] == f"POST /v1/experiments/{EXPERIMENT_ID}/complete"


def test_a_ctrl_c_during_the_final_posts_still_reports_each_error_and_completes(
    make: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    errors: list[BaseException] = []
    make(environment="experiment", on_error=errors.append)
    posts: list[int] = []
    request = experiments_module.request

    def interrupted(*args: Any, **kwargs: Any) -> object:
        if not args[3].endswith("/items"):
            return request(*args, **kwargs)
        posts.append(len(kwargs["body"]["items"]))
        # The post of 4 MiB fails, then its resend; Ctrl-C comes during the post after it.
        if len(posts) <= 2:
            raise ExperimentError("unavailable", "down", 503)
        raise KeyboardInterrupt

    def task(item: ExperimentItem) -> str:
        # About 200 KB of JSON, so that a run of about 21 sets off the post at 4 MiB.
        return "\U0001f600" * 60_000

    monkeypatch.setattr(experiments_module, "request", interrupted)

    with fake_api(items=[dataset_item(n) for n in range(1, 41)]) as api:
        with pytest.raises(KeyboardInterrupt):
            experiment(api, task=task, concurrency=1)

    assert posts[0] == posts[1] and posts[2] == 1
    assert [getattr(error, "code", None) for error in errors] == ["unavailable", "unavailable"]
    assert api.routes()[-1] == f"POST /v1/experiments/{EXPERIMENT_ID}/complete"


class UnreadableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no message")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_output_or_an_error_that_cannot_be_encoded_does_not_stop_the_run(
    asynchronous: bool,
) -> None:
    cycle: dict[str, Any] = {}
    cycle["self"] = cycle

    def task(item: ExperimentItem) -> object:
        if item.number == 3:
            raise UnreadableError
        if item.number == 4:
            return "reply with a NUL \x00 inside"
        # A lone surrogate, which UTF-8 cannot hold, becomes U+FFFD.
        return cycle if item.number == 1 else "\ud83d"

    # A lone surrogate and U+0000, which the API refuses in any text of a post.
    def tone(output: Any, item: ExperimentItem) -> dict[str, str]:
        return {"label": "\ud83d", "reason": "\x00"}

    with fake_api(items=[dataset_item(n) for n in range(1, 5)]) as api:
        outcome = run_both(api, asynchronous, task=task, scorers={"tone": tone})

    assert outcome.status == "completed"
    posted = sorted((run for items in api.posts() for run in items), key=lambda run: run["itemId"])
    tones = [{"name": "tone", "label": "\ufffd", "reason": "\ufffd"}]
    assert [(run["output"], run.get("error"), run.get("scores")) for run in posted] == [
        (None, None, tones),
        ("\ufffd", None, tones),
        (None, "UnreadableError", None),
        ("reply with a NUL \ufffd inside", None, tones),
    ]
    assert f"POST /v1/experiments/{EXPERIMENT_ID}/complete" in api.routes()


def test_each_run_of_an_item_starts_from_the_dataset_input() -> None:
    seen: list[int] = []

    def task(item: ExperimentItem) -> str:
        messages = item.input["messages"]
        seen.append(len(messages))
        messages.append({"role": "assistant", "content": "Hello"})
        return "ok"

    item = {**dataset_item(1), "input": {"messages": [{"role": "user", "content": "Hi"}]}}
    with fake_api(items=[item]) as api:
        experiment(api, runs_per_item=3, concurrency=1, task=task)

    assert seen == [1, 1, 1]


def test_a_post_of_items_holds_at_most_4_mib_of_json() -> None:
    def task(item: ExperimentItem) -> str:
        # 100,000 characters of 3 UTF-8 bytes: about 300 KB of JSON for each item run.
        return "\u4e2d" * 100_000

    with fake_api(items=[dataset_item(number) for number in range(1, 21)]) as api:
        experiment(api, task=task)

    assert [len(items) for items in api.posts()] == [13, 7]


@pytest.mark.parametrize(
    ("count", "code"),
    [(10_000, None), (10_001, "invalid_response")],
    ids=["10,000 items in pages run", "10,001 items in pages stop the run"],
)
def test_a_dataset_has_at_most_10000_items(count: int, code: str | None) -> None:
    items = [dataset_item(number) for number in range(1, count + 1)]
    with fake_api(items=items, page_size=5_000) as api:
        try:
            experiment(api, concurrency=20)
            error = None
        except ExperimentError as exc:
            error = exc.code

    assert error == code
    assert len([run for items in api.posts() for run in items]) == 10_000
    assert api.routes().count(f"POST /v1/experiments/{EXPERIMENT_ID}/complete") == 1


@pytest.mark.parametrize(
    ("route", "failure", "sends", "code"),
    [
        ("GET /v1/datasets/support-golden", "timeout", 2, None),
        (f"POST /v1/experiments/{EXPERIMENT_ID}/items", "network", 2, None),
        ("POST /v1/experiments", "timeout", 1, "timeout"),
        ("POST /v1/experiments", "network", 1, "network_error"),
    ],
    ids=[
        "a timeout of a dataset page goes again",
        "a network error of an item post goes again",
        "a timeout of the create does not go again",
        "a network error of the create does not go again",
    ],
)
def test_a_request_after_a_timeout_or_a_network_error(
    monkeypatch: pytest.MonkeyPatch, route: str, failure: str, sends: int, code: str | None
) -> None:
    monkeypatch.setattr(experiments_module, "_REQUEST_TIMEOUT_S", 0.2)
    failures = [1]

    def fail_once(request: ApiRequest) -> Reply | Drop | Late | None:
        if request.route != route or not failures:
            return None
        failures.pop()
        return Drop() if failure == "network" else Late(1.0, answer_with(500, {}))

    with fake_api(override=fail_once) as api:
        try:
            experiment(api)
            error = None
        except ExperimentError as exc:
            error = exc.code

    assert error == code
    assert api.routes().count(route) == sends


def test_an_item_post_that_fails_with_500_goes_again() -> None:
    failures = [1]

    def flaky(request: ApiRequest) -> Reply | None:
        if request.path.endswith("/items") and failures:
            failures.pop()
            return answer_with(500, {})
        return None

    with fake_api(override=flaky) as api:
        experiment(api)

    assert len(api.posts()) == 2
    assert api.posts()[1] == api.posts()[0]


@pytest.mark.parametrize(
    ("reply", "code"),
    [
        (answer_with(500, {}), "http_500"),
        # The server answers 503 when its database work times out, which can be after the commit.
        (
            answer_with(
                503,
                {"error": {"code": "evals_unavailable", "message": "Evals are unavailable"}},
            ),
            "evals_unavailable",
        ),
    ],
    ids=["500", "503"],
)
def test_a_create_that_fails_does_not_go_again(reply: Reply, code: str) -> None:
    def broken(request: ApiRequest) -> Reply | None:
        return reply if request.route == "POST /v1/experiments" else None

    with fake_api(override=broken) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert (caught.value.code, caught.value.status) == (code, reply[0])
    assert api.routes() == ["GET /v1/datasets/support-golden", "POST /v1/experiments"]


def test_a_create_that_gets_a_429_goes_again_after_its_retry_after() -> None:
    limited = [1]

    def limit(request: ApiRequest) -> Reply | None:
        if request.route == "POST /v1/experiments" and limited:
            limited.pop()
            return answer_with(
                429,
                {"error": {"code": "rate_limited", "message": "Too many requests"}},
                {"retry-after": "2"},
            )
        return None

    with fake_api(override=limit) as api:
        started = time.monotonic()
        experiment(api)

    assert api.routes().count("POST /v1/experiments") == 2
    # Without the header, the first retry waits 1 second.
    assert time.monotonic() - started >= 2


@pytest.mark.parametrize(
    ("route", "code", "message", "headers"),
    [
        (
            "POST /v1/experiments",
            "quota_exceeded",
            "Monthly ingestion quota exceeded; upgrade your plan to continue.",
            {"retry-after": "1468800"},
        ),
        (
            f"POST /v1/experiments/{EXPERIMENT_ID}/items",
            "quota_exceeded",
            "Lifetime gift ingestion budget exhausted; subscribe to continue. This budget does "
            "not reset monthly.",
            {},
        ),
        (
            "POST /v1/experiments",
            "rate_limited",
            "Too many requests for this project",
            {"retry-after": "61"},
        ),
    ],
    ids=[
        "a create that gets a 429 quota_exceeded until next month",
        "an item post that gets a 429 quota_exceeded with no retry-after",
        "a create that gets a 429 with a retry-after of 61 seconds",
    ],
)
def test_a_429_that_a_retry_cannot_pass_raises_at_once_with_the_message_of_the_server(
    monkeypatch: pytest.MonkeyPatch, route: str, code: str, message: str, headers: dict[str, str]
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(api_module, "time", clock)

    def refuse(request: ApiRequest) -> Reply | None:
        if request.route != route:
            return None
        return answer_with(429, {"error": {"code": code, "message": message}}, headers)

    with fake_api(override=refuse) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert (caught.value.code, caught.value.message, caught.value.status) == (code, message, 429)
    assert api.routes().count(route) == 1
    assert clock.now == 0


def test_waits_until_the_server_evaluators_end_the_experiment() -> None:
    with fake_api(results=[result(status="running", itemsDone=1), result()]) as api:
        outcome = experiment(api)

    assert outcome.status == "completed"
    assert api.routes().count(f"GET /v1/experiments/{EXPERIMENT_ID}") == 2


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_gives_up_when_the_experiment_does_not_end_in_30_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(experiments_module, "time", clock)
    polls: list[float] = []

    def running(request: ApiRequest) -> Reply | None:
        if request.route == f"GET /v1/experiments/{EXPERIMENT_ID}":
            polls.append(clock.now)
            return answer_with(200, result(status="running", itemsDone=1))
        return None

    with fake_api(override=running) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert caught.value.code == "timeout"
    assert caught.value.result is not None
    assert caught.value.result.status == "running"
    # The last poll is the one whose next wait of 5 seconds would end past the 30 minutes.
    assert 30 * 60 - 5 < polls[-1] - polls[0] <= 30 * 60


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (
            404,
            {"error": {"code": "dataset_not_found", "message": "No dataset"}},
            "dataset_not_found",
        ),
        (200, {"dataset": {"version": 1}, "items": [{"id": 1}]}, "invalid_response"),
        (
            200,
            {"dataset": {"id": "d", "name": "support-golden", "version": 0}, "items": []},
            "dataset_empty",
        ),
    ],
    ids=["the API error", "a page that cannot be read", "an empty dataset"],
)
def test_raises_before_it_creates_an_experiment(status: int, body: object, code: str) -> None:
    def page(request: ApiRequest) -> Reply | None:
        return answer_with(status, body) if request.path.startswith("/v1/datasets/") else None

    with fake_api(override=page) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert caught.value.code == code
    assert api.routes() == ["GET /v1/datasets/support-golden"]


def test_a_cursor_that_repeats_is_an_invalid_response() -> None:
    def same(request: ApiRequest) -> Reply | None:
        if not request.path.startswith("/v1/datasets/"):
            return None
        return answer_with(
            200,
            {
                "dataset": {"id": "d", "name": "support-golden", "version": 3},
                "items": [dataset_item(1)],
                "nextCursor": "same",
            },
        )

    with fake_api(override=same) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert caught.value.code == "invalid_response"
    assert api.routes().count("GET /v1/datasets/support-golden") == 2


FAILED_CHECK = result(
    checkStatus="failed",
    scores=[
        {
            "name": "correctness",
            "kind": "pass_fail",
            "value": 0.85,
            "passCount": 17,
            "failCount": 3,
            "baselineValue": 0.9,
            "delta": -5,
            "minScore": 0.9,
            "passed": False,
        },
        {
            "name": "length",
            "kind": None,
            "value": None,
            "passCount": 0,
            "failCount": 0,
            "baselineValue": None,
            "delta": None,
            "minScore": None,
            "passed": None,
        },
    ],
)


def test_in_ci_mode_a_failed_check_raises_with_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "true")
    with fake_api(results=[FAILED_CHECK]) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api, min_scores={"correctness": 0.9})

    assert caught.value.code == "check_failed"
    assert str(caught.value) == (
        "The check of support-golden-v3 failed: correctness is 85%, under the pass mark 90%. "
        f"{EXPERIMENT_URL}"
    )
    assert caught.value.result is not None
    assert caught.value.result.scores[1] == ExperimentScore(
        name="length",
        kind=None,
        value=None,
        pass_count=0,
        fail_count=0,
        baseline_value=None,
        delta=None,
        min_score=None,
        passed=None,
    )


def _near_mark(
    name: str, kind: str | None, value: float | None, min_score: float
) -> dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "value": value,
        "passCount": 0,
        "failCount": 0,
        "baselineValue": None,
        "delta": None,
        "minScore": min_score,
        "passed": False,
        "itemsFailed": 5,
    }


def test_in_ci_mode_a_check_that_failed_items_failed_names_their_count_and_scores_under_marks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CI", "true")
    failed_items = result(
        checkStatus="failed",
        itemsTotal=6,
        itemsDone=6,
        itemsFailed=5,
        scores=[
            {
                "name": "correctness",
                "kind": "pass_fail",
                "value": 1,
                "passCount": 1,
                "failCount": 0,
                "baselineValue": None,
                "delta": None,
                "minScore": 0.9,
                "passed": True,
                "itemsFailed": 5,
            },
            {
                # toFixed(1) of the exact value, as in the comment of the action:
                # the float 4.35 is just under 4.35.
                "name": "helpfulness",
                "kind": "number",
                "value": 4.35,
                "passCount": 0,
                "failCount": 0,
                "baselineValue": None,
                "delta": None,
                "minScore": 4.5,
                "passed": False,
                "itemsFailed": 5,
            },
            {
                # An exact tie rounds away from zero, where f"{value:.1f}" rounds it to even.
                "name": "tone",
                "kind": "number",
                "value": 4.25,
                "passCount": 0,
                "failCount": 0,
                "baselineValue": None,
                "delta": None,
                "minScore": None,
                "passed": None,
                "itemsFailed": 5,
            },
            {
                "name": "length",
                "kind": "number",
                "value": 12,
                "passCount": 0,
                "failCount": 0,
                "baselineValue": None,
                "delta": None,
                "minScore": 10,
                "passed": True,
                "itemsFailed": 5,
            },
            # The error gives more decimals than the result lines, as the annotation of the action
            # does, and more again while the value reads as the mark.
            _near_mark("accuracy", "pass_fail", 0.8958, 0.9),
            _near_mark("relevance", "number", 3.96, 4),
            _near_mark("faithfulness", "number", 0.79996, 0.8),
            # The float 4.0625 is exact: toFixed rounds the tie away from zero, not to even.
            _near_mark("brevity", "number", 4.0625, 4.5),
            # String() of JavaScript writes a number under 1e-6 with an exponent, as 2e-7.
            _near_mark("cost", "number", 1e-7, 2e-7),
            # 0.00155 rounds up to 0.002, over the mark, so it gets a fourth decimal.
            _near_mark("tokens", "number", 0.00155, 0.0016),
            _near_mark("groundedness", "pass_fail", 0.5, 0.57),
            _near_mark("precision", "pass_fail", 43 / 48, 0.9),
            _near_mark("clarity", "number", 3.9995, 4),
            _near_mark("drift", "number", -1.0625, 0),
            _near_mark("noise", "number", 1e-17, 2e-17),
            # A score with no values has no kind, and a mark of 1 or less on it is a pass rate.
            _near_mark("coverage", None, None, 0.9),
            _near_mark("exact", None, None, 1),
            _near_mark("helpfulness_unscored", None, None, 4),
        ],
    )
    with fake_api(results=[failed_items]) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api, min_scores={"correctness": 0.9})

    assert caught.value.code == "check_failed"
    assert str(caught.value) == (
        "The check of support-golden-v3 failed: 5 of 6 items failed; "
        "helpfulness is 4.35, under the pass mark 4.5; "
        "accuracy is 89.58%, under the pass mark 90%; "
        "relevance is 3.96, under the pass mark 4; "
        "faithfulness is 0.79996, under the pass mark 0.8; "
        "brevity is 4.063, under the pass mark 4.5; "
        "cost is 0, under the pass mark 2e-7; "
        "tokens is 0.0015, under the pass mark 0.0016; "
        "groundedness is 50%, under the pass mark 57%; "
        "precision is 89.58%, under the pass mark 90%; "
        "clarity is 3.999, under the pass mark 4; "
        "drift is -1.063, under the pass mark 0; "
        "noise is 1e-17, under the pass mark 0; "
        "coverage is no score, under the pass mark 90%; "
        "exact is no score, under the pass mark 100%; "
        f"helpfulness_unscored is no score, under the pass mark 4. {EXPERIMENT_URL}"
    )
    assert caught.value.result is not None
    assert caught.value.result.scores[0].items_failed == 5
    assert capsys.readouterr().out.endswith(
        f"Experiment support-golden-v3 completed. The check failed. {EXPERIMENT_URL}\n"
        "  5 of 6 items failed.\n"
        "  correctness: 100% (pass mark 90%)\n"
        "  helpfulness: 4.3 (pass mark 4.5)\n"
        "  tone: 4.3\n"
        "  length: 12.0 (pass mark 10.0)\n"
        "  accuracy: 90% (pass mark 90%)\n"
        "  relevance: 4.0 (pass mark 4.0)\n"
        "  faithfulness: 0.8 (pass mark 0.8)\n"
        "  brevity: 4.1 (pass mark 4.5)\n"
        "  cost: 0.0 (pass mark 0.0)\n"
        "  tokens: 0.0 (pass mark 0.0)\n"
        "  groundedness: 50% (pass mark 57%)\n"
        "  precision: 90% (pass mark 90%)\n"
        "  clarity: 4.0 (pass mark 4.0)\n"
        "  drift: -1.1 (pass mark 0.0)\n"
        "  noise: 0.0 (pass mark 0.0)\n"
        "  coverage: no score (pass mark 0.9)\n"
        "  exact: no score (pass mark 1.0)\n"
        "  helpfulness_unscored: no score (pass mark 4.0)\n"
    )

    twice = result(checkStatus="failed", itemsTotal=4, itemsDone=4, itemsFailed=3)
    with fake_api(results=[twice]) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api, runs_per_item=2)

    assert str(caught.value) == (
        f"The check of support-golden-v3 failed: 3 of 4 runs failed. {EXPERIMENT_URL}"
    )
    assert "\n  3 of 4 runs failed.\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("options", "ci"),
    [({}, None), ({"ci": False}, "true")],
    ids=["CI is off", "ci=False wins over CI"],
)
def test_a_failed_check_returns_when(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], ci: str | None
) -> None:
    if ci is not None:
        monkeypatch.setenv("CI", ci)
    with fake_api(results=[FAILED_CHECK]) as api:
        assert experiment(api, **options).check_status == "failed"


def test_a_result_score_that_leaves_out_its_null_fields_reads_them_as_none() -> None:
    scores = [{"name": "length", "passCount": 0, "failCount": 0}]
    with fake_api(results=[result(scores=scores)]) as api:
        outcome = experiment(api)

    assert outcome.scores == (
        ExperimentScore(
            name="length",
            kind=None,
            value=None,
            pass_count=0,
            fail_count=0,
            baseline_value=None,
            delta=None,
            min_score=None,
            passed=None,
        ),
    )


def test_a_result_without_check_status_is_an_invalid_response() -> None:
    missing = {key: value for key, value in FAILED_CHECK.items() if key != "checkStatus"}
    with fake_api(results=[missing]) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert caught.value.code == "invalid_response"


def test_in_ci_mode_an_experiment_that_fails_raises_with_its_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CI", "1")
    with fake_api(
        results=[result(status="failed", error="0 of 2 items ran. Each one failed.")]
    ) as api:
        with pytest.raises(ExperimentError) as caught:
            experiment(api)

    assert caught.value.code == "experiment_failed"
    assert str(caught.value) == (
        "The experiment support-golden-v3 failed: 0 of 2 items ran. Each one failed. "
        f"{EXPERIMENT_URL}"
    )
    assert capsys.readouterr().out.endswith(
        "Experiment support-golden-v3 failed: 0 of 2 items ran. Each one failed. "
        f"{EXPERIMENT_URL}\n"
    )


def test_in_github_actions_it_records_the_pull_request_its_head_commit_and_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: FakeApi, make: MakeClient
) -> None:
    event = tmp_path / "event.json"
    results = tmp_path / "results.jsonl"
    event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 42,
                    "title": "Shorter replies",
                    "html_url": "https://github.com/acme/support/pull/42",
                    "head": {"sha": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"},
                }
            }
        )
    )
    for name, value in {
        "CI": "true",
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "acme/support",
        "GITHUB_SHA": "f" * 40,
        "GITHUB_EVENT_PATH": str(event),
        "GITHUB_RUN_ID": "991",
        "TELEMETRY_DEV_EXPERIMENT_DATASET": "support-golden",
        "TELEMETRY_DEV_EXPERIMENT_MIN_SCORES": "correctness=0.9\nlength = 12.5",
        "TELEMETRY_DEV_EXPERIMENT_RESULTS": str(results),
    }.items():
        monkeypatch.setenv(name, value)

    # With a client the runs send their traces; the second experiment runs without one.
    make(environment="experiment")
    experiment(api, dataset=None, min_scores={"correctness": 0.5, "tone": 2})
    telemetry_dev.shutdown()

    create = api.requests[1].body
    assert create["dataset"] == "support-golden"
    assert create["minScores"] == {"correctness": 0.9, "length": 12.5, "tone": 2}
    assert create["ci"] == {
        "provider": "github_actions",
        "repository": "acme/support",
        "commit": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
        "prNumber": 42,
        "prTitle": "Shorter replies",
        "prUrl": "https://github.com/acme/support/pull/42",
        "runUrl": "https://github.com/acme/support/actions/runs/991",
    }
    # A second experiment of the script, with the CI mode off: the action does not fail the job
    # for it, and counts its items from runsPerItem.
    experiment(api, ci=False, runs_per_item=2)

    # The same line as the TypeScript SDK writes: the body, then ci, runsPerItem, and traced.
    assert results.read_text() == "".join(
        json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n"
        for line in [
            {**result(), "ci": True, "runsPerItem": 1, "traced": True},
            {**result(), "ci": False, "runsPerItem": 2, "traced": False},
        ]
    )
    assert results.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    ("title", "sent"),
    [
        ("\U0001f600" * 200, "\U0001f600" * 128),
        # GitHub counts the emoji as one character, thus the title fits its limit of 256.
        ("a" * 255 + "\U0001f600", "a" * 255),
    ],
    ids=["200 emoji", "255 letters and an emoji"],
)
def test_a_pull_request_title_is_cut_to_256_utf16_units_without_half_of_an_emoji(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: FakeApi, title: str, sent: str
) -> None:
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"title": title}}))
    for name, value in {
        "CI": "true",
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "acme/support",
        "GITHUB_SHA": "a1b2c3d",
        "GITHUB_EVENT_PATH": str(event),
    }.items():
        monkeypatch.setenv(name, value)

    experiment(api)

    assert api.requests[1].body["ci"]["prTitle"] == sent


def one(output: Any, item: ExperimentItem) -> int:
    return 1


REJECTED: list[tuple[dict[str, str], dict[str, Any], type[Exception], str]] = [
    (
        {},
        {"dataset": None},
        TypeError,
        "Pass dataset, or set the dataset input of the experiment action",
    ),
    (
        {"TELEMETRY_DEV_EXPERIMENT_DATASET": "support-v2"},
        {},
        TypeError,
        "dataset is support-golden, but the experiment action names support-v2. Name one dataset.",
    ),
    (
        {"TELEMETRY_DEV_EXPERIMENT_MIN_SCORES": "correctness=1_000"},
        {},
        TypeError,
        'TELEMETRY_DEV_EXPERIMENT_MIN_SCORES: "correctness=1_000" is not a name=number pair',
    ),
    ({}, {"runs_per_item": 6}, ValueError, "runs_per_item must be an integer from 1 to 5"),
    ({}, {"runs_per_item": True}, ValueError, "runs_per_item must be an integer from 1 to 5"),
    ({}, {"concurrency": 0}, ValueError, "concurrency must be an integer from 1 to 100"),
    (
        {},
        {"scorers": {"user_feedback": one}},
        TypeError,
        "user_feedback is the score of user feedback. Name the scorer another way.",
    ),
    # It would go in every item run, and the API refuses each post that holds it.
    ({}, {"scorers": {"tone\x00": one}}, TypeError, "scorers must map trimmed score names"),
    (
        {},
        {"evaluators": ["correctness"], "scorers": {"Correctness": one}},
        TypeError,
        "The scorer Correctness has the name of an evaluator. Rename one of them.",
    ),
    ({}, {"evaluators": "correctness"}, TypeError, "evaluators must be a list of at most"),
]


@pytest.mark.parametrize(
    ("env", "options", "error", "message"),
    REJECTED,
    ids=[
        "no dataset",
        "a dataset that the action does not name",
        "min-scores that do not parse",
        "runs_per_item 6",
        "runs_per_item True",
        "concurrency 0",
        "a scorer named user_feedback",
        "a scorer name with U+0000",
        "a scorer with the name of an evaluator",
        "evaluators as one string",
    ],
)
def test_raises_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
    api: FakeApi,
    env: dict[str, str],
    options: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(error) as caught:
        experiment(api, **options)

    assert str(caught.value).startswith(message)
    assert api.requests == []


def test_without_an_api_key_it_raises_missing_api_key(api: FakeApi) -> None:
    with pytest.raises(ExperimentError) as caught:
        experiment(api, api_key="")

    assert caught.value.code == "missing_api_key"
    assert api.requests == []


def test_the_task_gets_each_run_of_an_item_of_the_split_with_its_run_index() -> None:
    seen: list[ExperimentItem] = []

    def task(item: ExperimentItem) -> str:
        seen.append(item)
        return "ok"

    with fake_api(items=[dataset_item(7, "test")]) as api:
        experiment(api, split="test", runs_per_item=2, concurrency=1, task=task)

    assert seen == [
        ExperimentItem(
            id=item_id(7),
            number=7,
            input={"question": "q7"},
            expected_output="a7",
            metadata={"source": "test"},
            tags=("golden",),
            split="test",
            run_index=index,
        )
        for index in (0, 1)
    ]
    assert api.requests[0].query["split"] == "test"
    assert api.requests[1].body["split"] == "test"


def test_run_experiment_rejects_an_async_task(api: FakeApi) -> None:
    async def task(item: ExperimentItem) -> str:
        return "ok"

    with pytest.raises(TypeError, match="task is async: use run_experiment_async"):
        experiment(api, task=task)
    assert api.requests == []


async def test_run_experiment_async_runs_async_tasks_and_scorers_at_the_same_time(
    make: MakeClient,
) -> None:
    memory = make(environment="experiment")
    running = 0
    most = 0

    async def task(item: ExperimentItem) -> str:
        nonlocal running, most
        running += 1
        most = max(most, running)
        with start_span("chat gpt-4o", type="generation"):
            await asyncio.sleep(0.05)
        running -= 1
        return f"r{item.number}"

    async def exact(output: Any, item: ExperimentItem) -> bool:
        await asyncio.sleep(0)
        return output == f"r{item.number}"

    with fake_api(items=[dataset_item(number) for number in range(1, 9)]) as api:
        outcome = await run_experiment_async(
            api_key="td_live_test",
            base_url=api.url,
            dataset="support-golden",
            task=task,
            scorers={"exact": exact},
            concurrency=4,
        )

    assert outcome.status == "completed"
    assert most == 4
    posted = sorted(
        (run for items in api.posts() for run in items), key=lambda run: str(run["itemId"])
    )
    assert [run["scores"] for run in posted] == [
        [{"name": "exact", "value": 1, "label": "pass"}]
    ] * 8
    chats = [
        span for span in memory.span_exporter.get_finished_spans() if span.name == "chat gpt-4o"
    ]
    by_trace = {f"{span.context.trace_id:032x}": span for span in chats}
    for run in posted:
        attributes = dict(by_trace[run["traceId"]].attributes or {})
        assert attributes["td.dataset.item_id"] == run["itemId"]
