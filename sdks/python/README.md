# telemetry-dev

telemetry.dev SDK for Python — OpenTelemetry-native GenAI tracing, logs, and metrics. Thin
ergonomic functions over OTel spans (`gen_ai.*` semantic conventions), exported as OTLP
protobuf to the telemetry.dev ingest.

Docs: https://telemetry.dev/docs/sdk/python

## Install

```sh
pip install telemetry-dev
# or
uv add telemetry-dev
```

Requires Python >= 3.10.

## Quickstart

```python
import telemetry_dev
from telemetry_dev import log, observe, propagate_attributes, start_span, update_current_span

telemetry_dev.init()  # reads TELEMETRY_DEV_API_KEY from the environment

@observe  # arguments -> input, return value -> output, errors captured + re-raised
def lookup_weather(city: str) -> dict:
    return {"forecast": "sunny"}

with propagate_attributes(user_id="user_123", session_id="session_456"):
    with start_span(
        "chat gpt-6-luna",
        type="generation",
        model="gpt-6-luna",
        provider="openai",
        input=[{"role": "user", "content": "Plan a day trip"}],
    ):
        log("calling the model")
        update_current_span(
            output=[{"role": "assistant", "content": "Here you go..."}],
            usage={"input_tokens": 11, "output_tokens": 7},
            finish_reason="stop",
        )

    lookup_weather("Kyoto")

telemetry_dev.flush()
```

The SDK fails open: without an API key every call is a no-op, and the SDK logs one warning per
process (pass `enabled=False` to turn telemetry off without it). Internal errors are routed to the
`on_error` hook / `telemetry_dev` logger — never raised into your code.

`flush()` returns a `FlushResult` that says whether telemetry reaches telemetry.dev:

```python
result = telemetry_dev.flush()
if not result.ok:
    # reason: "no_api_key", "disabled", "export_failed" (with error), ...
    print(result.reason, result.error)
```

`export_failed` holds the last failed export of this flush, or since an export last reached the
ingest. A refusal of the ingest is an `IngestError` with its HTTP `status` and the ingest's
reason. When `timeout_s` runs out before traces, logs, and metrics are all flushed, or a provider
reports that it did not finish, the error is a `TimeoutError`: the rest is not flushed, and its
data may still be sent. `timeout_s` does not cut an export short; each export ends at its own
timeout.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEMETRY_DEV_API_KEY` | — | Ingest key (`td_live_...`). Absent = SDK is a no-op and warns once per process. |
| `TELEMETRY_DEV_BASE_URL` | `https://api.telemetry.dev` | Base URL for telemetry export and `get_prompt` (trailing slashes stripped). |
| `TELEMETRY_DEV_ENVIRONMENT` | `production` | Deployment environment label. |
| `OTEL_SERVICE_NAME` | `unknown_service` | Service name on every trace. |
| `OTEL_TRACES_SAMPLER` | `parentbased_always_on` | OTel trace sampling policy, which includes session roots. |
| `OTEL_TRACES_SAMPLER_ARG` | `1.0` | Probability for `traceidratio` / `parentbased_traceidratio`. |

Explicit `init()` arguments take precedence over environment variables.

Earlier versions sent data to `https://ingest.telemetry.dev` by default. That hostname reaches the
same service and stays supported: if a firewall allows only it, set `TELEMETRY_DEV_BASE_URL` or
`base_url` to it.

Root spans remain independent by default. `telemetry_dev.init(session_mode="process")` groups
otherwise uncorrelated spans and logs using a fresh opaque UUID for each enabled SDK
initialization. Explicit and propagated session IDs take precedence, and valid parent trace
context is preserved. The generated session ends when the client is shut down or replaced; a
later `init()` generates a new ID. It is not persisted across processes.

The root spans of a session join one trace for each API key, and the trace keeps the environment
of its first turn. When one key sends turns of the same session id from two environments, the
later turns show under the first environment, or get a 403 when the key may not send that
environment. Use a key for each environment, or give each environment its own session ids.

## API reference

| Name | Description |
| --- | --- |
| `init(**options) -> Client` | Initialize the SDK (see options below). Calling again replaces the previous client. |
| `@observe` / `@observe(name=, type=, capture_input=, capture_output=, attributes=)` | Wrap a sync/async function (or generator) in a span. Arguments become `input` (param-name dict, `self`/`cls` dropped), the return value becomes `output`, exceptions are captured and re-raised. |
| `start_span(name, *, type="span", ...) -> SpanHandle` | Start a span. `with` activates it in the current context; without `with` it is a detached handle you must `.end()`. |
| `SpanHandle.update(**fields)` / `.end(**fields, end_time=)` / `.record_output_chunk(timestamp_ms=None)` / `.traceparent()` | Update attributes, end, record arrival of a non-empty output chunk, or read the W3C traceparent. |
| `SpanHandle.serialize_content(value, key) -> str \| None` | Prepare content an integration writes outside `input` and `output`, such as an error message or a raw attribute, the way `input` and `output` are prepared: the configured `mask` with `key`, JSON serialization (strings pass through), then truncation to `max_attribute_length`. Returns `None` when the mask raises (reported through `on_error`) or the value cannot be serialized; write nothing then. Does not check `capture_input` / `capture_output`. Integrations that support older cores should treat a missing method as a configured mask. |
| `update_current_span(**fields)` | Apply the update field set to the currently active span (no-op without one). |
| `propagate_attributes(*, user_id=, session_id=, metadata=, sandbox=)` | Context manager stamping `user.id` / `gen_ai.conversation.id` / `td.metadata.*` on every span and log record started inside (threads/asyncio included via contextvars). `sandbox=SandboxRef(provider=, id=, session_id=, template_id=)` names the sandbox the work runs in and stamps `sandbox.provider` / `sandbox.id` / `sandbox.session.id` / `sandbox.template.id`; a span in scope that names another sandbox, such as a model call that ran in OpenAI's hosted container, keeps its own provider and id and drops the scope's other ids. |
| `log(message, *, level="info", event_name=None, attributes=None)` | Emit an OTLP log record to `/v1/logs`, correlated with the current trace. Levels: `debug`/`info`/`warn`/`error` (`"warning"` is accepted as an alias of `warn`). |
| `get_traceparent() -> str \| None` | W3C traceparent of the current context. |
| `get_prompt(name, *, label=, version=, type="chat", cache_ttl_seconds=60, fallback=, api_key=, base_url=)` / `get_prompt_async(...)` | Fetch a prompt by label or version; see [Prompts](#prompts). |
| `with_prompt(prompt)` | Context manager recording the prompt on each model call started inside. |
| `run_experiment(*, task, dataset=, name=, dataset_version=, split=, evaluators=, scorers=, min_scores=, runs_per_item=1, concurrency=4, metadata=, ci=, api_key=, base_url=)` / `run_experiment_async(...)` | Run your code on a dataset as an experiment; see [Experiments](#experiments). |
| `score(*, name, trace_id=, span_id=, session_id=, value=, label=, comment=, api_key=, base_url=)` / `score_async(...)` | Record a score on a trace, a span, or a session; see [Scores](#scores). |
| `flush(timeout_s=10.0)` / `shutdown(timeout_s=10.0)` | Force-flush / tear down traces + logs + metrics. `flush()` returns a `FlushResult` (see above). Shutdown also runs atexit unless `disable_atexit=True`. |
| `TelemetrySpanProcessor` / `telemetry_dev.otel.create_telemetry_span_exporter` | Bring-your-own-OTel helpers (below). |
| `MaskContext`, `Usage`, `SpanHandle`, `Client`, `NOT_GIVEN` | Supporting types. |

`record_output_chunk()` measures intervals at the point the consumer pulls each chunk. If a
consumer waits between pulls, that delay is included and cannot be separated from provider latency.
The exact `gen_ai.client.operation.time_per_output_chunk` histogram is supported by the built-in
OTLP metric exporter. OpenTelemetry Python does not expose an aggregate-input API for arbitrary
metric readers, so supplying `metric_reader=` disables this histogram. Duration, token usage, and
time-to-first-chunk metrics remain available; the first accepted streamed span with two or more
recorded chunks reports this limitation once through `on_error` and the SDK logger.

### Span types

`type=` maps to `gen_ai.operation.name`:

| `type` | operation | input / output attributes |
| --- | --- | --- |
| `"span"` (default) | `function` | `gen_ai.input.messages` / `gen_ai.output.messages` |
| `"generation"` | `chat` | `gen_ai.input.messages` / `gen_ai.output.messages` |
| `"tool"` | `execute_tool` | `gen_ai.tool.call.arguments` / `gen_ai.tool.call.result` |
| `"agent"` | `invoke_agent` | `gen_ai.input.messages` / `gen_ai.output.messages` |
| `"embedding"` | `embeddings` | `gen_ai.input.messages` / `gen_ai.output.messages` |

### Span fields (start/update/end)

`input`, `output`, `model`, `provider`, `system_instructions`, `response_model`, `response_id`,
`output_type`, `finish_reason`, `usage` (dict with `input_tokens`, `output_tokens`,
`total_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`,
`reasoning_output_tokens`, `text_input_tokens`, `text_output_tokens`, `image_input_tokens`,
`image_output_tokens`, `audio_input_tokens`, `audio_output_tokens`,
`text_cache_read_input_tokens`, `image_cache_read_input_tokens`, and
`audio_cache_read_input_tokens`), `cost_usd`, `temperature`, `top_p`, `top_k`, `max_tokens`,
`stop_sequences`, `seed`, `frequency_penalty`, `presence_penalty`, `time_to_first_chunk_ms`,
`tool_name`, `tool_call_id`, `tool_description`, `agent_name`, `agent_id`, `metadata`
(→ `td.metadata.*`, this span only), `attributes` (raw escape hatch, merged last), `error`.
`start_span` additionally accepts `parent` (traceparent string, OTel `Context`, or
`SpanContext`), `start_time`, and per-call `capture_input` / `capture_output` overrides;
`end()` additionally accepts `end_time`.

Core SDK error recording keeps failure status, error type, and an exception event. It includes
`exception.message` and `exception.stacktrace` only when both effective `capture_input` and
`capture_output` are true, including per-span overrides: exceptions can echo either inputs or
outputs. The policy is per span: when an error propagates to an enclosing span whose capture is on,
that span records its message and stack. Included fields pass through `mask` with their exception
attribute keys, then serialization and truncation. A truncated `exception.stacktrace` keeps its
end, where Python normally puts the innermost frame and the exception line. Mask and serialization failures drop the affected field and report generic errors
to `on_error` and SDK diagnostics without the original message, traceback, or exception chain.
The original application error is raised unchanged. These controls do not scrub error type names,
metadata, identifiers, resource attributes, or events written directly through raw OpenTelemetry APIs.

### init() options

| Option | Default | Purpose |
| --- | --- | --- |
| `api_key`, `base_url`, `environment`, `service_name` | env vars | Connection + resource settings. |
| `enabled` | `True` | `False` = hard kill switch (tests). |
| `session_mode` | `"explicit"` | `"process"` groups otherwise uncorrelated spans and logs under one generated session ID per `init()` (see [Environment variables](#environment-variables)). Other values call `on_error` and install a disabled client. |
| `register_global` | `False` | Also register the tracer provider globally. Applies a default export filter (only `telemetry_dev`-scoped spans are exported); pass `span_filter=lambda s: True` to export everything. |
| `export_mode` | `"batched"` | `"immediate"` exports synchronously per span/log (serverless). |
| `log_level` | `"warn"` | SDK diagnostics level: `debug`/`info`/`warn`/`error`/`silent`. |
| `capture_input`, `capture_output` | `True` | Global content-capture defaults. |
| `mask` | `None` | `Callable[[Any, MaskContext], Any]` redaction hook, runs before JSON serialization on input/output/log messages and `SpanHandle.serialize_content` (`MaskContext.key` is the attribute being written). Not applied to correlation identifiers. |
| `max_attribute_length` | `None` | Per-content-attribute cap in UTF-16 units, the marker included: `None` (no cap, each value is sent whole) or a non-negative integer. Invalid values call `on_error`, do not raise into application code, and install a disabled client; truncated values use the ASCII `...[truncated]` marker, or its prefix when the cap is shorter than the marker. The cap also applies, with the marker, to string metadata and log attributes; any other string attribute is cut at the cap without a marker, except that a cap of `0` leaves those whole. |
| `max_stream_bytes` | `67108864` (64 MiB) | Maximum output, across the process, that provider integrations keep for streams that have not ended, in UTF-8 bytes of JSON. Each stream keeps at most `MAX_RECORD_BYTES` (16 MiB); while no other stream holds bytes in it, not even the few bytes a started stream holds before any output, a stream may grow to 16 MiB even past this bound. Output past either bound is not kept, and its span gets `telemetry.dev.capture.truncated`. `None` selects the default; other values that are not non-negative integers or `math.inf` call `on_error` and install a disabled client. The bound counts UTF-8 bytes, not Python memory, so each streamed text buffer holds more than it counts: up to 255 of its latest deltas as separate strings, at most about 22 KB, and either about 1.5% of its text on Python 3.10 and 3.11 or, on 3.12 and later, the room `StringIO` reserves to grow, up to about 25% of its text (50% on Windows). Text with a character outside Latin-1, such as an emoji, is stored at up to 4 bytes per character, so its buffer can hold up to about 4 times the bytes counted. |
| `span_filter` | `None` | Export predicate `Callable[[ReadableSpan], bool]`. |
| `sampler` | OTel environment configuration | OTel `Sampler` that overrides environment settings. Session roots use its root policy. Real parents keep their sampling decisions. |
| `on_error` | `None` | Receives internal SDK errors; repeated instrumentation failures from one stream may be coalesced into one report. The SDK never raises them into application code. A series of failed exports, for example during an ingest outage, is one report to `on_error` and the `telemetry_dev` logger. After an export reaches the ingest, the next failure is a new report. A `flush()` or `shutdown()` that `on_error` calls during an export returns at once, before it sends anything, and runs on a new thread, because a batch processor or the metric reader holds a lock during its export that the call needs; the thread waits for that export to end. With `export_mode="immediate"` the span and log exports hold no lock, so the call starts at once, but it still returns before it sends anything: in a serverless handler, call `flush()` after the work, outside `on_error`. The process does not wait for a deferred flush before it exits; the shutdown at exit sends what is left, unless `disable_atexit=True`, where the application must call `shutdown()`. After a deferred `shutdown()`, the client is already gone, and the process waits for the shutdown before it exits; if its thread cannot start, it runs when the process exits, unless the process is already exiting. |
| `disable_atexit` | `False` | Skip the automatic atexit shutdown. |
| `timeout` | `10.0` | Timeout of each OTLP HTTP export request in seconds. No wait before a retry starts after it, but a request whose connection fails is sent again at once with the same limit, so an ingest that does not answer can take up to twice this time. The limit applies to each wait for the server, so a response that keeps arriving can also take longer. A batch split into several requests gives each request this timeout. |
| `span_exporter`, `log_exporter`, `metric_reader` | `None` | Test seams / offline mode; any of them enables the client without an API key. |

Each export request is at most 16 MiB, the ingest's limit, so a larger batch is sent in several
requests. A span or log record that is larger than 16 MiB by itself is still sent: its longest
string values (attributes, or a log record's message) are cut to fit and end with `...[truncated]`,
the record gets `telemetry.dev.capture.truncated = true`, and `on_error` receives a report. A record
that still does not fit, because its events or array attributes hold the excess, is dropped and
reported. `create_telemetry_span_exporter` and `TelemetrySpanProcessor` follow the same rules.

When the project's capture is off for the environment of the records, the exporters leave content
out before it leaves the application. Before the first span or log export they ask the ingest for
the answer with one request that has the records' resource and no records. While the answer is
off, or unknown because that request failed (it is not repeated), they remove the prompt, output,
tool-call, and exception text attributes listed in the SDK conformance doc, keep only each tool's
type and name in `gen_ai.tool.definitions`, and mark the record with
`telemetry.dev.capture.omitted = "project"`. Span and event names, log bodies, metadata, and status messages are sent as
recorded; the ingest drops the content it recognizes there. Each span or log export response
updates the answer. `create_telemetry_span_exporter` and `TelemetrySpanProcessor` do the same; exporters passed as
`span_exporter` or `log_exporter` send records as recorded.

In `"batched"` mode, the spans and the log records that wait for export are each bounded to 2048
records (for logs, `OTEL_BLRP_MAX_QUEUE_SIZE` when it is set) and 64 MiB of string values, each character counted as one byte. A record that arrives
when its queue is full is dropped, and the first drop of a series is reported to `on_error`. A
single record larger than the bound is still queued when its queue is empty.

`capture_input=False` and `capture_output=False` omit captured content. Provider integrations may
still record non-content metadata such as response IDs and models, finish reasons, usage, timing,
and error types. Capture flags do not gate stop sequences, a tool span's description
(`gen_ai.tool.description`), or caller-supplied metadata or raw attributes; redact those separately
when needed. The one exception is `gen_ai.tool.definitions`, the tools offered to a model: with
input capture off it keeps only each tool's type and name, and with it on it passes through the
mask. Tool descriptions and input schemas are prompt content. Like other content, a list longer
than `max_attribute_length`, 0 included, keeps only the types and names, so that it stays JSON. The
names follow the limit of raw attributes, where 0 sets no limit, and are left out when they do
not fit.

`mask` receives input and output content, system instructions, log messages, captured exception
messages and stack traces, and content that
integrations pass to `SpanHandle.serialize_content`. `MaskContext.key` names the attribute being
written. It does not receive span or propagated `metadata`, raw `attributes`, or log attributes;
redact those separately. Log masking is independent of span capture flags.

Session roots share trace IDs from the API key and session ID. The hash matches the TypeScript SDK.
The SDK uses the configured OTel sampling policy, not the synthetic parent's flags.
For example, `init(sampler=ParentBased(TraceIdRatioBased(0.1)))` samples sessions with OTel's ratio sampler.
These classes come from `opentelemetry.sdk.trace.sampling`.
The built-in Python and TypeScript ratio samplers can select different sessions because the OTel algorithms differ.

## Prompts

`get_prompt` fetches a prompt that you manage in telemetry.dev. Fetch it by its label, so that you
deploy a version when you move the label, without a change to the code:

```python
import telemetry_dev
from openai import OpenAI
from telemetry_dev_openai import wrap_openai

telemetry_dev.init()
client = wrap_openai(OpenAI())

prompt = telemetry_dev.get_prompt("support/reply", label="production")
messages = prompt.compile(customer_message=customer_message, tone=tone)

with telemetry_dev.with_prompt(prompt):
    response = client.chat.completions.create(
        model=prompt.model["name"] if prompt.model else "gpt-6-luna", messages=messages
    )

# Pin one version, as in a test:
pinned = telemetry_dev.get_prompt("support/reply", version=13)
```

- Without `label` and `version`, `get_prompt` fetches the `production` label. A text prompt needs
  `type="text"`; `get_prompt` raises for a prompt of the other type.
- `compile(variables)` or `compile(**variables)` puts the values in place of `{{name}}`. A missing
  value or `None` becomes an empty text, and a value that is not a string becomes JSON. In a chat
  prompt, a placeholder message becomes the list of messages in its variable. A text prompt
  compiles to a string.
- The prompt also has `model`, `parameters`, `tools`, and `response_format` of its version. The
  keys inside them are the API's (`maxTokens`, `topP`, ...).
- `get_prompt` keeps each prompt. When the copy is older than `cache_ttl_seconds` (default 60), a
  call returns it at once and fetches a new copy in a background thread. Only a call with no copy
  waits for a fetch, for 10 seconds at most, also when the network stops. Calls for the same
  prompt share one fetch. `get_prompt_async` runs the same function in a worker thread.
- A forked process keeps the copies of its parent: a process that `os.fork()` makes, one that
  `multiprocessing` makes with the `fork` start method, or one that C code forks without running
  fork hooks. A call that starts in the child does not wait for a fetch of the parent, or for a
  lock that a thread of the parent held. If the call must fetch, it starts a new fetch.
- If a signal handler forks while a call waits for a fetch, that call continues in the child,
  where no thread completes that fetch. Thus the call looks at the cache again, and starts a new
  fetch if it must, which it waits for up to 10 seconds more.
- If a fetch fails, `get_prompt` returns the last copy that it fetched and reports the error
  through `on_error`. With no copy, it returns the `fallback` (`version` is `None` and
  `is_fallback` is `True`). With no fallback, it raises `PromptError` whose `code` tells why, for
  example `prompt_not_found`, `label_not_found`, `insufficient_scope`, `missing_api_key`, or
  `timeout`. A response with a different status and no API error gives `http_<status>`, for
  example `http_302` for a redirect. `get_prompt` does not send the request to the location of a
  redirect, thus your key does not go to a different host. With no copy, the calls of the next 10
  seconds (or the TTL, if it is shorter) get the same result without a fetch. After a 429 or 503
  response with a `Retry-After` header, `get_prompt` does not fetch that prompt again before that
  time (one hour at most). This is the one SDK function that can raise: your app cannot run
  without its prompt.
- `get_prompt` uses the API key and base URL of an enabled `init()`, or `TELEMETRY_DEV_API_KEY`
  and `TELEMETRY_DEV_BASE_URL`, or its own `api_key` and `base_url`. It reads the same host that
  telemetry goes to, `https://api.telemetry.dev` by default. The key must have Read prompts in
  its Access on the API keys page (the `prompts:read` scope).
- When a label sends part of the traffic to a second version, each session keeps one version: the
  choice uses the session id of `propagate_attributes` (or of `session_mode="process"`). Without a
  session id, each call chooses at random.

`with_prompt(prompt)` records the prompt on each model call that starts inside it:
`td.prompt.name`, `td.prompt.version`, and `td.prompt.label` (only for a prompt fetched by label).
When input capture is on, `td.prompt.variables` holds the JSON of the variables of the last
`compile()` of that prompt object before `with_prompt` starts, or of the last `compile()` inside
it, after `mask`. Past `max_attribute_length` the longest values are cut one by one, each to a text
that ends with `...[truncated]`, when the keys and a marker for each cut value fit; the JSON then
keeps every variable. Otherwise the whole attribute is cut, so it can lose variables and stop being
valid JSON. If threads or tasks that run at the same time share one prompt
object, call `compile()` in `with_prompt`, or call `get_prompt` in each thread or task.
`get_prompt` returns a new object from the cache. If you do not, a thread can record the variables
of a different thread. Inside one `with_prompt`, an asyncio task records the last `compile()` that
ran in it, or before it started in the code that started it; with none, it records the last
`compile()` in the block. A `compile()` in a worker thread, as with `asyncio.to_thread`, counts only
for code that has not compiled in its own task. Model calls are the spans of type `generation`
(operations `chat`, `text_completion`, and `generate_content`), including the spans of the provider
integrations: OpenAI, Anthropic, Amazon Bedrock, Google GenAI, LiteLLM, and OpenRouter. Spans from
other OpenTelemetry tracers do not get the attributes.

Outside `with_prompt`, those provider integrations record the prompt of the message dicts that
`compile()` returned. `compile()` of a chat prompt returns instances of a private `dict` subclass
that also hold its prompt and a copy of its variables and of each list in them. The objects in a
list are not copied, so a change to one of them after `compile()` changes the variables that a call
records. A chat call that sends such messages gets `td.prompt.name`, `td.prompt.version`, and
`td.prompt.label` of the newest `compile()` among them, also when input capture is off, and
`td.prompt.variables` when it is on. The SDK looks at the first 1000 and the last 1000 messages of
the call. A message from a placeholder variable keeps the prompt of its own, older `compile()`, so
it does not win over the `compile()` that put it in the list. A copy of a message (`dict()`,
`.copy()`, `copy.copy`, `copy.deepcopy`, pickle, JSON, `type(message)(message)`, or
`dataclasses.asdict`) and a new message with the same text do not hold the prompt, so a call that
sends only such messages gets no `td.prompt.*` attributes; with input capture on, the call still
records them as its input. Bedrock Converse and Google GenAI take another message shape: change the
compiled dicts in place, or use `with_prompt`. A text prompt compiles to a string, which cannot hold
its prompt: use `with_prompt`. `with_prompt` wins over the message. The integrations do it for OpenAI
chat completions and responses, Anthropic messages (for `messages.stream()`, at `__enter__`),
Bedrock Converse, Google GenAI `generate_content`, LiteLLM completion and responses, and OpenRouter
chat and responses, but not for Bedrock InvokeModel (its body is bytes), embeddings, images, audio,
video, or OpenAI Realtime. With an older `telemetry-dev` that has no `prompt_attributes_for`, a
provider integration records the prompt only in `with_prompt`.

A compiled message is a `dict` for `isinstance`, and its keys and its JSON (`json`, `orjson`,
pydantic) do not change. A check of the exact type (`type(message) is dict`), `yaml.safe_dump`,
and `marshal` reject it: give them `dict(message)`.

With input capture on in the client when `compile()` runs, a compiled message keeps the variables
of its `compile()` for 5 minutes. A call keeps them for 5 more minutes when the newest `compile()`
of the call is that one. After that time, a call records the prompt without
`td.prompt.variables`, and the SDK removes the variables from the message, also when you keep the
message. Other compiles do not change this time. Thus a chat history keeps the variables of the
compiles of its last 5 minutes, and a guard prompt, a queue, or a compile in another thread before
the call does not remove them. A message that you compile one time and send in many calls keeps its
variables while a call names its `compile()` at least one time in 5 minutes. A call that sends only
messages of earlier turns records the prompt of the newest `compile()` among them, and its
variables when they are less than 5 minutes old. With input capture off, the message keeps no
variables.

For your own spans, `prompt_attributes_for(messages)` gives the attributes to pass as
`attributes`. It gives `{}` inside `with_prompt`, and a span with `capture_input=False` drops
`td.prompt.variables`. A model call whose parent is in `with_prompt` gets the prompt of the
`with_prompt` and none of the `td.prompt.*` attributes that you pass, at start or in `update`,
`end`, or `update_current_span`, also when its `parent` context comes from a `with_prompt` that the
call is not in.

## Experiments

`run_experiment` runs your code on each item of a dataset that you manage in telemetry.dev, and
records the outputs and the scores as an experiment. The experiment page compares it with the
baseline of the dataset.

```python
import telemetry_dev

telemetry_dev.init(environment="experiment")

result = telemetry_dev.run_experiment(
    name="reply-v13-gpt-6-luna",
    dataset="support-golden",
    task=lambda item: reply_to_customer(item.input),
    evaluators=["correctness", "helpfulness"],
    scorers={"short": lambda output, item: len(output) < 600},
    min_scores={"correctness": 0.9},
)
```

- `run_experiment` reads the newest version of the dataset, or `dataset_version`, 100 items at a
  time. With `split`, it runs only the items of that split. Then it makes the experiment, with a
  name that telemetry.dev picks when you give no `name`.
- `task(item)` gets an `ExperimentItem`: `id`, `number`, `input`, `expected_output`, `metadata`,
  `tags`, `split`, and `run_index`. Its return value is the output. A string stays as it is, and a
  different value becomes JSON, cut to 100,000 UTF-16 units. A value that JSON cannot hold, such
  as a dict that holds itself, gives no output. A task that raises fails only its item, and the
  item records the type and the message of the exception.
- `concurrency` (1 to 100, default 4) threads run the items, each in a copy of the context of the
  caller, so `propagate_attributes` around the call applies to each item. With `runs_per_item`
  (default 1, at most 5), each item runs more than one time. Each run gets its own copy of the
  item, so a task that changes its input does not change the next run. The pass rate and the mean
  of each score use all runs.
- `run_experiment_async` takes async tasks and scorers. `concurrency` asyncio tasks run the items,
  and the requests go in worker threads. A task that is not async runs on the event loop, so use
  `run_experiment` for it. `run_experiment` raises `TypeError` for an async task or scorer.
- Each item run is a trace of its own, with the span `experiment <name>`. The SDK puts
  `td.experiment.id` and `td.dataset.item_id` on each span of the run, also on the spans of the
  provider integrations. Each run also gets its own session id,
  `<experiment id>:<item id>:<run index>`, as `gen_ai.conversation.id`.
- Call `init(environment="experiment")` before the run. Pages, metrics, and alerts leave out the
  `experiment` environment by default. In a different environment, `run_experiment` logs a
  warning. Without an enabled client, the items record no traces and no cost.
- `evaluators` names evaluators of the project: LLM judges, code checks, and rules. telemetry.dev
  runs them on the outputs. `scorers` run on your machine, after the span of the item ends. A
  scorer returns `True` or `False` for a pass or a fail, a number, a label, or a mapping with
  `value`, `label`, and `reason`. A scorer that raises, or returns a score that is not valid, gives
  no score for that item and sends a `scorer_failed` error to `on_error`. A scorer cannot have the
  name of an evaluator of the run, or the name `user_feedback`.
- `run_experiment` sends the outputs in batches of 100 items at most, and then waits up to 30
  minutes for the server evaluators. Then it prints the scores and returns an `ExperimentResult`:
  `status`, `check_status`, item counts, `scores` with the value, the baseline value, the change,
  the pass mark, and the failed runs (`items_failed`) of each score, and the `url` of the
  experiment page.
- `min_scores` sets a pass mark for each score name: the lowest pass rate (0 to 1) of a pass/fail
  score, or the lowest mean of a number score. A score under its mark fails the check. A run whose
  task raises has no score, so the value of a score leaves it out, and with pass marks a failed
  run fails the check.
- A failed request raises `ExperimentError` whose `code` tells why, for example
  `dataset_not_found`, `dataset_empty`, `evaluator_not_found`, `insufficient_scope`,
  `missing_api_key`, or `timeout`. A read of the dataset or the result, a post of outputs, and the
  completion go again up to 2 times after a timeout, a network error, a 429, or a 5xx. The server
  skips an item run that it has. The request that makes the experiment goes again only after a
  429, thus a lost response or a 503 cannot make a second experiment. No request goes again after
  a 429 `quota_exceeded`, which a cap of the plan gives, or after a 429 whose `Retry-After` is
  more than 60 seconds: `run_experiment` raises at once with the message of the server. When the
  run stops after it made the experiment, also after Ctrl-C or a cancellation, `run_experiment`
  sends the completion before it raises: telemetry.dev then ends the experiment with the item runs
  that it got, or fails it when it got none.
- The key needs Run experiments in its Access on the API keys page (the `datasets:read` and
  `experiments:write` scopes). `run_experiment` uses the same
  API key and base URL as `get_prompt`, or its own `api_key` and `base_url`.
- The items send their traces with the key of the telemetry client, which needs Send telemetry. A
  key for one environment also sends the `experiment` environment when it has Run experiments.
  Without a client, without Send telemetry, with a key for another environment and no Run
  experiments, or when Accept telemetry is off in the project settings, the items have no trace
  and no cost. The export error says why, and the job summary of the experiment action says that
  the runs have no traces, with the reason of the ingest.
- When the ingest refuses a trace export because the key is not valid (401), for example after
  the key was revoked or its project was deleted, and the client sends with the key and the base
  URL of the run, `run_experiment` starts no more items and raises `ExperimentError` with `invalid_api_key`.

The outputs, the exceptions of failed tasks, the scorer reasons, and `metadata` go to telemetry.dev
and stay with the experiment, because they are its result. `capture_output`, `mask`, and the
capture setting of the environment in the project do not apply to them. They apply only to the
spans of the run.

### CI mode

When the `CI` variable is `true` or `1`, or with `ci=True`, `run_experiment` raises when the check
fails (`check_failed`) or when the experiment does not complete (`experiment_failed`), so the
process exits with an error. The error has the `result`. In GitHub Actions, the experiment also
records the repository, the commit, the run URL, and the number, the title, and the URL of the pull
request. The commit of a pull request is its head commit.

The [experiment action](../../actions/experiment) runs your eval script in a workflow, and posts
the result on the pull request. It gives `run_experiment` the `dataset` input in
`TELEMETRY_DEV_EXPERIMENT_DATASET`, which must agree with the `dataset` of the script, and the
`min-scores` input in `TELEMETRY_DEV_EXPERIMENT_MIN_SCORES`, which wins over `min_scores` for the
same name. Use the action as `telemetry-dev/telemetry/actions/experiment@experiment-action-v1`, a
tag that moves to each 1.x release of the action. In the action, a failed experiment with `ci=False`
shows its result but does not fail the job.

## Scores

`score` records a score on a trace, a span, or a session, for example the thumbs up or down of a
user on a reply:

```python
import telemetry_dev

# When the app replies, keep the trace id and the span id of the reply with the message:
with telemetry_dev.start_span("reply") as span:
    text = reply_to_customer(message)
    context = span.span.get_span_context()
    trace_id, span_id = f"{context.trace_id:032x}", f"{context.span_id:016x}"

# Later, when the user clicks thumbs down:
telemetry_dev.score(
    name="user_feedback", trace_id=trace_id, span_id=span_id, value=0, comment="Wrong amount"
)
```

- Give `trace_id`, `session_id`, or the two, and a `span_id` of the trace for a score on one span.
  With a `trace_id`, the score belongs to that trace and shows in the session of the trace, even
  when the `session_id` names another session.
  Give `value`, `label`, or the two. `user_feedback` takes the value 1 for up or 0 for down, and
  no label. A pass/fail score has the label `pass` with the value 1, or `fail` with 0.
- Like the telemetry functions, `score` never raises. It returns the id of the score, or `None`
  after it sends a `ScoreError` to `on_error`. It checks the score before it sends it
  (`invalid_score`). The trace id of a span from a client that is not enabled is all zeros, and
  `score` reports it as `invalid_score`.
- Give the `span_id` of the reply for feedback on one reply. The SDK puts all the turns of a session
  in one trace, so feedback with only a `trace_id` counts for the turn that started last before the
  feedback came, which can be a later turn than the reply.
- The rates of the dashboard count one `user_feedback` vote for each span, turn, or session: a
  later `user_feedback` score on the same span (on the same turn, for feedback with only a trace,
  or on the same session, for feedback with no trace) replaces the earlier one. The SDK sends
  feedback with no author, so all the feedback that the SDK sends on one span or one turn counts as
  one vote: the newest.
- `score` makes one request, with no retry. `score_async` runs it in a worker thread. The key
  needs Run experiments in its Access on the API keys page (the `scores:write` scope).

## Auto-metrics

Ended spans automatically record histograms (DELTA temporality, exported every 60s):

- `gen_ai.client.operation.duration` (unit `s`) for `chat`, `invoke_agent`, `embeddings`,
  `execute_tool`
- `gen_ai.client.token.usage` (unit `{token}`, attribute `gen_ai.token.type=input|output`) for
  `chat`, `invoke_agent`, `embeddings`
- `gen_ai.client.operation.time_to_first_chunk` (unit `s`) for `chat` when a finite, non-negative
  first-chunk timing is available.
- `gen_ai.client.operation.time_per_output_chunk` (unit `s`) for `chat` with two or more recorded
  output chunks, using the built-in OTLP exporter. Filtering applies before either streaming metric
  is emitted, including streams interrupted after receiving output.

Plain spans (`function`) record no metrics. Quiet intervals produce zero metric requests.

## Serverless

Use `export_mode="immediate"` and/or call `telemetry_dev.flush()` before the runtime freezes:

```python
telemetry_dev.init(export_mode="immediate")
...
telemetry_dev.flush()  # force-flush traces + logs + metrics
```

## Forking servers

A server that forks its workers from the process that called `init()`, as gunicorn,
`multiprocessing` with the `fork` start method, or `os.fork()`, needs no setup. Python runs the
fork hooks of the SDK and of OpenTelemetry in each worker, and the SDK does not wait in a worker
for a lock that a thread of the parent held at the fork.

uWSGI loads the app before it forks its workers, and by default it runs no Python fork hooks in
them. Traces and logs still go out, but the OpenTelemetry metric reader starts its thread again
only in a fork hook, so a worker sends metrics only when it calls `telemetry_dev.flush()`. Set one
of these uWSGI options:

- `lazy-apps = true`: each worker loads the app, and thus calls `init()` itself.
- `py-call-uwsgi-fork-hooks = true` (uWSGI 2.0.21 and later): uWSGI runs the Python fork hooks
  around each fork. Before 2.0.27, it runs only the hooks of the child, which is enough for the
  SDK.

Before uWSGI 2.0.27, Python threads run only with `enable-threads = true` or more than one
`threads`. The SDK sends telemetry from its own threads, so set one of them too, also with
`lazy-apps`.

## Bring your own OTel (`telemetry_dev.otel`)

If you already run an OpenTelemetry SDK, attach the telemetry.dev processor to your provider
instead of calling `init()`:

```python
from telemetry_dev.otel import TelemetrySpanProcessor

your_tracer_provider.add_span_processor(TelemetrySpanProcessor())  # reads TELEMETRY_DEV_API_KEY
```

If you need to wire your own span processor stack, create the telemetry.dev exporter directly:

```python
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from telemetry_dev.otel import create_telemetry_span_exporter

span_exporter = create_telemetry_span_exporter()
your_tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
```

`create_telemetry_span_exporter` takes `api_key`, `base_url`, and `timeout`, in seconds (default
`10.0`). The timeout works as the `timeout` option of `init` describes, also for each request of a
batch that is split.

`TelemetrySpanProcessor` remains available from the package root for compatibility:

```python
from telemetry_dev import TelemetrySpanProcessor
```

| Option | Default | Purpose |
| --- | --- | --- |
| `api_key` | `TELEMETRY_DEV_API_KEY` | Ingest key. Absent with no `span_exporter` = inert no-op. |
| `base_url` | `TELEMETRY_DEV_BASE_URL` or `https://api.telemetry.dev` | Base URL; trailing slashes are stripped. |
| `export_mode` | `"batched"` | `"batched"` or `"immediate"` span export. |
| `max_export_batch_size` | `64` | BatchSpanProcessor export batch size. |
| `schedule_delay_millis` | `1000` | BatchSpanProcessor schedule delay. |
| `max_queue_size` | `2048` | BatchSpanProcessor queue size. |
| `max_queue_bytes` | `67108864` (64 MiB) | Maximum size of the queued spans, counting each character of their string attribute values as one byte. A span is still queued when the queue is empty. Spans over the bound are dropped and reported to `on_error`. |
| `max_stream_bytes` | `67108864` (64 MiB) | Maximum output that provider integrations keep, across the process, for streams that have not ended (UTF-8 bytes of JSON). Each stream keeps at most `MAX_RECORD_BYTES` (16 MiB); while no other stream holds bytes in it, not even the few bytes a started stream holds before any output, a stream may grow to 16 MiB even past this bound. The bound is process-wide, so the span processor started last sets it. `None` selects the default; other values that are not non-negative integers or `math.inf` are reported to `on_error`, and the processor exports nothing. Output past either bound is not kept, and its span gets `telemetry.dev.capture.truncated`. The bound counts UTF-8 bytes, not Python memory, so each streamed text buffer holds more than it counts: up to 255 of its latest deltas as separate strings, at most about 22 KB, and either about 1.5% of its text on Python 3.10 and 3.11 or, on 3.12 and later, the room `StringIO` reserves to grow, up to about 25% of its text (50% on Windows). Text with a character outside Latin-1, such as an emoji, is stored at up to 4 bytes per character, so its buffer can hold up to about 4 times the bytes counted. |
| `export_timeout_millis` | `30000` | Passed to BatchSpanProcessor, which does not apply it. The telemetry.dev exporter applies a 10-second `timeout` to each request, as the `init` option describes. |
| `span_filter` | `None` | Export predicate `Callable[[ReadableSpan], bool]`; failures export the span. |
| `metrics` | `True` | Auto-record GenAI duration/token histograms for exported spans when an API key is available. |
| `service_name` | `OTEL_SERVICE_NAME` or `unknown_service` | `service.name` on the metrics resource. |
| `environment` | `TELEMETRY_DEV_ENVIRONMENT` or `production` | `deployment.environment.name` on the metrics resource. |
| `on_error` | `None` | Receives export errors of the telemetry.dev exporters and internal processor errors; errors are never raised into your code. A series of failed exports is one report. After an export reaches the ingest, the next failure is a new report. A `force_flush()` or `shutdown()` of the processor that `on_error` calls during an export returns at once (`force_flush()` returns `False`) and runs on a new thread. The process waits for a deferred `shutdown()` before it exits, and runs it at exit if its thread cannot start, unless the process is already exiting; it does not wait for a deferred `force_flush()`. |
| `span_exporter` | `None` | Advanced/test seam replacing the telemetry.dev OTLP trace exporter. |

Without an API key and without `span_exporter`, `TelemetrySpanProcessor()` is an inert no-op:
safe to attach unconditionally, with one warning per process. Auto-metrics are on by default for exported
GenAI spans, use the `service_name` / `environment` resource settings above, and are skipped
without an API key.

### Native Claude SDK spans

The Python `anthropic` SDK 1.14.0 and later emits OpenTelemetry spans natively. The Claude SDK uses the global tracer provider of the application.
To send these spans to telemetry.dev, register a global tracer provider with `TelemetrySpanProcessor`:

```sh
pip install telemetry-dev "anthropic>=1.14.0"
```

```python
from anthropic import Anthropic
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from telemetry_dev.otel import TelemetrySpanProcessor

provider = TracerProvider()
provider.add_span_processor(TelemetrySpanProcessor())
trace.set_tracer_provider(provider)

client = Anthropic()
client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=256,
    messages=[{"role": "user", "content": "Say hello."}],
)

provider.shutdown()
```

If you use `telemetry_dev.init(register_global=True)`, also pass `span_filter=lambda span: True`. The default filter of that mode exports only the spans of this SDK.

By default, the spans contain metadata only. To also send prompts and responses, set `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content`. The client reads this variable one time, when you make the client.

Do not use the native spans and `telemetry-dev-anthropic` together. If you use the two, each request has two spans.

You can also send the native spans without this package. Use an OTLP/HTTP protobuf exporter:

```sh
pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
```

```python
import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

exporter = OTLPSpanExporter(
    endpoint="https://api.telemetry.dev/v1/traces",
    headers={"Authorization": f"Bearer {os.environ['TELEMETRY_DEV_API_KEY']}"},
)
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(exporter))
trace.set_tracer_provider(provider)
```

The Claude API can also send server-side spans to telemetry.dev through a Console destination. Set the endpoint to `https://api.telemetry.dev`. Set the `Authorization` header to `Bearer <telemetry.dev API key>`. For more information, refer to [Claude Platform](https://telemetry.dev/docs/integrations/claude-platform).

When the SDK and the Claude API send the spans of a request to the same telemetry.dev project, telemetry.dev counts the tokens of the request one time, from the API span. The SDK span stays in the trace with no tokens. telemetry.dev matches the two spans by the request ID or the response ID, so the API span does not have to be a child of the SDK span. If the Console destination uses an API key that is scoped to one environment, its API spans take over only the SDK spans of that environment.

## Limitations

- `register_global=True` cannot be undone on `shutdown()`: OpenTelemetry Python has no public
  API to unregister a global `TracerProvider`, so a later `init(register_global=True)` in the
  same process cannot reclaim the global slot. Prefer the isolated default (or the BYO
  processor) for processes that re-initialize.

## Development

Uses [uv](https://docs.astral.sh/uv/):

```sh
uv sync                 # install (writes uv.lock)
uv run pytest           # tests
uv run ruff format .    # format
uv run ruff check .     # lint
uv run pyright          # type-check
uv build                # build wheel + sdist
```

`examples/quickstart.py` is runnable against a real ingest:
`TELEMETRY_DEV_API_KEY=td_live_... uv run examples/quickstart.py`.

## License

MIT. See [LICENSE](https://github.com/telemetry-dev/telemetry/blob/main/sdks/python/LICENSE).
