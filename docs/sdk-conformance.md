# SDK conformance: the cross-language contract

`@telemetry-dev/sdk` (TypeScript, `packages/sdk`) and `telemetry-dev` (Python, `sdks/python`)
must emit byte-compatible OTLP for the same logical input. This document defines that contract,
and it is the only copy: the product repository reads it from its pinned commit of this
repository, so a change to the contract lands here, with the SDK change that makes it. The
ingestion assertions and database-backed e2e harness live in the separate private product
repository, not this SDK workspace. Paths below refer to that product repository:

- `apps/ingest/conformance/sdk_conformance.ts` — the row assertions (C1-C32 below), which the
  drivers next to it check against real ClickHouse rows. The drivers send real HTTP to the ingest
  server.
- `apps/ingest/conformance/sdk_otlp.conformance.ts` — TypeScript SDK, capture-fetch, then each post
  replayed to the ingest server.
- `apps/ingest/conformance/python_sdk_otlp.conformance.ts` — Python SDK, scenario driven by
  `sdks/python/tests/e2e_scenarios.py`, and the experiment scenario by
  `apps/ingest/conformance/fixtures/python_experiment_scenario.py` against a stub of the Evals
  routes that passes OTLP posts on to the server, and the capture-off run by
  `apps/ingest/conformance/fixtures/python_capture_off_scenario.py` through a recording proxy
  (skipped with a warning when `uv` is missing; CI must not skip it).
- `apps/ingest/conformance/ai_sdk_otlp.conformance.ts` — the AI SDK integration.

## Attribute contract

| SDK field (TS / Py)                                                                                                                                                                                                                                                                                                                                                                                                   | Wire attribute                                                                                                                       | Notes                                                                                                                                                                                                                                                                                                                                              |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `type: "span"`                                                                                                                                                                                                                                                                                                                                                                                                        | `gen_ai.operation.name = "function"`                                                                                                 | Always explicit, so the ingest never guesses it from other `gen_ai.*` keys, such as a caller-set `gen_ai.agent.name`                                                                                                                                                                                                                               |
| `type: "generation"`                                                                                                                                                                                                                                                                                                                                                                                                  | `gen_ai.operation.name = "chat"`                                                                                                     |                                                                                                                                                                                                                                                                                                                                                    |
| `type: "tool"`                                                                                                                                                                                                                                                                                                                                                                                                        | `gen_ai.operation.name = "execute_tool"`                                                                                             |                                                                                                                                                                                                                                                                                                                                                    |
| `type: "agent"`                                                                                                                                                                                                                                                                                                                                                                                                       | `gen_ai.operation.name = "invoke_agent"`                                                                                             |                                                                                                                                                                                                                                                                                                                                                    |
| `type: "embedding"`                                                                                                                                                                                                                                                                                                                                                                                                   | `gen_ai.operation.name = "embeddings"`                                                                                               |                                                                                                                                                                                                                                                                                                                                                    |
| `input` / `output`                                                                                                                                                                                                                                                                                                                                                                                                    | `gen_ai.input.messages` / `gen_ai.output.messages` (`gen_ai.tool.call.arguments` / `gen_ai.tool.call.result` for tools)              | mask → JSON stringify → truncate; gated by capture flags                                                                                                                                                                                                                                                                                           |
| `attributes["telemetry.dev.capture.truncated"]`                                                                                                                                                                                                                                                                                                                                                                       | `telemetry.dev.capture.truncated = true`                                                                                             | captured telemetry is incomplete                                                                                                                                                                                                                                                                                                                   |
| — (set by the exporters)                                                                                                                                                                                                                                                                                                                                                                                              | `telemetry.dev.capture.omitted = "project"`                                                                                          | the exporters left content out because the project's capture answer was `off` or unknown (see Capture below)                                                                                                                                                                                                                                       |
| `model`, `provider`                                                                                                                                                                                                                                                                                                                                                                                                   | `gen_ai.request.model`, `gen_ai.provider.name`                                                                                       |                                                                                                                                                                                                                                                                                                                                                    |
| `systemInstructions` / `system_instructions`                                                                                                                                                                                                                                                                                                                                                                          | `gen_ai.system_instructions`                                                                                                         | gated by captureInput                                                                                                                                                                                                                                                                                                                              |
| `responseModel`, `responseId`, `outputType`                                                                                                                                                                                                                                                                                                                                                                           | `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.output.type`                                                                  | with provider `anthropic`, a Claude Platform API request span with the same response id counts the usage instead                                                                                                                                                                                                                                   |
| `usage.{inputTokens,outputTokens,totalTokens,cacheReadInputTokens,cacheCreationInputTokens,reasoningOutputTokens}`                                                                                                                                                                                                                                                                                                    | `gen_ai.usage.{input_tokens,output_tokens,total_tokens,cache_read.input_tokens,cache_creation.input_tokens,reasoning.output_tokens}` | aggregate input tokens include cache reads and cache writes                                                                                                                                                                                                                                                                                        |
| `usage.{textInputTokens,textOutputTokens,textCacheReadInputTokens,imageInputTokens,imageOutputTokens,imageCacheReadInputTokens,audioInputTokens,audioOutputTokens,audioCacheReadInputTokens}` / `usage.{text_input_tokens,text_output_tokens,text_cache_read_input_tokens,image_input_tokens,image_output_tokens,image_cache_read_input_tokens,audio_input_tokens,audio_output_tokens,audio_cache_read_input_tokens}` | `gen_ai.usage.{text,image,audio}.{input_tokens,output_tokens,cache_read.input_tokens}`                                               | flat TypeScript / Python modality fields; SDK usage objects drop unknown keys                                                                                                                                                                                                                                                                      |
| `costUsd` / `cost_usd`                                                                                                                                                                                                                                                                                                                                                                                                | `gen_ai.usage.cost` (number)                                                                                                         | optional override; server pricing (`apps/ingest/crates/telemetry/src/pricing`) is the default                                                                                                                                                                                                                                                      |
| `finishReason`                                                                                                                                                                                                                                                                                                                                                                                                        | `gen_ai.response.finish_reasons = [value]`                                                                                           | single-element array                                                                                                                                                                                                                                                                                                                               |
| sampling params                                                                                                                                                                                                                                                                                                                                                                                                       | `gen_ai.request.{temperature,top_p,top_k,max_tokens,stop_sequences,seed,frequency_penalty,presence_penalty}`                         | flat fields                                                                                                                                                                                                                                                                                                                                        |
| `timeToFirstChunkMs` / `time_to_first_chunk_ms`                                                                                                                                                                                                                                                                                                                                                                       | `gen_ai.response.time_to_first_chunk`                                                                                                | **seconds** on the wire (key has no `ms` suffix; ingest multiplies by 1000)                                                                                                                                                                                                                                                                        |
| `toolName`, `toolCallId`, `toolDescription`                                                                                                                                                                                                                                                                                                                                                                           | `gen_ai.tool.{name,call.id,description}`                                                                                             | `gen_ai.tool.name` defaults to the span name of a `type: "tool"` span, unless it is `execute_tool` or starts with `execute_tool `                                                                                                                                                                                                                  |
| `agentName`, `agentId`                                                                                                                                                                                                                                                                                                                                                                                                | `gen_ai.agent.{name,id}`                                                                                                             | `gen_ai.agent.name` defaults to the span name of a `type: "agent"` span, unless it is `invoke_agent` or starts with `invoke_agent `                                                                                                                                                                                                                |
| `metadata.<k>` (per span)                                                                                                                                                                                                                                                                                                                                                                                             | `td.metadata.<k>`                                                                                                                    | reserved keys `userId`/`sessionId`/`user_id`/`session_id` dropped with a debug warning; never passed through the mask                                                                                                                                                                                                                              |
| `propagateAttributes userId`                                                                                                                                                                                                                                                                                                                                                                                          | `user.id` on EVERY span/log in scope                                                                                                 | stamped by the span processor's onStart                                                                                                                                                                                                                                                                                                            |
| `propagateAttributes sessionId`                                                                                                                                                                                                                                                                                                                                                                                       | `gen_ai.conversation.id` on EVERY span/log in scope                                                                                  | never `session.id`                                                                                                                                                                                                                                                                                                                                 |
| `propagateAttributes sessionId` on a span that starts with no active parent                                                                                                                                                                                                                                                                                                                                           | remote parent: trace id = SHA-256(apiKey ‖ 0x00 ‖ sessionId)[0:16], parent span id = digest[16:24]                                   | one trace per session per API key; the parent span is never emitted                                                                                                                                                                                                                                                                                |
| `propagateAttributes sandbox` / `propagate_attributes(sandbox=SandboxRef(...))`                                                                                                                                                                                                                                                                                                                                       | `sandbox.provider`, `sandbox.id`, `sandbox.session.id`, `sandbox.template.id` on EVERY span/log in scope                             | only the fields given; an inner sandbox replaces the outer one whole; a span that names another sandbox (another provider, or another id than the scope's) keeps its provider and id and drops the scope's other ids                                                                                                                               |
| `init({sessionMode: "process"})` / `init(session_mode="process")`                                                                                                                                                                                                                                                                                                                                                     | fresh UUID as `gen_ai.conversation.id` on spans/logs without an explicit or propagated session                                       | opt-in per enabled initialization; explicit/propagated sessions win; valid parent trace context is never replaced                                                                                                                                                                                                                                  |
| error                                                                                                                                                                                                                                                                                                                                                                                                                 | span status ERROR + `error.type` + `exception` event (`exception.type/message/stacktrace`, `log.severity_number: 17`)                |                                                                                                                                                                                                                                                                                                                                                    |
| `log()`                                                                                                                                                                                                                                                                                                                                                                                                               | OTLP log record to `/v1/logs` (always; never span events)                                                                            | severity debug=5/info=9/warn=13/error=17; trace-correlated via active context                                                                                                                                                                                                                                                                      |
| `withPrompt(prompt, fn)` / `with with_prompt(prompt):` → `prompt.name`                                                                                                                                                                                                                                                                                                                                                | `td.prompt.name`                                                                                                                     | on model-call spans that start in scope: operation `chat`, `text_completion`, or `generate_content`                                                                                                                                                                                                                                                |
| outside a scope: a message object that `compile()` of a chat prompt returned, in the request messages of a provider integration                                                                                                                                                                                                                                                                                       | `td.prompt.name`, `td.prompt.version`, `td.prompt.label`                                                                             | on the `chat` spans of the provider integrations listed in [Prompts](#prompts); the scope wins                                                                                                                                                                                                                                                     |
| `prompt.version`                                                                                                                                                                                                                                                                                                                                                                                                      | `td.prompt.version` (int)                                                                                                            | omitted for a fallback prompt (`version` null / None)                                                                                                                                                                                                                                                                                              |
| `prompt.label`                                                                                                                                                                                                                                                                                                                                                                                                        | `td.prompt.label`                                                                                                                    | only for a fetch by label; a fetch without label or version is the `production` label                                                                                                                                                                                                                                                              |
| variables of the last `prompt.compile()` before `withPrompt` / `with_prompt` starts, or in its scope; outside a scope, of the newest `compile()` that made a message of the request                                                                                                                                                                                                                                   | `td.prompt.variables` (JSON object)                                                                                                  | mask → JSON stringify; past the limit the longest values are cut one by one, each to a text that ends with the marker, when the keys and a marker for each cut value fit, so the JSON stays an object with every key; otherwise the whole JSON is cut and can lose keys and stop being valid JSON; gated by the effective captureInput of the span |
| `runExperiment` / `run_experiment` → each span and log record of an item run                                                                                                                                                                                                                                                                                                                                          | `td.experiment.id`                                                                                                                   | the id that `POST /v1/experiments` returns; set like a propagated attribute, so the provider integration spans get it                                                                                                                                                                                                                              |
| the item of the run                                                                                                                                                                                                                                                                                                                                                                                                   | `td.dataset.item_id`                                                                                                                 | the `id` of the dataset item: its key, the same across dataset versions                                                                                                                                                                                                                                                                            |
| the item run                                                                                                                                                                                                                                                                                                                                                                                                          | `gen_ai.conversation.id = "<experiment id>:<item id>:<run index>"`                                                                   | one session and one trace for each run; replaces an ambient or process session, and the run drops the active span                                                                                                                                                                                                                                  |
| the root span of an item run                                                                                                                                                                                                                                                                                                                                                                                          | name `experiment <experiment name>`, `gen_ai.operation.name = "function"`                                                            | `input` is the item input; `output` is the task result; gated by capture flags                                                                                                                                                                                                                                                                     |

`error.type` and `exception.type` are the error's class name, with two exceptions that both SDKs
apply the same way. An error with an HTTP status (400–599) and a code that is not only digits records the code,
such as openai's `insufficient_quota` on a `RateLimitError`. A generic provider error class
(TypeScript `Error`, `APIError`, `ApiError`, `AI_APICallError`, `AI_StreamProviderError`; Python
`Exception`, `APIError`, `APIStatusError`, `ClientError`, `ServerError`, `EventStreamError`) records
its code, else its HTTP status as a string (`429`), else the provider's error type
(`overloaded_error` from an Anthropic stream; Python also reads botocore's `response.Error.Code`,
with its first letter in upper case, so a Bedrock stream's `modelStreamErrorException` records
`ModelStreamErrorException` as in TypeScript). TypeScript records the AI SDK's `AI_RetryError` as
its last error. A thrown value that is not an Error keeps the fallback it had before: `Error` in the
core SDKs, `tool_error` or `error` in the AI SDK integration.

A failure that a provider reports in a response body or a stream event, not as an HTTP error, is
recorded with the same rule: the integrations build it as a plain `Error` (TypeScript) or
`Exception` (Python) with the provider's `code` and a `type` that names the failure. Thus a
`response.failed` with `rate_limit_exceeded` records `rate_limit_exceeded`, one without a code
records `response.failed`, an OpenRouter numeric code records it as an HTTP status (`502`), and a
failed Google video operation records the `google.rpc.Code` name of its status (`RESOURCE_EXHAUSTED`).

`SpanHandle.serializeContent(value, key)` / `SpanHandle.serialize_content(value, key)` returns
what `input` / `output` would emit for `value` under `key`: mask → JSON stringify → truncate. It
returns `undefined` / `None` when the mask throws, the value cannot be serialized, or there is no
client, and never checks the capture flags. Integrations use it for content they write to other
attributes. A TypeScript mask that returns `undefined` omits the value; Python has no equivalent,
and a mask returning `None` serializes as `null`, like a TypeScript mask returning `null`.

Captured JSON uses `JSON.stringify` number spelling and property order: no separator whitespace,
non-finite numbers become `null`, negative zero becomes `0`, and array-index keys precede other
keys in numeric order. Other string keys retain insertion order. Python integers outside the safe
integer range are converted to binary64 numbers, as JavaScript does when reading JSON. JSON
strings escape lone surrogates and preserve valid non-ASCII characters. Provider JSON attributes
and Anthropic stream-size accounting use the same encoder. Native numeric OTLP attributes are
not JSON strings and are unchanged.

Raw string inputs still pass through without JSON quotes, and Python-only objects retain the
`repr` fallback (Bedrock unknown content blocks use `str`). Truncation counts UTF-16 units. At a
cut inside a surrogate pair, both SDKs drop the partial character instead of keeping a lone high
surrogate.

The mask never sees per-span or propagated metadata or raw span attributes. TypeScript `log()`
passes log attributes other than numbers and booleans through the mask; Python `log()` does not
mask log attributes.

Anthropic integrations record advisor tokens separately from executor `gen_ai.usage.*` under
`anthropic.advisor.usage.{input_tokens,output_tokens,cache_read_input_tokens,cache_creation_input_tokens}`.
Advisor input tokens exclude cache reads and writes, matching Anthropic's native counters.
`anthropic.advisor.model` identifies the model for pricing. Missing or conflicting model identities
omit that attribute, retain the counters, and set `telemetry.dev.capture.truncated = true`.
Counters sum advisor entries in the last 1,000 iterations; longer lists also set the truncation flag.
Streaming replaces cumulative usage snapshots rather than adding them. Absent counters stay absent;
zero counters remain zero. Advisor tokens do not change executor usage or its model.

A model span whose response ran a provider-hosted tool in a container records that container as
its sandbox: `sandbox.provider` is `openai` with `sandbox.id` from the first output item with a
`container_id` (such as a `code_interpreter_call`), or `anthropic` with `sandbox.id` from the
response's `container.id` (a stream reads it from `message_start` or the last `message_delta` that
has one); the LiteLLM integration reads the OpenAI container the same way from a Responses
response. The id is recorded with output capture off. Requests that reuse a container share its id.
Inside a `propagateAttributes` sandbox scope, such a span keeps its own provider and id and drops
the scope's session and template ids.

Model spans list the tools offered to the model in `gen_ai.tool.definitions`, a JSON array of
`{type, name, description, parameters}`: `type` is `function` for a tool the app defines and the
provider's own type for a built-in tool, and `parameters` is the JSON Schema of the tool's input.
The Anthropic, OpenAI, OpenRouter, LiteLLM, Bedrock Converse, Google GenAI, LangChain, and AI SDK
integrations record it. Each tool's `type` and `name` are recorded regardless of capture flags.
`description` and `parameters` are prompt content: they are recorded only with input capture on,
and pass through `mask`. The core SDKs apply the same rule to a raw `gen_ai.tool.definitions`
attribute, given as JSON text or as an array of one JSON text per tool: with input capture off
they keep only `type` and `name`, and they also keep only those when the whole list, masked or
not, is longer than the attribute length limit (0 included, as for other content), so that the
value stays JSON. The names follow the limit of raw attributes, where 0 sets no limit; when they
do not fit, the attribute is left out. A value that is not
such a list is kept as it is with input capture on and no mask, and dropped otherwise.

Shared constants: env vars `TELEMETRY_DEV_API_KEY` / `TELEMETRY_DEV_BASE_URL` (default
`https://api.telemetry.dev`, for telemetry export and `getPrompt` / `get_prompt`; earlier releases
used `https://ingest.telemetry.dev`, another hostname for the same service) /
`TELEMETRY_DEV_ENVIRONMENT` (default `production`) /
`OTEL_SERVICE_NAME` (default `unknown_service`); no default truncation cap, so each captured value
is sent whole; a configured cap counts UTF-16 units **including** the `...[truncated]` marker
(custom caps shorter than the marker retain its prefix); export requests of at most 16 MiB, the
ingest's decompressed body limit: a larger batch is split, its requests stop at the first that
fails, and the batch fails; a span or log record that is larger by itself has its longest string
values (attributes, or a log record's message) cut with the marker and gets
`telemetry.dev.capture.truncated = true` (a record that still does not fit, because its events or
array attributes hold the excess, is dropped, and a batch of only dropped records neither fails nor
ends a series of failed exports); both cases are reported to `onError` / `on_error`; TypeScript
batch defaults 64/1000ms/2048/30000ms; the export timeout (TypeScript
`exportTimeoutMillis`, Python `timeout`) applies to each export request, so each request of a split
batch has its own; in batched mode, the span queue and the log queue each hold at most 2048 records
and 64 MiB of string values (each UTF-16 unit, or each Python character, counted as one byte; a
record into an empty queue is always held); a record over either bound is dropped, and the first
drop of a series is reported; provider integrations keep at most 16 MiB of the output of one
stream (`MAX_RECORD_BYTES`), and the output kept by streams that have not ended shares one
process-wide bound (TypeScript `batch.maxStreamBytes`, Python `max_stream_bytes`, default 64 MiB;
while no other stream holds bytes in it, not even the few bytes a started stream holds before any output, a stream may grow to 16 MiB even past it); output past
either bound is not kept, and its span gets `telemetry.dev.capture.truncated = true`;
instrumentation scopes `@telemetry-dev/sdk` and `telemetry_dev` (both
classify as framework `otel`, except a span with a `langchain.run.id` attribute, which
`@telemetry-dev/langchain` sets and which classifies as framework `langchain`).

The SDK allowlists above drop unknown keys in SDK usage objects. Ingest reports
`unrecognized_usage_attribute` for unknown numeric `gen_ai.usage.*`, `ai.usage.*`, and
`llm.token_count.*` token attributes and for unknown cost aliases such as `td.cost`, received through
OTLP or another raw-attribute path, when the matching stored token or cost field stays empty.

Session mode defaults to `explicit`, preserving independent root traces. `process` mode creates a
new opaque UUID for each enabled SDK initialization and reuses it only for that client's lifetime.
Shutdown followed by init, or re-init replacement, creates a new UUID. It is not a machine-,
deployment-, or cross-process session. Invalid modes fail open through `onError` / `on_error`;
disabled and missing-key initialization remains a no-op and does not create a session.

Delivery: `flush()` returns `{ ok: true }` / `FlushResult(ok=True)`, or `ok: false` with a reason:
`not_initialized`, `disabled` (`enabled: false`), `no_api_key`, `invalid_options`, `shut_down`
(a disabled client keeps its own reason after shutdown), or `export_failed` with the error of the
last failed export since an export reached the ingest or during this flush; with `waitUntil`,
TypeScript adds `pending: true`. A failed export of a span or log exporter override since the
previous flush, or another failure that no exporter of the SDK reported, fails only the next flush
and reaches `onError` once; with `waitUntil`, or when shutdown takes it, it only reaches `onError`.
A failed metric exporter or metric reader override is not observed. In Python, when `timeout_s` runs out before traces, logs, and
metrics are all flushed, or a provider reports that it did not finish, the flush returns
`export_failed` with a `TimeoutError` and skips the rest, whose data may still be sent. Without an
API key, an enabled init, `TelemetrySpanProcessor`, span exporter with no exporter override, or
standalone integration (`@telemetry-dev/ai-sdk`, `@telemetry-dev/tanstack-ai`) warns once per
process on stderr, unless the log level is
`error` or `silent`; `enabled: false` never warns. The first failed export of a series is one line
that says what to check (the key for a 401 or a header value it cannot hold, the network and the
ingest URL for an unreachable ingest or a timeout). OTLP exports retry a 429, 502, 503, 504, or an unreachable ingest twice,
after 100 ms and 500 ms or the `Retry-After` delay, end at once when `Retry-After` is over 2 s, and
stop at the export timeout.

Capture: every OTLP success of the ingest carries `x-telemetry-dev-capture: on|off`, which is
`off` when the project drops content for any environment of the request (a stored redaction
pattern that the ingest cannot compile turns it off for every environment, and a retry of a batch
that the ingest already accepted, which it does not decode again, gets `off` when the project drops
content for any of its environments). The exporters of an
SDK client, of `TelemetrySpanProcessor`, of the span exporter that the SDKs build
(`createTelemetrySpanExporter` / `create_telemetry_span_exporter`), and of the generation
emitter share one answer. Before their first span or log export they send one probe: a POST to
the export path with the `x-telemetry-dev-capture-probe` header and an OTLP/JSON body that has the
records' resource and no records, which the ingest answers with a 200 that stores nothing; one
attempt, at most 2 s or the export timeout. While the answer is `off` or unknown (a failed or
refused probe, which is not repeated), the exporters remove these attributes from spans and log
records: `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`,
`gen_ai.prompt`, `gen_ai.completion`, `gen_ai.output.type`, `gen_ai.tool.call.arguments`,
`gen_ai.tool.call.result`, `gen_ai.tool.description`, `td.prompt.variables`,
`process.command_line`, `process.working_directory`, `pi.cwd`, `omp.cwd`, `cursor.workspace`,
`cursor.file_path`,
`google_genai.response.{grounding_metadata,url_context_metadata,block_reason_message}`,
`ai.prompt`, `ai.prompt.messages`, `ai.prompt.tools`, `ai.schema`, `ai.toolCall.args`,
`ai.toolCall.result`, `ai.response.{text,object,toolCalls,reasoning,files,providerMetadata}`,
`ai.value`, `ai.values`, `ai.embedding`, `ai.embeddings`, `ai.documents`, `ai.ranking`,
`ai.evaluation.{questions,state,answers}`,
and `exception.message` and `exception.stacktrace` (from exception events and log attributes);
`gen_ai.tool.definitions` keeps each tool's `type` and `name`. A record that lost content gets
`telemetry.dev.capture.omitted = "project"`. Span names, event names, other event attributes
such as `log.message`, log bodies, metadata, status messages, and other attributes are sent as
recorded, and the ingest's capture rules drop the rest of what it
recognizes as content. Each later span or log response updates the answer, unless a response to a
request sent later already did; a metric response does not, because the metrics resource can
name another environment. A 2xx without the header counts as `on`. So does the
empty-payload 400 (`Request contains no …`) that an older ingest gives the probe; that ingest also
records the probe as an `empty_payload` ingestion error. Any other 400 to the probe leaves the
answer unknown. Exporters that
an application builds itself with `createTraceExporter` or `createLogExporter` without a
`capture` policy, and exporter overrides, send records as recorded.

Auto-metrics: `gen_ai.client.operation.duration` (unit `s`) for operations
{chat, invoke_agent, embeddings, execute_tool}; `gen_ai.client.token.usage` (unit `{token}`,
`gen_ai.token.type` input|output) for {chat, invoke_agent, embeddings}; nothing for `function`.
`gen_ai.client.operation.time_to_first_chunk` (unit `s`) records one sample for a `chat` span
with a finite, non-negative `gen_ai.response.time_to_first_chunk` value. Missing timings do not
produce a sample. `gen_ai.client.operation.time_per_output_chunk` (unit `s`) records the interval
between consecutive nonempty output chunks for `chat` spans. Usage-only and control events do not
count. Zero or one output chunk produces no interval. These are client-observed timings, not
server token timings; pull-based streams include time the consumer spends between reads.
Both metrics are recorded only after the span passes filtering at span end, including spans that
fail after receiving output. Chunk intervals use fixed-size histogram state, not retained samples;
completed spans merge into at most 2,000 attribute sets per export, including an
`otel.metric.overflow=true` series. No synthetic exemplars are generated for chunk intervals.
In Python, this exact aggregate merge is available only with the built-in OTLP metric exporter.
Passing a custom `metric_reader` preserves duration, token usage, and time-to-first-chunk metrics,
but disables time-per-output-chunk because OpenTelemetry Python 1.x has no public aggregate-input
or `MetricProducer` API. The first accepted span with intervals reports the limitation once through
`on_error` and the SDK logger; no undrainable aggregate is retained.
The metrics use DELTA temporality and the bucket boundaries in `packages/otel/src/metrics.ts`.

## OpenAI Agents SDK

`@telemetry-dev/openai-agents` and `telemetry-dev-openai-agents` map the traces of the OpenAI
Agents SDK to spans by the same table. Each Agents trace gets a root span of `type: "span"`, named
after the trace, with `openai_agents.trace_id` and, when the trace has a `groupId` (`group_id`
in Python), `gen_ai.conversation.id`. Every other span keeps its Agents parent, or the root when the parent
is unknown.

| Agents span              | Span name                | `type`       | Fields                                                                                                                                         |
| ------------------------ | ------------------------ | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `agent`                  | `invoke_agent {name}`    | `agent`      | `agentName`; `openai_agents.agent.{tools,handoffs,output_type}`                                                                                |
| `task`                   | `task {name}`            | `span`       |                                                                                                                                                |
| `turn`                   | `turn {n}`               | `span`       | `openai_agents.turn`                                                                                                                           |
| `response`, `generation` | `chat {model}`           | `generation` | model, response model and id (for `generation`, Python only on streamed calls), usage, input, output; `provider: "openai"` only for `response` |
| `function`               | `execute_tool {name}`    | `tool`       | `toolName`, `toolCallId`, input, output; `openai_agents.mcp.server`                                                                            |
| `handoff`                | `handoff {from} -> {to}` | `span`       | `openai_agents.handoff.{from,to}`                                                                                                              |
| `guardrail`              | `guardrail {name}`       | `span`       | `openai_agents.guardrail.{name,triggered}`                                                                                                     |
| `mcp_tools`              | `mcp_tools {server}`     | `span`       | `openai_agents.mcp.tool_count`                                                                                                                 |
| `custom` `sandbox.*`     | its name                 | `span`       | `sandbox.operation`; see below for `sandbox.exec` and for the `sandbox.*` identity of an agent's spans                                         |
| other `custom`           | its name                 | `span`       | string, number, and boolean values of its data as metadata                                                                                     |

Only `chat` spans carry usage: task, turn, and agent spans repeat the totals of their calls.
`toolCallId` comes from the tool call of the same name and arguments, else the same name, in the
output of the model call under the same parent; the Agents SDK puts no call id on tool spans.
The `exec_command` and `write_stdin` tool spans get `process.exit.code` from the
`Process exited with code N` line in the header of their output; a non-zero code does not mark the
span failed.

The two Agents SDKs record `sandbox.exec` differently. In TypeScript its data holds the command and
working directory, sent as `process.command_line` and `process.working_directory` input content. In
Python its data holds the exit code, sent as `process.exit.code`; the Agents SDK marks a non-zero
exit as an error, and the span is not marked failed.

The `sandbox.create_session` or `sandbox.resume_session` span of an agent, and every span of that
agent that ends after it, such as its tool calls, its `sandbox.exec` spans, and its own `agent`
span, get `sandbox.provider` (the Agents SDK backend id, such as `e2b` or `unix_local`). A span
belongs to the agent of its nearest `agent` ancestor, or for a `sandbox.*` span without one, such as
`sandbox.shutdown`, to the agent its data names, in the run of its nearest `task` ancestor, so runs
of the same agent in one trace keep their own sandboxes. A `sandbox.*` span with no such session, as
for a session the caller passed to the run, takes `sandbox.provider` from its own data
(`backend_id`, else the Python Agents SDK's `sandbox.backend`). When the sandbox client is wrapped
by `instrumentSandboxClient` / `instrument_sandbox_client`, the spans also get `sandbox.id`: the
`sandboxId` / `sandbox_id` of the session's current state, else its `containerId` / `container_id`
(Docker), else its `sandboxName` / `sandbox_name` (Blaxel), read when each span ends; a backend
whose state has none of these, such as Unix-local, sends no id. Modal and Vercel set the id when the
session starts, after the create span ends, so there only the later spans have it. The id is never
written into the Agents span data, which other trace processors also read. A `chat` span whose
response ran a hosted tool in a container gets `sandbox.provider` `openai` and the container's
`sandbox.id` instead of the agent's sandbox; the Agents SDK keeps that response only with sensitive
data on.

The root ends when the trace ends, or, for a trace with no open span, at a flush or shutdown, at
the end of its last span. The TypeScript Agents SDK does not end the trace of a run that throws, so
there the root also ends when a top-level `task` or `agent` span ends with an error; the Python
Agents SDK ends the trace either way. A processor keeps the roots of the 10,000
most recently active traces, so spans that end later still nest under them.

## Claude Agent SDK

`@telemetry-dev/claude-agent-sdk` and `telemetry-dev-claude-agent-sdk` make their spans from the
message stream only, with no hooks: a hook would change how the SDK ends a run, and the Python SDK
has fewer hook events, so the stream is the one source both languages share. The TypeScript
package traces `query()`; the Python package traces `query()` and `ClaudeSDKClient`, where each
turn nests under the context of the `client.query()` call that sent its prompt. Both turn on
`includePartialMessages` (`include_partial_messages`) and `forwardSubagentText`
(`forward_subagent_text`) and remove what the application did not ask for.

| Stream source                                                                                      | Span name                 | `type`       | Fields                                                                                                                                                                                                                                                                                                                        |
| -------------------------------------------------------------------------------------------------- | ------------------------- | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| first message of a turn, to its `result`                                                           | `invoke_agent {name}`     | `agent`      | input: the user messages that `user_message_uuids` names; output: the result text; `gen_ai.conversation.id` from `session_id` unless propagated; `claude_agent_sdk.{result.subtype,terminal_reason,num_turns,turn.origin,turn.cancelled,permission_denials,mcp_servers.failed,system_prompt.preset}`; failed unless cancelled |
| `message_start` to the last block of one assistant message ID                                      | `chat {model}`            | `generation` | `provider: "anthropic"`, model, `responseId` (message ID), `anthropic.request.id`, history input, output, system instructions, `gen_ai.tool.definitions`, finish reason, `http.request.resend_count` and `api_retry` events; usage from stream events only                                                                    |
| growth of `modelUsage` that no `chat` span recorded, per `result`                                  | `chat {model}`            | `generation` | model, usage, `claude_agent_sdk.usage_only`; none for the first result of a resumed session or a result with zero usage                                                                                                                                                                                                       |
| `tool_use` block to its `tool_result` block                                                        | `execute_tool {name}`     | `tool`       | `toolName`, `toolCallId`, input, output, `claude_agent_sdk.mcp_server`; `claude_agent_sdk.permission.{decision,source,reason}`; `claude_agent_sdk.tool.detached`; failed on `is_error` unless denied                                                                                                                          |
| `task_started` of an Agent tool call, to its result or, in the background, its `task_notification` | `invoke_agent {subagent}` | `agent`      | `agentName` (subagent type), `agentId`, input: the prompt; its `chat` spans get the prompt of `options.agents` as system instructions                                                                                                                                                                                         |

Only `chat` spans with stream events, today those of the main loop, and usage spans carry
tokens, so each token counts once. A streamed `chat` span ends at `message_stop`, also when a tool
result arrives before it. Neither package sends `total_cost_usd`. Both keep
`TELEMETRY_DEV_API_KEY` from Claude Code: TypeScript removes it from the environment, and Python,
whose SDK merges `options.env` over the inherited environment, sets it empty. Both set Claude
Code's `OTEL_TRACES_EXPORTER` without `otlp` when its trace endpoint is telemetry.dev, since two
client spans of one model call would both count. In Python these safeguards apply to the SDK's
subprocess transport. Custom transports must clear the key and configure exporters themselves.

The Python SDK's messages carry no request ID and no subagent ID, so Python `chat` spans have no
`anthropic.request.id` and subagent spans no `agentId`. Python `tool()` handlers receive only
their arguments, so a handler finds its tool call by the tool name and arguments of the SDK MCP
`tools/call` request that carried the call ID.

## Prompts

`getPrompt(name, options)` / `get_prompt(name, ...)` send `GET {baseUrl}/v1/prompts?name=<name>`
with `label=<label>` (default `production`) or `version=<n>`, the `Authorization: Bearer <key>`
header, and the SDK header. `{baseUrl}` is the `baseUrl` / `base_url` option, then the base URL of
an enabled `init()`, then `TELEMETRY_DEV_BASE_URL`, then `https://api.telemetry.dev`, so prompts
come from the host that telemetry goes to. For the prompt request, an empty value counts as unset.
The two SDKs keep one copy per base URL, API key fingerprint, name, and label or version.
Concurrent calls share one fetch.

- Cache: when the copy is older than `cacheTtlSeconds` / `cache_ttl_seconds` (default 60), a call
  returns the copy at once and starts one fetch in the background. Only a call with no copy waits
  for a fetch.
- Timeout: a call waits for a fetch for 10 seconds at most, and then gets `timeout`. The
  TypeScript SDK aborts the fetch at that time. The Python SDK fetches in a daemon thread and shuts
  its connection down at that time, because the urllib timeout applies to each socket operation
  and not to the full response. Only an address lookup can continue after the call stops waiting,
  until the system resolver gives up. Both SDKs measure the TTL and Retry-After in elapsed time, so
  a change of the system clock does not move them.
- Fork (Python): a process that `os.fork()` makes gets the copies of the parent, but not the fetch
  threads of the parent. A call that starts in the child does not wait for a fetch of the parent.
  If the call must fetch, it starts a new fetch. If a signal handler forks while a call waits for a
  fetch, that call continues in the child. The call gets `timeout` 10 seconds after the start of
  the fetch, because no thread of the child completes the fetch.
- Failure: when a fetch fails, the SDKs keep the last copy for another TTL and send the error to
  `onError` / `on_error`. With no copy, the call gets the fallback. With no fallback, the call gets
  a `PromptError`. With no copy, the calls of the next 10 seconds (or the TTL, if it is shorter)
  get the same result without a fetch.
- Retry-After: when a 429 or 503 response has a `Retry-After` header, in seconds or as an HTTP
  date (IMF-fixdate, `Sun, 06 Nov 1994 08:49:37 GMT`), no fetch of that prompt (the same base URL,
  key, name, and label or version) starts before that time, even when the copy or the error is
  older than its TTL. The SDKs cap the wait at one hour and ignore the header on other statuses
  and when it does not parse.
- Error codes: the `PromptError` code is the API error code, or `missing_api_key`, `timeout`,
  `network_error`, `invalid_response`, or `type_mismatch`. A response with a status that is not
  2xx and no API error code gives `http_<status>`.
- Redirects: the SDKs do not send the request to the location of a redirect, thus the key does not
  go to a different host. A 3xx response gives `http_<status>`, for example `http_302`. The
  TypeScript SDK uses `redirect: "manual"`, because Cloudflare Workers reject `redirect: "error"`.

A label with a rollout gives the rollout version when the bucket is less than the rollout
percent. The bucket is FNV-1a 32-bit (offset 2166136261, prime 16777619) over the UTF-8 bytes of
`"<name>:<label>:<session id>"`, mod 100. The session id is the propagated
`gen_ai.conversation.id`, then the process session id; without one, the bucket is random per call.
Test vector: `"support/reply:production:session-123"` → 777154315 → bucket 15.

`compile()` replaces each `{{name}}` with the value of the variable: a string as it is, a missing
value or null as empty text, and other values as `JSON.stringify` JSON. A chat message
`{role: "placeholder", name}` becomes the messages in its variable: a list, or in Python also a
tuple. A missing, null, or None variable gives no messages; any other value is a `TypeError`.

Concurrent tasks inside one `withPrompt` / `with_prompt` scope: in Python, a model-call span takes
the variables of the last `compile()` that ran in its own asyncio task, or before the task started
in the code that started it (a `ContextVar`), and the last `compile()` of the scope when there is
none. A `compile()` in a worker thread or a copied context, as with `asyncio.to_thread`, counts
only for code that has not compiled in its own task. JavaScript
cannot tell a concurrent task from an awaited helper, so in TypeScript all spans of the scope take
its last `compile()`; concurrent tasks that compile their own variables call `withPrompt` in each
task.

Outside a scope, the SDKs find the prompt from the message objects of the request, not from
their text:

- `compile()` of a chat prompt tags each message object that it makes with the prompt, a copy of
  the variables of that call and of each list in them (not of the objects in a list), and a serial
  number that grows with each chat compile in the process. With input capture off in the client
  at that time, the tag holds no variables. It does not tag the messages of a placeholder
  variable: the app passes those, and they keep the tag of their own compile. TypeScript: a
  non-enumerable symbol property; the keys and the JSON of a message do not change. Python: the
  messages are instances of a private `dict` subclass that holds the tag in a slot.
  `isinstance(message, dict)` is true and the keys and the JSON do not change, but a check of the
  exact type (`type(message) is dict`), `yaml.safe_dump`, and `marshal` reject it. Its
  constructor is the one of `dict`.
- A copy has no tag: a spread, `structuredClone`, or a JSON round trip (TypeScript); `dict()`,
  `.copy()`, `copy.copy`, `copy.deepcopy`, pickle, a JSON round trip, `type(message)(message)`, or
  `dataclasses.asdict` (Python). A new message with the same text has no tag either, thus a
  call never records the prompt of a message from another call, task, or prompt version.
- `promptAttributesFor(messages)` / `prompt_attributes_for(messages)` take a list of messages or
  one message (Python: a `list` or `tuple`, not a subclass, so the read runs no code of the app).
  They look at the first 1000 and the last 1000 items and give the name, version, label, and
  variables of the tag with the highest serial number: the newest compile. Thus a message that a
  placeholder brings from an older compile does not win over the compile that put it in the list.
  They do not look inside a message.
- In a `withPrompt` / `with_prompt` scope they give nothing. A model-call span whose parent context
  is in a scope gets the attributes of the scope and drops each `td.prompt.*` attribute that the
  app passes, at start and in each update (`update`, `end`, `updateActiveSpan` /
  `update_current_span`), also when the app calls these functions outside the scope and passes an
  explicit parent. They never throw: an error goes to `onError` / `on_error`.
- They give `td.prompt.variables` only when input capture is on in the client, at the compile and
  at the call. Then they serialize the variables, which calls the `mask` of the client. A span
  whose effective captureInput is off drops `td.prompt.variables` from its attributes, also when
  the app passes the result of these functions to its own span.
- A tag keeps the variables of its compile for 5 minutes. A call of these functions keeps them
  for 5 more minutes when the newest compile of the call is that compile. The SDKs measure this
  time in elapsed time, so a change of the system clock does not move it. After that time,
  they give the attributes of the tag without `td.prompt.variables`, and the next compile or call
  removes the variables from the tag, at most one minute late, also when the app keeps the
  message. Other compiles do not change this time. Thus a chat history keeps the variables of the
  compiles of the last 5 minutes, for a history of any length or window. A guard prompt, a queue,
  or a compile in other code does not remove the variables of a request before a call in these 5
  minutes. A message that more than one request sends keeps its variables while a call names its
  compile at least one time in 5 minutes. A request with only messages of earlier compiles gives
  the variables of the newest of them, when they are less than 5 minutes old.
- The SDKs keep a weak reference to each tag with variables, by the minute of its time, thus the
  reference does not keep a tag in memory. In a runtime without `WeakRef` (Cloudflare Workers with a
  compatibility date before 2025-05-05, or with `disable_weak_ref`), the TypeScript tag keeps no
  variables. The SDKs keep no other reference to the variables, except those of the last compile
  of each prompt object and of each running scope, for `withPrompt` / `with_prompt`.
- `compile()` of a text prompt returns a string, which cannot carry a tag. Outside a scope, the
  SDKs do not record a text prompt: use `withPrompt` / `with_prompt`.
- The provider integrations call them with the request messages before the span starts, also
  when input capture is off: OpenAI chat completions (`messages`) and responses (`input`),
  Anthropic messages (`messages`; the `system` string has no tag), Amazon Bedrock Converse
  (`messages`), Google GenAI `generateContent` (`contents`), LiteLLM completion (`messages`) and
  responses (`input`) (Python), and OpenRouter chat (`messages`) and responses (`input`). Bedrock
  Converse and Google GenAI take another message shape: a compiled message that the app changes
  in place keeps its tag, and a new message does not. Bedrock InvokeModel takes a serialized body
  and is not recorded outside a scope. The other spans of the integrations (embeddings, images,
  audio, video, and OpenAI Realtime) do not look at the request.
- Python Anthropic `messages.stream()` starts its span at `__enter__`. It decides there, with the
  messages that `.stream()` received, thus a scope around `__enter__` wins.
- A provider integration reads the function from the core module when it runs, thus it also
  operates with an older core that does not have it. With such a core, the prompt is recorded
  only in a scope.

## Experiments and scores

`runExperiment(options)` / `run_experiment(...)` (and `run_experiment_async`) and `score(options)` /
`score(...)` (and `score_async`) call the Evals routes on `{baseUrl}`, with the API key, the base
URL, and the empty-value rules of getPrompt. The requests have the `Authorization: Bearer <key>`
header, the SDK header, and a JSON body. Python also sends
`User-Agent: telemetry-dev-python/<version>`, because bot filters refuse the default
`Python-urllib/3.x`. The body is the JSON of `JSON.stringify`: a lone surrogate goes as a
`\uXXXX` escape. The TypeScript SDK calls `fetch` as a plain function, because Workers and
browsers reject a call whose `this` is another object. The redirect rule of getPrompt applies. An
error has the code of the `{ error: { code, message } }` body, or `http_<status>`, or
`missing_api_key`, `timeout`, `network_error`, or `invalid_response`.

An experiment run sends these requests in this sequence:

1. `GET /v1/datasets/{name}?version=&split=&cursor=`. The first page names the `datasetVersion`
   option, or no version. Each next page names the `version` of the first page and its
   `nextCursor`. A page with a different version, a cursor that repeats, a cursor with no items,
   or more than 10,000 items in all is `invalid_response`. A first page with no items is
   `dataset_empty`, and no experiment starts.
2. `POST /v1/experiments` with `name`, `dataset`, `datasetVersion` (the version of the first
   page), `split`, `evaluators`, `minScores`, `runsPerItem`, `ci`, and `metadata`. Keys without a
   value are left out.
3. `POST /v1/experiments/{id}/items` with at most 100 item runs and at most 4 MiB of JSON. An item
   run has `itemId`, `runIndex`, `output` (a string as it is, other values as `JSON.stringify` JSON,
   `null` for no value and for a value that JSON cannot hold, such as an object that holds itself,
   cut to 100,000 UTF-16 units), `traceId` (when the span records), `latencyMs` (without the
   export of the span), and, for a task
   that failed, `error` (`<name>: <message>`, cut to 4,000 UTF-16 units) or, for a task that
   succeeded, `scores`. Both SDKs send U+0000 and each lone surrogate of an output, an error, a
   score label, or a score reason as U+FFFD, and a cut never keeps half of a surrogate pair,
   because the API refuses the whole post for one of them. Each run gets its own deep copy of the
   item, so a task that changes its input does not change the next run. The posts go one at a
   time, in order. A post or a page fetch that fails stops the run: no item starts after it. So
   does an OTLP export of the telemetry client that the ingest refused with 401 since an export
   last reached it, when the client sends with the API key and base URL of the run. The error is
   then `invalid_api_key` (status 401), and its message is
   `The API key was not accepted, so no more items run: <export error>`.
   When the running items end, the SDK posts the item runs that finished and that it still holds,
   also the one whose result set off a post that failed. Before them it posts again, once each
   and each in a post of its own, the item runs of a post that failed with no answer or a 5xx
   after its retries, since the outage may have ended; the runs of a post that the API refused
   with a 4xx do not go again. Then it sends the request of step 4. It fails with the first error
   and sends each later error, such as a failure of step 4, to `onError` / `on_error`. The server
   then ends the experiment with the item runs that it has, or fails it when it has none. Python
   does the same after `KeyboardInterrupt` and cancellation, and then raises the interrupt or the
   cancel, also when an error of the run came first; that error then goes to `on_error`. A
   cancellation during step 2 waits for the answer, and completes the experiment that it made. A
   cancellation during step 5 stops the polls.
4. `POST /v1/experiments/{id}/complete`, after `flush()`.
5. `GET /v1/experiments/{id}`, after 1, 2, 4, and then each 5 seconds, until the `status` is
   `completed`, `failed`, or `stopped`, for 30 minutes at most (`timeout`).

Retries: the GET requests, the item posts, and the complete request try 3 times in all after a
timeout, a network error, a 429, or a 5xx. The server skips an item run that it has. The POST that
makes the experiment tries again only after a 429, which the rate limit answers before any work: the
server answers 503 when its database work times out, which can be after the commit. A retry waits
for the `Retry-After` of a 429 or 503 (seconds or an HTTP date), at most 60 seconds, or else 1
second and then 2 seconds. A 429 with the code `quota_exceeded`, or with a `Retry-After` of more
than 60 seconds, gets no retry: the request fails at once with the error of the server. A quota
resets at the start of the next month, or never for a gift budget. `POST /v1/scores` makes one
request, with no retry. The TypeScript request timeouts abort the request: 30 seconds for the
experiment requests and 10 seconds for a score. The Python timeouts apply to each socket operation
of urllib.

Options and limits: `runsPerItem` / `runs_per_item` is an integer from 1 to 5 (default 1).
`concurrency` is an integer from 1 to 100 (default 4). `evaluators` has at most 20 trimmed names
of 1 to 64 UTF-16 units. `scorers` has at most 20 scorers with trimmed names of 1 to 64 UTF-16
units, and no scorer has the name `user_feedback` or the name of an evaluator of the run in a
different case. `minScores` / `min_scores` has at most 20 trimmed names, with finite numbers. No
name in `evaluators`, `scorers`, or `minScores` / `min_scores` holds U+0000 or a lone surrogate. A
Python bool is not an integer or a number for these options. Option errors are `TypeError` and
`RangeError` (TypeScript) or `TypeError` and `ValueError` (Python), before any request.

Scorers run after the span of the item ends, one after the other. A result of `true` or `false`
is `{ value: 1, label: "pass" }` or `{ value: 0, label: "fail" }`. A number is the `value`. A
string is the trimmed `label`. An object or mapping gives `value` (a boolean there is a pass or a
fail), the trimmed `label`, and `reason` (cut to 4,000 UTF-16 units). `null` / `None` gives no
score. A result that the score rules below reject, or a scorer that throws, gives no score and
sends an error with the code `scorer_failed` to `onError` / `on_error`.

Score rules, for `score` and for scorer results: the trimmed name has 1 to 64 UTF-16 units. A
value is a finite number. A label has 1 to 64 UTF-16 units after the trim. A score has a value, a
label, or the two. `user_feedback` has the value 0 or 1 and no label. The label `pass` goes with no
value or 1, and `fail` with no value or 0. For `score`: a `traceId` is 32 lowercase hex digits and
not all zeros, a `spanId` is 16 lowercase hex digits and not all zeros and needs a `traceId`, a
`sessionId` has 1 to 1,024 UTF-16 units, and a `comment` has at most 4,000. A score needs a
`traceId` or a `sessionId`. A score that breaks a rule is `invalid_score`, with no request. `score`
never throws: it returns the id, or no value after it sends the `ScoreError` to `onError` /
`on_error`.

The result of step 5 needs `id`, `name`, `status`, `url`, `itemsTotal`, `itemsDone`, `scores`,
and `checkStatus`, else it is `invalid_response`: `checkStatus` decides CI mode, so a missing one
does not read as no check. A field of a score that can be null can also be missing.
`itemsFailed`, on the result and on each score, is the count of runs that failed: they have no
score, so a value leaves them out, and a check with a failed run fails. A missing `itemsFailed` is
0 on the result and null on a score. When a run failed, the printed result and the `check_failed`
error name the count before the failed scores, as `<itemsFailed> of <itemsDone> items failed`, with
`runs` in place of `items` when `runsPerItem` is above 1.

CI mode is on when the `ci` option is true, or with no option when `CI` is `true` or `1`. Then:

- In GitHub Actions (`GITHUB_ACTIONS=true` and a `GITHUB_REPOSITORY` of `owner/name`, at most 200
  characters), `ci` is `{ provider: "github_actions", repository, commit, prNumber, prTitle, prUrl,
runUrl }`. The commit is the `pull_request.head.sha` of `GITHUB_EVENT_PATH`, else `GITHUB_SHA`,
  and must be 7 to 64 hex digits. The title is cut to 256 UTF-16 units, with no half of a
  surrogate pair at the end, because Postgres rejects a lone surrogate in jsonb. A URL must be
  `https://` with no space, at most 2,048 UTF-16 units. The run URL is
  `<GITHUB_SERVER_URL>/<repository>/actions/runs/<GITHUB_RUN_ID>`. Keys without a value are left
  out.
- After the result, a status other than `completed` is `experiment_failed`, and a `checkStatus` of
  `failed` is `check_failed`. The error has the `result`.

The experiment action sets these variables: `TELEMETRY_DEV_EXPERIMENT_DATASET` is the dataset when
the `dataset` option has no value, and a different `dataset` option is a `TypeError`.
`TELEMETRY_DEV_EXPERIMENT_MIN_SCORES` holds `name=value` pairs that commas or new lines separate.
The value must match `-?\d+(\.\d+)?` (ASCII digits), else it is a `TypeError`. These marks win over
the `minScores` option for the same name. When `TELEMETRY_DEV_EXPERIMENT_RESULTS` names a file, the
SDK adds the JSON of the `GET /v1/experiments/{id}` body to it as one line, then `ci`, the CI mode
of the run (a boolean), `runsPerItem`, and `traced`: false when there is no enabled client, or
when the ingest refused an export of the client with 401 or 403 since an export last reached it,
and then `tracesError`, the message of that export error. The action fails the job for a failed
experiment only when its line has `ci` true, and notes runs without traces in the job summary.

The SDKs print one line when the experiment starts and the result when it ends. The result shows a
rate as a whole percent and any other score, with its pass mark, to one decimal as `toFixed(1)` of
JavaScript does: it rounds the exact float value, a half away from zero, thus the float 4.35 gives
4.3 and 4.25 gives 4.3. The `check_failed` error names each score under its pass mark with the
numbers of the annotation of the experiment action, so that their numbers agree. For this error, a
score is a rate when its kind is `pass_fail` or `up_down`, or when it has no kind and its mark is 1
or less, and both numbers of a rate are 100 times the score. The mark is `toFixed(10)` of the mark.
The value is `toFixed` of the value with 2 decimals for a rate and 3 for any other score, plus one
more decimal while it rounds to the mark or above it, up to 17. Each is then a JavaScript number as
`String()` writes it, with no trailing zeros and with an exponent under 1e-6 and from 1e21, and a
rate has a `%`. Thus a rate of 0.8958 against 0.9 is "89.58%, under the pass mark 90%", a mean of
0.79996 against 0.8 is "0.79996, under the pass mark 0.8", a mean of 0.00155 against 0.0016 is
"0.0015, under the pass mark 0.0016", and a missing value is "no score". A run with no enabled
client, or in an environment other than `experiment`, logs a warning.

The worker records the item runs of a prompt-version experiment with the same root span name,
`experiment <experiment name>`, in the `experiment` environment, with `td.experiment.id` and
`td.dataset.item_id` on each span, also the tool spans, and with `td.prompt.name` and
`td.prompt.version` on the root span and on each model call span (`recordRun` in the product's `packages/llm`).

## The shared scenario

Both e2e runners emit exactly this (under
`propagate(userId="user_e2e", sessionId=<random>, metadata={plan:"pro"}, sandbox={provider:"e2b", id:"sbx_e2e"})`):

The SDK is initialized with a mask hook that replaces any string `gen_ai.input.messages` value
containing `SECRET` with `{masked: true}`.

1. agent span `support-agent` (`agentName: "support"`) containing:
   - generation `chat-completion` (gpt-4o/openai, input "What is the weather?", output
     "It is sunny.", usage 17/7 where input is 11 + 4 cache-read + 2 cache-write, with text 6/4/2,
     image 3/2/1, audio
     2/1/1 input/output/cache-read modality detail, finishReason stop) with `log("inside generation",
eventName: "e2e.inside")` inside it
   - tool `web-search` (toolCallId `call_1`, input `{q:"weather"}`, output `{hits:1}`)
   - observed function `format-output` (input `{text:"It is sunny."}`, output
     `{formatted:true}`)
   - plain span `broken-step` ended with an error whose message contains "boom"
     (TypeError in TS, ValueError in Python)
   - embedding span `embed-query` (model `text-embedding-4`, usage input 3)
   - plain span `private-step` (input "should-not-appear", captureInput false, error
     "PRIVATE_EXCEPTION" whose message and stack are omitted)
   - plain span `big-payload` (input = 10000 × "x" + 30000 × "🤖")
   - generation `priced-call` (custom-model-x/custom, usage 5/2, costUsd 0.5)
   - generation `openrouter-call` (provider openrouter, no usage)
   - generation `masked-step` (input "SECRET stuff", error "SECRET exception" whose message
     and stack are masked to "[redacted exception]")
   - plain span `json-compat` (nested non-finite values, numeric key ordering, binary64 numbers,
     Unicode and lone surrogates; serialized bytes also stored as a custom attribute)
   - generation `advisor-call` (claude-sonnet-4-5/anthropic, executor usage 8/3 with 2 cache-read
     and 1 cache-write; separate claude-opus-4-1 advisor counters 5/7 with 11 cache-read and
     13 cache-write, emitted as raw attributes through the core SDK). This checks transport and
     storage only; the Anthropic integration tests cover advisor extraction from provider responses
   - generation `tool-offer` (claude-sonnet-4-5/anthropic, captureInput false, input with the
     tool description "PRIVATE_TOOL_DESCRIPTION", raw `gen_ai.tool.definitions` attribute
     naming `issue_refund` (function) and `web_search` (web_search_20250305))
   - generation `streamed-chat` (gpt-4o/openai, input "Stream please", bounded partial output
     "chunk...", `telemetry.dev.capture.truncated = true`, four output chunk calls at
     1000/1010/1050/1210 ms, timeToFirstChunkMs 250)
   - prompt `support/reply` (version 12, label production) fetched from a local stub server,
     compiled with `customer: "Ada"`, then in `withPrompt` / `with_prompt`: generation
     `prompted-call` (gpt-4o/openai, input the compiled messages) and generation
     `prompted-private` (the same with captureInput false)
2. plain span `background-job` started after the agent ended, with
   `parent = <agent traceparent captured via getTraceparent()>`
3. agent span `follow-up-turn` (no `agentName`) started after the agent ended with no
   active parent: a second root call of the same session
4. standalone `log("outside spans", level: "warn", eventName: "e2e.outside")`
5. `flush()` + `shutdown()`
6. process-session phase: re-init with process mode, emit two independent roots, a standalone
   log, and an explicit-session root containing a child and log; generated correlation is shared
   while the explicit session wins for the whole nested context
7. fail-open phase: re-`init()` WITHOUT an api key, run an observed function + `log()`,
   `flush()` + `shutdown()` — must emit nothing and never throw

## The experiment scenario

The TypeScript and Python SDK drivers each run it in a project of its own, after `init({ environment: "experiment" })`, with
capture on in the `experiment` environment. A stub of the Evals routes serves the dataset
`support-golden` (version 1: item 1 `{question: "Where is my order?"}` and item 2
`{question: "Can I get a refund?"}`) and the experiment `support-golden-v1`, keeps the item runs
that the SDK posts, and answers `completed`, because the worker that ends an experiment does not
run in the tests. The OTLP posts go to the ingest. The fixed ids are in `EXPERIMENT` of
`apps/ingest/conformance/sdk_conformance.ts`.

1. In `propagate(sessionId=<random>)` and in the span `experiment-caller`: `runExperiment` /
   `run_experiment` on `support-golden` with `runsPerItem` 2 and `ci` false
2. the task opens the span `lookup` (input: the item input) with `log("item run log")` in it,
   and returns `{answer: "Re: <question>"}`
3. `flush()` + `shutdown()`

## Assertions (C1–C32)

Exception content follows the effective per-span capture policy in both SDKs. If either input or
output capture is off, C14 retains error status/type and the exception event but omits its message
and stack. With both enabled, C16 applies the content mask, and the truncation of a configured cap,
to `exception.message` and `exception.stacktrace` before export. A truncated stack keeps the part
where the exception line normally is: TypeScript keeps the start of the stack, and Python keeps the
end of the traceback, with the marker first. Mask failures omit the affected field. The policy is
per span, so an enclosing span with capture on records an error that propagates to it. These rules
do not sanitize raw OpenTelemetry events or arbitrary attributes.

| #   | Assertion                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C1  | One trace per session: framework `otel`, userId/sessionId/metadata, token rollup 33/12 with the chat span's nine modality totals, server-computed cost >= 0.5, trace name `support-agent`                                                                                                                                                                                                                                 |
| C2  | Agent root span: operation `invoke_agent`, `agent_name`, parented to the session parent (not stored); trace id = the session trace id                                                                                                                                                                                                                                                                                     |
| C3  | Generation span: model/provider/aggregate, cache-read/cache-write, and nine modality token fields/finish reason, extracted inputJson/outputJson, per-span cost                                                                                                                                                                                                                                                            |
| C4  | Tool span: `tool_name`, extracted arguments/result JSON                                                                                                                                                                                                                                                                                                                                                                   |
| C5  | Observed function: operation `function`, inputJson `{text}` / outputJson `{formatted}` (via the ingest's `function` extraction branch)                                                                                                                                                                                                                                                                                    |
| C6  | Every span carries `conversation_id` = sessionId, `sandbox.provider` and `sandbox.id`, and 16-hex span ids                                                                                                                                                                                                                                                                                                                |
| C7  | Error span: status `error`, `error_type` = TypeError (TS) / ValueError (Python)                                                                                                                                                                                                                                                                                                                                           |
| C8  | In-span `log()`: source `otlp-log`, severity 9, eventName, span-correlated, propagated attrs on the record                                                                                                                                                                                                                                                                                                                |
| C9  | Exception event → error log row (source `span-event`, level `error`, message contains the error)                                                                                                                                                                                                                                                                                                                          |
| C10 | Standalone `log()`: stored without trace correlation, severity 13, source `otlp-log`                                                                                                                                                                                                                                                                                                                                      |
| C11 | Metrics: duration histograms for chat/invoke_agent/execute_tool/embeddings; token totals chat 30/12, embeddings 3; first-chunk 1 × 0.25 s; output-chunk intervals count 3, sum 0.21 s, min 0.01 s, max 0.16 s; correct SDK scope                                                                                                                                                                                          |
| C12 | Embedding span: operation `embeddings`, model extracted                                                                                                                                                                                                                                                                                                                                                                   |
| C13 | Traceparent join: `background-job` lands in the same trace, parented to the agent, with the conversation id                                                                                                                                                                                                                                                                                                               |
| C14 | captureInput:false strips content from inputJson and attributesJson                                                                                                                                                                                                                                                                                                                                                       |
| C15 | `costUsd` client override stored verbatim (0.5)                                                                                                                                                                                                                                                                                                                                                                           |
| C16 | Content longer than 65536 UTF-16 units arrives whole (no default cap), extracted into inputJson and stored once (source attribute stripped from the attribute columns); mask hook output replaces SECRET-bearing input                                                                                                                                                                                                    |
| C17 | Exact span census (20). Without a key the SDK sends nothing and does not throw; the census cannot see that, so the TypeScript test counts captured requests and the Python scenario checks only that nothing raised                                                                                                                                                                                                       |
| C18 | Streaming generation: `timeToFirstChunkMs` stored as 250 ms; wire attribute `gen_ai.response.time_to_first_chunk` = 0.25 s                                                                                                                                                                                                                                                                                                |
| C19 | OpenRouter generation: provider stored as `openrouter`                                                                                                                                                                                                                                                                                                                                                                    |
| C20 | Session trace: `follow-up-turn` (a second root call of the same session) lands in the same trace, parented to the session parent, started at or after the agent ended, with the agent name `follow-up-turn`                                                                                                                                                                                                               |
| C21 | Process mode: two otherwise independent roots and a standalone log share one generated UUID session; a nested explicit-session span/log subtree consistently uses the explicit ID instead                                                                                                                                                                                                                                 |
| C22 | Streaming truncation: `telemetry.dev.capture.truncated = true` survives OTLP transport and ingest on the streamed generation                                                                                                                                                                                                                                                                                              |
| C23 | Captured JSON matches an independently specified JSON.stringify byte sequence, including number spelling, key ordering, non-finite values and Unicode                                                                                                                                                                                                                                                                     |
| C24 | Advisor model and native counters survive transport and storage without changing executor usage or rollup totals; provider extraction is covered in the integration packages' tests                                                                                                                                                                                                                                       |
| C25 | Offered tool names in `gen_ai.tool.definitions` are stored byte-for-byte with input capture off; the description and schema, in the input or in the raw attribute, are not; the Anthropic integration tests cover building them from request tools                                                                                                                                                                        |
| C26 | Prompt spans: `prompted-call` and `prompted-private` carry `td.prompt.name` `support/reply`, `td.prompt.version` 12 (integer, so the `prompt_version` column is `"12"`) and `td.prompt.label` `production`; only `prompted-call` carries `td.prompt.variables` `{"customer":"Ada"}`. `prompted-big` (C26b) carries the variables `customer` `Ada` and `history` of 40,000 🤖, past the old 65,536-unit default cap, whole |
| C27 | Experiment: the SDK posts each run of each item once (2 items × 2 runs)                                                                                                                                                                                                                                                                                                                                                   |
| C28 | Each item run is one trace in the `experiment` environment, with the session `<experiment id>:<item id>:<run index>`; its trace id is the session trace id of that session, and the SDK posts it as the `traceId` of the run                                                                                                                                                                                              |
| C29 | Root span of an item run: name `experiment support-golden-v1`, operation `function`, parented to the session parent (not stored), inputJson the item input, outputJson the task result; `lookup` is its child                                                                                                                                                                                                             |
| C30 | Each span of an item run carries `td.experiment.id`, `td.dataset.item_id`, and the session of the run as `conversation_id`; its log record carries the same three attributes                                                                                                                                                                                                                                              |
| C31 | The item runs leave the caller: the trace of the `experiment-caller` session holds only `experiment-caller`                                                                                                                                                                                                                                                                                                               |
| C32 | Capture off (a separate run in the `capture-off` environment, whose capture is off): the first post is the probe, answered 200 with `x-telemetry-dev-capture: off`; no export body holds the secret input or output; the stored generation keeps its model and carries `telemetry.dev.capture.omitted = "project"`                                                                                                        |

## Modality publication gate

Do not publish any TypeScript or Python package version that emits the modality attributes in this
contract until the product rollout has completed all of these steps:

1. ClickHouse migration 015 is applied.
2. Every pre-feature ingest replica has drained.
3. The modality-aware trace and span projections are materialized and verified ready.
4. Modality extraction is enabled on every ingest replica and the matching web capability is ready.

Publishing the SDK packages is the final rollout step. Telemetry received before modality extraction
is enabled on ingest is not parsed into modality columns, and later rollout steps do not backfill it.
After extraction is enabled, modality values are stored but are not view-ready until both trace and
span projections and the matching web capability are ready.

## Running

Run the standalone SDK suites from this workspace:

```sh
vp install
vp test
pnpm run py:sync
pnpm run py:test
```

The ingestion assertions require the private product checkout and explicitly isolated PostgreSQL
and ClickHouse endpoints. Follow that repository's verification instructions; this workspace does
not include a database provisioning or migration command. The Python emission scenario remains at
`sdks/python/tests/e2e_scenarios.py` for use by that harness.
