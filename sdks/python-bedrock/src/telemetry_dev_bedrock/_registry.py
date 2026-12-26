from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import telemetry_dev
from telemetry_dev._serialize import json_dumps

from ._fields import (
    PROVIDER,
    clean,
    merge_fields,
    metadata_fields,
    prompt_attributes,
    usage_from_converse,
)
from ._invoke_model import is_embedding_model
from ._invoke_model import request_fields as invoke_request_fields
from ._invoke_model import response_fields as invoke_response_fields
from ._messages import normalize_content_list, normalize_messages, normalize_output_message
from ._streams import (
    AgentStreamState,
    ConverseStreamState,
    FlowStreamState,
    InvokeModelStreamState,
    RagStreamState,
    StreamState,
)

SpanKind = Literal["generation", "embedding", "agent", "span"]


@dataclass(frozen=True)
class OperationSpec:
    span_name: Callable[[dict[str, Any]], str]
    span_type: Callable[[dict[str, Any]], SpanKind]
    request_fields: Callable[[dict[str, Any]], dict[str, Any]]
    response_fields: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    stream_key: str | None = None
    stream_state_factory: Callable[[bool], StreamState] | None = None


def _model(params: dict[str, Any]) -> str | None:
    return params.get("modelId") if isinstance(params.get("modelId"), str) else None


def _tool_definitions(tool_config: Any) -> dict[str, str]:
    """The tools of ``toolConfig`` as ``gen_ai.tool.definitions``: each tool's name, and with
    input capture on its description and the JSON Schema of its input. A system tool is listed
    as ``system_tool``. The core SDK also strips descriptions and schemas with capture off; this
    check keeps them out with a core older than that rule."""
    tools = tool_config.get("tools") if isinstance(tool_config, dict) else None
    if not isinstance(tools, list):
        return {}
    client = telemetry_dev.get_client()
    content = client is not None and client.capture_input
    definitions: list[dict[str, Any]] = []
    for tool in cast("list[Any]", tools):
        if not isinstance(tool, dict):
            continue
        fields = cast("dict[str, Any]", tool)
        system = fields.get("systemTool")
        if isinstance(system, dict) and isinstance(system.get("name"), str):
            definitions.append({"type": "system_tool", "name": system["name"]})
            continue
        spec = fields.get("toolSpec")
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            continue
        spec = cast("dict[str, Any]", spec)
        definition: dict[str, Any] = {"type": "function", "name": spec["name"]}
        if content:
            if isinstance(spec.get("description"), str):
                definition["description"] = spec["description"]
            schema = spec.get("inputSchema")
            if isinstance(schema, dict) and "json" in schema:
                definition["parameters"] = schema["json"]
        definitions.append(definition)
    return {"gen_ai.tool.definitions": _tools_json(definitions)} if definitions else {}


def _converse_request(params: dict[str, Any]) -> dict[str, Any]:
    inference = (
        params.get("inferenceConfig") if isinstance(params.get("inferenceConfig"), dict) else {}
    )
    guardrail = (
        params.get("guardrailConfig") if isinstance(params.get("guardrailConfig"), dict) else None
    )
    return clean(
        {
            "provider": PROVIDER,
            "model": _model(params),
            "input": normalize_messages(params.get("messages")),
            "system_instructions": normalize_content_list(params.get("system")) or None,
            "attributes": {
                **_tool_definitions(params.get("toolConfig")),
                **prompt_attributes(params.get("messages")),
            }
            or None,
            "temperature": inference.get("temperature"),
            "top_p": inference.get("topP"),
            "max_tokens": inference.get("maxTokens"),
            "stop_sequences": inference.get("stopSequences"),
            "metadata": clean(
                {
                    "guardrail_id": guardrail.get("guardrailIdentifier") if guardrail else None,
                    "guardrail_version": guardrail.get("guardrailVersion") if guardrail else None,
                }
            )
            or None,
        }
    )


def _converse_response(_params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    trace = response.get("trace") if isinstance(response.get("trace"), dict) else {}
    router = trace.get("promptRouter") if isinstance(trace.get("promptRouter"), dict) else {}
    guard = trace.get("guardrail") if isinstance(trace.get("guardrail"), dict) else {}
    metrics = response.get("metrics") if isinstance(response.get("metrics"), dict) else {}
    message = (
        response.get("output", {}).get("message")
        if isinstance(response.get("output"), dict)
        else None
    )
    stop = response.get("stopReason") if isinstance(response.get("stopReason"), str) else None
    return merge_fields(
        metadata_fields(response),
        clean(
            {
                "output": normalize_output_message(message, stop),
                "usage": usage_from_converse(response.get("usage")),
                "finish_reason": stop,
                "response_model": router.get("invokedModelId"),
                "metadata": clean(
                    {
                        "server_latency_ms": metrics.get("latencyMs"),
                        "guardrail_action": response.get("guardrailAction") or guard.get("action"),
                        "guardrail_action_reason": guard.get("actionReason"),
                    }
                )
                or None,
            }
        ),
    )


def _invoke_response(params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    body = response.get("_telemetry_dev_parsed_body")
    metadata = (
        response.get("ResponseMetadata")
        if isinstance(response.get("ResponseMetadata"), dict)
        else {}
    )
    headers = metadata.get("HTTPHeaders") if isinstance(metadata.get("HTTPHeaders"), dict) else None
    return merge_fields(
        metadata_fields(response), invoke_response_fields(_model(params), body, headers)
    )


def _apply_request(params: dict[str, Any]) -> dict[str, Any]:
    return clean(
        {
            "provider": PROVIDER,
            "input": clean(
                {
                    "guardrailIdentifier": params.get("guardrailIdentifier"),
                    "guardrailVersion": params.get("guardrailVersion"),
                    "source": params.get("source"),
                    "content": params.get("content"),
                }
            ),
        }
    )


def _apply_response(_params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    return merge_fields(
        metadata_fields(response),
        {
            "output": clean(
                {"outputs": response.get("outputs"), "assessments": response.get("assessments")}
            ),
            "metadata": clean(
                {
                    "guardrail_action": response.get("action"),
                    "guardrail_action_reason": response.get("actionReason"),
                }
            ),
        },
    )


def _agent_input(text: Any, session_state: Any = None) -> list[dict[str, Any]] | None:
    """The user's text or, after a return of control, the results of the actions the app ran,
    which the request carries in ``returnControlInvocationResults`` of its session state. The
    agent ignores ``inputText`` when the request carries those results (InvokeAgent and
    InvokeInlineAgent API reference), so the text is left out then."""
    session = session_state if isinstance(session_state, dict) else {}
    results = session.get("returnControlInvocationResults")
    invocation_id = session.get("invocationId")
    if isinstance(results, list) and results:
        return [
            {
                "role": "tool",
                "parts": [
                    clean({"type": "tool_call_response", "id": invocation_id, "response": result})
                    for result in results
                ],
            }
        ]
    if isinstance(text, str) and text:
        return [{"role": "user", "parts": [{"type": "text", "content": text}]}]
    return None


def _agent_request(params: dict[str, Any]) -> dict[str, Any]:
    return clean(
        {
            "provider": PROVIDER,
            "input": _agent_input(params.get("inputText"), params.get("sessionState")),
            "agent_id": params.get("agentId"),
            "metadata": clean(
                {
                    "bedrock_agent_alias_id": params.get("agentAliasId"),
                    "bedrock_session_id": params.get("sessionId"),
                    "bedrock_memory_id": params.get("memoryId"),
                }
            )
            or None,
        }
    )


def _inline_agent_request(params: dict[str, Any]) -> dict[str, Any]:
    return clean(
        {
            "provider": PROVIDER,
            "model": params.get("foundationModel"),
            "input": _agent_input(params.get("inputText"), params.get("inlineSessionState")),
            "system_instructions": params.get("instruction"),
            "agent_name": params.get("agentName"),
            "metadata": clean({"bedrock_session_id": params.get("sessionId")}) or None,
        }
    )


def _agent_response(_params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    return merge_fields(
        metadata_fields(response),
        {
            "metadata": clean(
                {
                    "bedrock_session_id": response.get("sessionId"),
                    "bedrock_memory_id": response.get("memoryId"),
                }
            )
        },
    )


def _without_image_bytes(record: Any, field: str, bytes_key: str) -> Any:
    """``record`` without the image bytes that its ``field`` has under ``bytes_key``."""
    holder = record.get(field) if isinstance(record, dict) else None
    if not isinstance(holder, dict) or bytes_key not in holder:
        return record
    return {**record, field: {key: value for key, value in holder.items() if key != bytes_key}}


def _retrieve_request(params: dict[str, Any]) -> dict[str, Any]:
    return clean(
        {
            "provider": PROVIDER,
            "input": _without_image_bytes(params.get("retrievalQuery"), "image", "inlineContent"),
            "metadata": clean({"knowledge_base_id": params.get("knowledgeBaseId")}) or None,
        }
    )


def _retrieve_response(_params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    results = response.get("retrievalResults")
    if not isinstance(results, list):
        results = []
    return merge_fields(
        metadata_fields(response),
        clean(
            {
                "output": [
                    _without_image_bytes(result, "content", "byteContent") for result in results
                ],
                "metadata": clean(
                    {
                        "citation_count": len(results),
                        "guardrail_action": response.get("guardrailAction"),
                    }
                ),
            }
        ),
    )


def _rerank_configuration(
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_configuration = params.get("rerankingConfiguration")
    configuration = (
        cast(dict[str, Any], raw_configuration) if isinstance(raw_configuration, dict) else {}
    )
    raw_bedrock = configuration.get("bedrockRerankingConfiguration")
    bedrock = cast(dict[str, Any], raw_bedrock) if isinstance(raw_bedrock, dict) else {}
    raw_model = bedrock.get("modelConfiguration")
    model = cast(dict[str, Any], raw_model) if isinstance(raw_model, dict) else {}
    return bedrock, model


def _rerank_model(params: dict[str, Any]) -> str | None:
    model_arn = _rerank_configuration(params)[1].get("modelArn")
    return model_arn if isinstance(model_arn, str) else None


def _rerank_name(params: dict[str, Any]) -> str:
    model = _rerank_model(params)
    return f"rerank {model.rsplit('/', 1)[-1] if model else 'unknown'}"


def _bounded_capture(value: Any, capture: Literal["input", "output"]) -> tuple[Any, bool]:
    client = telemetry_dev.get_client()
    enabled = client is not None and (
        client.capture_input if capture == "input" else client.capture_output
    )
    if not enabled:
        return None, False
    # A value past the record bound (MAX_RECORD_BYTES) is not kept; the core applies
    # max_attribute_length after the mask.
    budget = telemetry_dev.CaptureBudget()
    return (value if budget.accept(value) else None), budget.truncated


def _rerank_request(params: dict[str, Any]) -> dict[str, Any]:
    bedrock, model = _rerank_configuration(params)
    model_arn = model.get("modelArn")
    result_count = bedrock.get("numberOfResults")
    input_value = clean(
        {
            "queries": params.get("queries"),
            "sources": params.get("sources"),
            "additionalModelRequestFields": model.get("additionalModelRequestFields"),
            "nextToken": params.get("nextToken"),
        }
    )
    captured_input, truncated = _bounded_capture(input_value, "input")
    return clean(
        {
            "provider": PROVIDER,
            "model": model_arn if isinstance(model_arn, str) else None,
            "input": captured_input,
            "attributes": {
                "gen_ai.operation.name": "rerank",
                **({"telemetry.dev.capture.truncated": True} if truncated else {}),
            },
            "metadata": clean(
                {
                    "requested_result_count": (
                        str(result_count)
                        if isinstance(result_count, int) and not isinstance(result_count, bool)
                        else None
                    )
                }
            )
            or None,
        }
    )


def _rerank_response(_params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    results = response.get("results") if isinstance(response.get("results"), list) else []
    captured_results, truncated = _bounded_capture(results, "output")
    return merge_fields(
        metadata_fields(response),
        {
            "output": captured_results,
            "attributes": {"telemetry.dev.capture.truncated": True} if truncated else None,
            "metadata": clean(
                {
                    "result_count": len(results),
                    "has_next_token": True if isinstance(response.get("nextToken"), str) else None,
                }
            ),
        },
    )


def _rag_model(params: dict[str, Any]) -> str | None:
    config = params.get("retrieveAndGenerateConfiguration")
    if not isinstance(config, dict):
        return None
    kb = (
        config.get("knowledgeBaseConfiguration")
        if isinstance(config.get("knowledgeBaseConfiguration"), dict)
        else {}
    )
    external = (
        config.get("externalSourcesConfiguration")
        if isinstance(config.get("externalSourcesConfiguration"), dict)
        else {}
    )
    model = kb.get("modelArn") or external.get("modelArn")
    return model if isinstance(model, str) else None


def _rag_name(params: dict[str, Any]) -> str:
    model = _rag_model(params)
    basename = model.replace(":", "/").split("/")[-1] if model else "knowledge-base"
    return f"retrieve_and_generate {basename}"


def _rag_request(params: dict[str, Any]) -> dict[str, Any]:
    input_value = params.get("input") if isinstance(params.get("input"), dict) else {}
    text = input_value.get("text") if isinstance(input_value.get("text"), str) else None
    return clean(
        {
            "provider": PROVIDER,
            "model": _rag_model(params),
            "input": _agent_input(text),
            "metadata": clean({"bedrock_session_id": params.get("sessionId")}) or None,
        }
    )


def _rag_response(_params: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    output = response.get("output") if isinstance(response.get("output"), dict) else {}
    text = output.get("text") if isinstance(output.get("text"), str) else None
    citations = response.get("citations") if isinstance(response.get("citations"), list) else []
    return merge_fields(
        metadata_fields(response),
        clean(
            {
                "output": (
                    [{"role": "assistant", "parts": [{"type": "text", "content": text}]}]
                    if text
                    else None
                ),
                "metadata": clean(
                    {
                        "citation_count": len(citations),
                        "guardrail_action": response.get("guardrailAction"),
                        "bedrock_session_id": response.get("sessionId"),
                    }
                ),
            }
        ),
    )


def _flow_request(params: dict[str, Any]) -> dict[str, Any]:
    return clean(
        {
            "provider": PROVIDER,
            "input": params.get("inputs"),
            "agent_id": params.get("flowIdentifier"),
        }
    )


def _flow_name(params: dict[str, Any]) -> str:
    return f"invoke_flow {params.get('flowIdentifier') or 'unknown'}"


def _invoke_name(params: dict[str, Any]) -> str:
    operation = "embeddings" if is_embedding_model(_model(params)) else "chat"
    return f"{operation} {_model(params) or 'unknown'}"


def _invoke_type(params: dict[str, Any]) -> SpanKind:
    return "embedding" if is_embedding_model(_model(params)) else "generation"


RUNTIME_OPERATIONS: dict[str, OperationSpec] = {
    "Converse": OperationSpec(
        span_name=lambda params: f"chat {_model(params) or 'unknown'}",
        span_type=lambda _params: "generation",
        request_fields=_converse_request,
        response_fields=_converse_response,
    ),
    "ConverseStream": OperationSpec(
        span_name=lambda params: f"chat {_model(params) or 'unknown'}",
        span_type=lambda _params: "generation",
        request_fields=_converse_request,
        response_fields=_converse_response,
        stream_key="stream",
        stream_state_factory=lambda _capture: ConverseStreamState(),
    ),
    "InvokeModel": OperationSpec(
        span_name=_invoke_name,
        span_type=_invoke_type,
        request_fields=invoke_request_fields,
        response_fields=_invoke_response,
    ),
    "InvokeModelWithResponseStream": OperationSpec(
        span_name=_invoke_name,
        span_type=_invoke_type,
        request_fields=invoke_request_fields,
        response_fields=_invoke_response,
        stream_key="body",
        stream_state_factory=lambda _capture: InvokeModelStreamState(),
    ),
    "ApplyGuardrail": OperationSpec(
        span_name=lambda params: (
            f"apply_guardrail {params.get('guardrailIdentifier') or 'unknown'}"
        ),
        span_type=lambda _params: "span",
        request_fields=_apply_request,
        response_fields=_apply_response,
    ),
}

AGENT_OPERATIONS: dict[str, OperationSpec] = {
    "InvokeAgent": OperationSpec(
        span_name=lambda params: f"invoke_agent {params.get('agentId') or 'unknown'}",
        span_type=lambda _params: "agent",
        request_fields=_agent_request,
        response_fields=_agent_response,
        stream_key="completion",
        stream_state_factory=lambda capture: AgentStreamState(capture_trace=capture),
    ),
    "InvokeInlineAgent": OperationSpec(
        span_name=lambda params: f"invoke_agent {params.get('agentName') or 'inline-agent'}",
        span_type=lambda _params: "agent",
        request_fields=_inline_agent_request,
        response_fields=_agent_response,
        stream_key="completion",
        stream_state_factory=lambda capture: AgentStreamState(capture_trace=capture),
    ),
    "Rerank": OperationSpec(
        span_name=_rerank_name,
        span_type=lambda _params: "span",
        request_fields=_rerank_request,
        response_fields=_rerank_response,
    ),
    "Retrieve": OperationSpec(
        span_name=lambda params: f"retrieve {params.get('knowledgeBaseId') or 'unknown'}",
        span_type=lambda _params: "span",
        request_fields=_retrieve_request,
        response_fields=_retrieve_response,
    ),
    "RetrieveAndGenerate": OperationSpec(
        span_name=_rag_name,
        span_type=lambda _params: "generation",
        request_fields=_rag_request,
        response_fields=_rag_response,
    ),
    "RetrieveAndGenerateStream": OperationSpec(
        span_name=_rag_name,
        span_type=lambda _params: "generation",
        request_fields=_rag_request,
        response_fields=_rag_response,
        stream_key="stream",
        stream_state_factory=lambda _capture: RagStreamState(),
    ),
    "InvokeFlow": OperationSpec(
        span_name=_flow_name,
        span_type=lambda _params: "agent",
        request_fields=_flow_request,
        response_fields=lambda _params, response: metadata_fields(response),
        stream_key="responseStream",
        stream_state_factory=lambda _capture: FlowStreamState(),
    ),
}

SERVICE_OPERATIONS: dict[str, dict[str, OperationSpec]] = {
    "bedrock-runtime": RUNTIME_OPERATIONS,
    "bedrock-agent-runtime": AGENT_OPERATIONS,
}


def lookup_operation(service_name: str, operation_name: str) -> OperationSpec | None:
    service = SERVICE_OPERATIONS.get(service_name)
    if service is None:
        return None
    return service.get(operation_name)


def _tools_json(definitions: list[dict[str, Any]]) -> str:
    """The definitions as JSON, or only their types and names when a schema cannot be
    serialized, such as one holding a cycle: the wrapper maps the request outside any catch."""
    try:
        return json_dumps(definitions)
    except (TypeError, ValueError):
        return json_dumps(
            [{key: tool[key] for key in ("type", "name") if key in tool} for tool in definitions]
        )
