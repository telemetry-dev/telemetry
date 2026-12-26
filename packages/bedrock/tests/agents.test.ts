import {
  BedrockAgentRuntimeClient,
  InvokeAgentCommand,
  InvokeFlowCommand,
  InvokeInlineAgentCommand,
  RerankCommand,
  RetrieveAndGenerateCommand,
  RetrieveAndGenerateStreamCommand,
  RetrieveCommand,
  type RerankCommandInput,
} from "@aws-sdk/client-bedrock-agent-runtime";
import type { Attributes } from "@opentelemetry/api";
import { SamplingDecision } from "@opentelemetry/sdk-trace-base";
import { MAX_RECORD_BYTES } from "@telemetry-dev/sdk";
import { afterEach, expect, test, vi } from "vitest";

import { AgentStreamState } from "../src/agent-handlers.ts";
import {
  instrumentBedrockAgents,
  uninstrumentBedrockAgents,
  wrapBedrockAgents,
} from "../src/agents.ts";
import {
  FakeClient,
  STREAM_LIMIT,
  bytes,
  collect,
  jsonAttr,
  jsonRequestHandler,
  setup,
  streamOf,
  teardown,
} from "./helpers.ts";

afterEach(async () => {
  await teardown();
  uninstrumentBedrockAgents();
  vi.restoreAllMocks();
});

test("InvokeAgent aggregates trace usage and return control", async () => {
  const spans = setup();

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        completion: streamOf([
          {
            chunk: {
              bytes: bytes("hello"),
              attribution: { citations: [{ generatedResponsePart: { textResponsePart: {} } }] },
            },
          },
          {
            trace: {
              trace: {
                orchestrationTrace: {
                  modelInvocationOutput: {
                    metadata: { usage: { inputTokens: 3, outputTokens: 4 } },
                  },
                },
              },
            },
          },
          { returnControl: { invocationId: "inv-1", invocationInputs: [{ function: "lookup" }] } },
          { files: { files: [{ name: "chart.png", type: "image/png", bytes: bytes("raw") }] } },
        ]),
        sessionId: "sess-1",
        memoryId: "mem-1",
        $metadata: { requestId: "agent-req" },
      },
    ]),
  );

  const response = (await client.send(
    new InvokeAgentCommand({
      agentId: "agent-1",
      agentAliasId: "alias-1",
      sessionId: "sess-1",
      inputText: "hello",
      enableTrace: true,
    }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(response.completion);

  const [span] = spans.getFinishedSpans();
  expect(span.name).toBe("invoke_agent agent-1");
  expect(span.attributes["gen_ai.operation.name"]).toBe("invoke_agent");
  expect(span.attributes["gen_ai.agent.id"]).toBe("agent-1");
  expect(span.attributes["gen_ai.provider.name"]).toBe("amazon-bedrock");
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(3);
  expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(4);
  expect(span.attributes["gen_ai.usage.total_tokens"]).toBe(7);
  expect(span.attributes["td.metadata.bedrock_session_id"]).toBe("sess-1");
  expect(span.attributes["gen_ai.response.id"]).toBe("agent-req");
  expect(span.attributes["td.metadata.return_control"]).toBe("true");
  expect(span.attributes["td.metadata.citation_count"]).toBe("1");
  // Trace capture is on by default.
  expect(jsonAttr(span, "td.metadata.agent_trace")).toHaveLength(1);
  expect(jsonAttr(span, "td.metadata.output_files")).toEqual([
    { name: "chart.png", type: "image/png" },
  ]);
  expect(jsonAttr(span, "gen_ai.output.messages")).toEqual({
    returnControl: { invocationId: "inv-1", invocationInputs: [{ function: "lookup" }] },
  });
});

test("InvokeAgent records returned action results and an inline agent's instruction", async () => {
  const spans = setup();
  const result = {
    functionResult: { actionGroup: "orders", function: "refund", responseBody: {} },
  };

  const client = wrapBedrockAgents(
    new FakeClient([
      { completion: streamOf([{ chunk: { bytes: bytes("done") } }]) },
      { completion: streamOf([{ chunk: { bytes: bytes("ok") } }]) },
    ]),
  );

  const first = (await client.send(
    new InvokeAgentCommand({
      agentId: "agent-1",
      agentAliasId: "a",
      sessionId: "s",
      // The agent ignores inputText when the request carries action results.
      inputText: "ignored text",
      sessionState: { invocationId: "inv-1", returnControlInvocationResults: [result] },
    }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(first.completion);

  const second = (await client.send(
    new InvokeInlineAgentCommand({
      sessionId: "s",
      agentName: "support",
      foundationModel: "anthropic.claude-sonnet-4-5",
      instruction: "Refund only delivered orders.",
      inputText: "refund A1",
      inlineSessionState: { returnControlInvocationResults: [] },
    }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(second.completion);

  const [agent, inline] = spans.getFinishedSpans();
  expect(jsonAttr(agent, "gen_ai.input.messages")).toEqual([
    { role: "tool", parts: [{ type: "tool_call_response", id: "inv-1", response: result }] },
  ]);
  expect(inline.attributes["gen_ai.system_instructions"]).toBe("Refund only delivered orders.");
  expect(jsonAttr(inline, "gen_ai.input.messages")).toEqual([
    { role: "user", parts: [{ type: "text", content: "refund A1" }] },
  ]);
});

// Content markers end in _TEXT; UNKNOWN_SECRET sits only in fields the trace shape doesn't know.
function agentTraceEvents(prompt: string): any[] {
  const unknown = "UNKNOWN_SECRET";

  return [
    {
      trace: {
        agentId: "agent-1",
        eventTime: new Date("2026-01-02T03:04:05Z"),
        callerChain: [{ agentAliasArn: "arn:alias" }, { $unknown: ["futureCaller", unknown] }],
        futureEnvelopeField: unknown,
        trace: {
          orchestrationTrace: {
            modelInvocationInput: { traceId: "t-1", type: "ORCHESTRATION", text: prompt },
            invocationInput: {
              traceId: "t-1",
              invocationType: "KNOWLEDGE_BASE",
              knowledgeBaseLookupInput: { text: "QUERY_TEXT", knowledgeBaseId: "kb-1" },
            },
            modelInvocationOutput: {
              traceId: "t-1",
              rawResponse: { content: "MODEL_TEXT" },
              metadata: {
                usage: { inputTokens: 3, outputTokens: 4 },
                totalTimeMs: 12,
                clientRequestId: "req-1",
                newContentField: "MODEL_META_TEXT",
              },
            },
            rationale: { traceId: "t-1", text: "RATIONALE_TEXT" },
            observation: {
              traceId: "t-1",
              type: "KNOWLEDGE_BASE",
              knowledgeBaseLookupOutput: {
                retrievedReferences: [{ content: { text: "REFERENCE_TEXT" } }],
              },
            },
            $unknown: ["futurePart", { text: unknown }],
          },
        },
      },
    },
    {
      trace: {
        trace: {
          preProcessingTrace: {
            modelInvocationInput: { traceId: "pre", type: "PRE_PROCESSING", text: "PRE_TEXT" },
            modelInvocationOutput: {
              traceId: "pre",
              parsedResponse: { isValid: true, rationale: "PRE_RATIONALE_TEXT" },
              metadata: { usage: { inputTokens: 10, outputTokens: 20 } },
            },
          },
        },
      },
    },
    {
      trace: {
        trace: {
          postProcessingTrace: {
            modelInvocationInput: { traceId: "post", type: "POST_PROCESSING", text: "POST_TEXT" },
            modelInvocationOutput: {
              traceId: "post",
              parsedResponse: { text: "POST_OUT_TEXT" },
              metadata: { usage: { inputTokens: 1000, outputTokens: 2000 } },
            },
          },
        },
      },
    },
    {
      trace: {
        trace: {
          routingClassifierTrace: {
            modelInvocationInput: { traceId: "route", type: "ROUTING", text: "ROUTE_TEXT" },
            invocationInput: {
              traceId: "route",
              invocationType: "AGENT_COLLABORATOR",
              agentCollaboratorInvocationInput: { input: { text: "COLLAB_IN_TEXT" } },
            },
            modelInvocationOutput: {
              traceId: "route",
              rawResponse: { content: "ROUTE_OUT_TEXT" },
              metadata: { usage: { inputTokens: 10000, outputTokens: 20000 } },
            },
            observation: {
              traceId: "route",
              type: "AGENT_COLLABORATOR",
              agentCollaboratorInvocationOutput: { output: { text: "COLLAB_OUT_TEXT" } },
            },
          },
        },
      },
    },
    {
      trace: {
        trace: {
          customOrchestrationTrace: {
            traceId: "custom",
            event: { text: "CUSTOM_TEXT" },
            futureField: unknown,
          },
        },
      },
    },
    {
      trace: {
        trace: {
          guardrailTrace: {
            traceId: "g-1",
            action: "NONE",
            metadata: { totalTimeMs: 5, newContentField: unknown },
            inputAssessments: [piiAssessment("INPUT_PII_TEXT")],
            outputAssessments: [piiAssessment("OUTPUT_PII_TEXT")],
          },
        },
      },
    },
    {
      trace: {
        trace: {
          failureTrace: {
            traceId: "f-1",
            failureCode: 500,
            failureReason: "FAILURE_TEXT",
            metadata: { clientRequestId: "req-f", newContentField: unknown },
          },
        },
      },
    },
    {
      trace: {
        trace: {
          futureTrace: {
            text: unknown,
            guardrailTrace: { action: unknown },
            failureTrace: { failureCode: 400 },
            modelInvocationOutput: { metadata: { usage: { inputTokens: 100, outputTokens: 100 } } },
          },
        },
      },
    },
    { trace: { trace: { $unknown: ["futureTrace", { text: unknown }] } } },
    { files: { files: [{ name: "FILE_NAME_TEXT.png", type: "image/png", bytes: bytes("raw") }] } },
    { chunk: { bytes: bytes("ANSWER_TEXT") } },
  ];
}

function piiAssessment(match: string) {
  return {
    sensitiveInformationPolicy: { piiEntities: [{ match, type: "EMAIL", action: "NONE" }] },
  };
}

test.each([
  ["all on", {}, true, true],
  ["input off", { captureInput: false }, false, true],
  ["output off", { captureOutput: false }, true, false],
  ["both off", { captureInput: false, captureOutput: false }, false, false],
  [
    "masked",
    { mask: (value: unknown) => JSON.parse(JSON.stringify(value).replaceAll("_TEXT", "_MASKED")) },
    false,
    false,
  ],
])(
  "InvokeAgent trace content follows the capture flags (%s)",
  async (_, options, keepsInput, keepsOutput) => {
    const spans = setup(options);
    // Withheld content past the fixed bound must not spend it.
    const prompt = keepsInput ? "PROMPT_TEXT" : `PROMPT_TEXT ${"p".repeat(60_000)}`;
    const events = agentTraceEvents(prompt);
    const [orchestration, pre, post, routing, custom, guardrail, failure] = events.map(
      (event) => event.trace?.trace,
    );

    const client = wrapBedrockAgents(new FakeClient([{ completion: streamOf(events) }]), {
      captureAgentTrace: true,
    });

    const response = (await client.send(
      new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
    )) as { completion: AsyncIterable<unknown> };

    expect(await collect(response.completion)).toEqual(agentTraceEvents(prompt));

    const input = <T>(value: T, withheld?: unknown) => (keepsInput ? value : withheld);
    const output = <T>(value: T, withheld?: unknown) => (keepsOutput ? value : withheld);
    const [span] = spans.getFinishedSpans();
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
    expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(3 + 10 + 1000 + 10000);
    expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(4 + 20 + 2000 + 20000);
    expect(span.attributes["td.metadata.guardrail_action"]).toBe("NONE");
    expect(span.attributes["td.metadata.failure"]).toBe("true");
    expect(span.attributes["td.metadata.failure_code"]).toBe("500");
    expect(span.attributes["td.metadata.failure_reason"]).toBe(
      keepsInput && keepsOutput ? "FAILURE_TEXT" : undefined,
    );
    expect(jsonAttr(span, "td.metadata.output_files")).toEqual([
      { name: output("FILE_NAME_TEXT.png"), type: "image/png" },
    ]);
    expect(jsonAttr(span, "td.metadata.agent_trace")).toEqual([
      {
        agentId: "agent-1",
        eventTime: "2026-01-02T03:04:05.000Z",
        callerChain: [{ agentAliasArn: "arn:alias" }, {}],
        trace: {
          orchestrationTrace: {
            modelInvocationInput: input(orchestration.orchestrationTrace.modelInvocationInput, {
              traceId: "t-1",
              type: "ORCHESTRATION",
            }),
            invocationInput: input(orchestration.orchestrationTrace.invocationInput, {
              traceId: "t-1",
              invocationType: "KNOWLEDGE_BASE",
            }),
            modelInvocationOutput: output(orchestration.orchestrationTrace.modelInvocationOutput, {
              traceId: "t-1",
              metadata: {
                usage: { inputTokens: 3, outputTokens: 4 },
                totalTimeMs: 12,
                clientRequestId: "req-1",
              },
            }),
            rationale: output(orchestration.orchestrationTrace.rationale, { traceId: "t-1" }),
            observation: output(orchestration.orchestrationTrace.observation, {
              traceId: "t-1",
              type: "KNOWLEDGE_BASE",
            }),
          },
        },
      },
      {
        trace: {
          preProcessingTrace: {
            modelInvocationInput: input(pre.preProcessingTrace.modelInvocationInput, {
              traceId: "pre",
              type: "PRE_PROCESSING",
            }),
            modelInvocationOutput: output(pre.preProcessingTrace.modelInvocationOutput, {
              traceId: "pre",
              metadata: { usage: { inputTokens: 10, outputTokens: 20 } },
            }),
          },
        },
      },
      {
        trace: {
          postProcessingTrace: {
            modelInvocationInput: input(post.postProcessingTrace.modelInvocationInput, {
              traceId: "post",
              type: "POST_PROCESSING",
            }),
            modelInvocationOutput: output(post.postProcessingTrace.modelInvocationOutput, {
              traceId: "post",
              metadata: { usage: { inputTokens: 1000, outputTokens: 2000 } },
            }),
          },
        },
      },
      {
        trace: {
          routingClassifierTrace: {
            modelInvocationInput: input(routing.routingClassifierTrace.modelInvocationInput, {
              traceId: "route",
              type: "ROUTING",
            }),
            invocationInput: input(routing.routingClassifierTrace.invocationInput, {
              traceId: "route",
              invocationType: "AGENT_COLLABORATOR",
            }),
            modelInvocationOutput: output(routing.routingClassifierTrace.modelInvocationOutput, {
              traceId: "route",
              metadata: { usage: { inputTokens: 10000, outputTokens: 20000 } },
            }),
            observation: output(routing.routingClassifierTrace.observation, {
              traceId: "route",
              type: "AGENT_COLLABORATOR",
            }),
          },
        },
      },
      {
        trace: {
          customOrchestrationTrace: {
            traceId: "custom",
            event: output(custom.customOrchestrationTrace.event),
          },
        },
      },
      {
        trace: {
          guardrailTrace: {
            traceId: "g-1",
            action: "NONE",
            metadata: { totalTimeMs: 5 },
            inputAssessments: input(guardrail.guardrailTrace.inputAssessments),
            outputAssessments: output(guardrail.guardrailTrace.outputAssessments),
          },
        },
      },
      {
        trace: {
          failureTrace: {
            traceId: "f-1",
            failureCode: 500,
            failureReason:
              keepsInput && keepsOutput ? failure.failureTrace.failureReason : undefined,
            metadata: { clientRequestId: "req-f" },
          },
        },
      },
      { trace: {} },
      { trace: {} },
    ]);

    const exported = Object.values(span.attributes).map(String);
    expect(exported.some((value) => value.includes("_TEXT"))).toBe(keepsInput || keepsOutput);
    expect(exported.some((value) => value.includes("UNKNOWN_SECRET"))).toBe(false);
  },
);

test.each([
  ["masked", { mask: (value: unknown) => value }, undefined],
  ["all on", {}, "FAILURE_TEXT"],
])(
  "InvokeAgent failure metadata follows the capture flags without trace capture (%s)",
  async (_, options, reason) => {
    const spans = setup(options);

    const client = wrapBedrockAgents(
      new FakeClient([
        {
          completion: streamOf([
            {
              trace: {
                trace: { failureTrace: { failureCode: 500, failureReason: "FAILURE_TEXT" } },
              },
            },
          ]),
        },
      ]),
      { captureAgentTrace: false },
    );

    const response = (await client.send(
      new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
    )) as { completion: AsyncIterable<unknown> };

    await collect(response.completion);

    const [span] = spans.getFinishedSpans();
    expect(span.attributes["td.metadata.agent_trace"]).toBeUndefined();
    expect(span.attributes["td.metadata.failure"]).toBe("true");
    expect(span.attributes["td.metadata.failure_code"]).toBe("500");
    expect(span.attributes["td.metadata.failure_reason"]).toBe(reason);
  },
);

test.each([false, true])(
  "InvokeAgent text past the fixed bound is flagged and withheld from a mask (masked %s)",
  async (masked) => {
    const seen: string[] = [];

    const spans = setup(
      masked
        ? {
            mask: (value) => {
              seen.push(JSON.stringify(value));

              return value;
            },
          }
        : {},
    );

    const client = wrapBedrockAgents(
      new FakeClient([
        {
          completion: streamOf(
            Array.from({ length: 1_100 }, () => ({ chunk: { bytes: bytes("x".repeat(100)) } })),
          ),
        },
      ]),
    );

    const response = (await client.send(
      new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
    )) as { completion: AsyncIterable<unknown> };

    await collect(response.completion);

    const [span] = spans.getFinishedSpans();
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);

    if (masked) {
      expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
      expect(seen.some((value) => value.includes("x".repeat(100)))).toBe(false);
    } else {
      const text = jsonAttr(span, "gen_ai.output.messages")[0].parts[0].content as string;
      expect(text.length).toBeGreaterThan(0);
      expect(text.length).toBeLessThan(1_100 * 102);
    }
  },
);

test.each([
  ["trace", { trace: { sessionId: "t".repeat(50_000) } }],
  ["output file", { files: { files: [{ name: "f.txt", type: "t".repeat(50_000) }] } }],
])(
  "masked InvokeAgent keeps complete text when only %s metadata passed the bound",
  async (_kind, metadataEvent) => {
    const seen: string[] = [];

    const spans = setup({
      mask: (value) => {
        seen.push(JSON.stringify(value));

        return value;
      },
    });

    const client = wrapBedrockAgents(
      new FakeClient([
        {
          completion: streamOf([{ chunk: { bytes: bytes("Complete answer") } }, metadataEvent]),
        },
      ]),
      { captureAgentTrace: true },
    );

    const response = (await client.send(
      new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
    )) as { completion: AsyncIterable<unknown> };

    await collect(response.completion);

    const [span] = spans.getFinishedSpans();
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(jsonAttr(span, "gen_ai.output.messages")[0].parts[0].content).toBe(
      JSON.stringify("Complete answer"),
    );
    expect(seen.some((value) => value.includes("Complete answer"))).toBe(true);
  },
);

test.each([
  [
    "a trace larger than the bound",
    [
      { trace: { sessionId: "first" } },
      { trace: { sessionId: "t".repeat(50_000) } },
      { trace: { sessionId: "after" } },
    ],
    STREAM_LIMIT,
  ],
  [
    "traces that would leave no room for the answer",
    Array.from({ length: 20 }, (_, index) => ({ trace: { sessionId: `${index}`.repeat(2_000) } })),
    STREAM_LIMIT,
  ],
  [
    "traces under an odd bound",
    Array.from({ length: 20 }, (_, index) => ({ trace: { sessionId: `${index}`.repeat(2_000) } })),
    STREAM_LIMIT + 1,
  ],
])("masked InvokeAgent keeps the answer after %s", async (_kind, traces, limit) => {
  const seen: string[] = [];

  const spans = setup({
    // Another stream holds 1 byte of the budget.
    batch: { maxStreamBytes: limit + 1 },
    mask: (value) => {
      seen.push(JSON.stringify(value));

      return value;
    },
  });

  const answer = `Complete answer ${"a".repeat(10_000)}`;

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        completion: streamOf([...traces, { chunk: { bytes: bytes(answer) } }]),
      },
    ]),
  );

  const response = (await client.send(
    new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(response.completion);

  const [span] = spans.getFinishedSpans();
  // The traces that did not fit are dropped, and the capture says so.
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  const kept = jsonAttr(span, "td.metadata.agent_trace").map(
    (trace: { sessionId: string }) => trace.sessionId,
  );
  // The kept traces are the ones before the first that did not fit.
  expect(kept.length).toBeGreaterThan(0);
  expect(kept.length).toBeLessThan(traces.length);
  expect(kept).toEqual(traces.slice(0, kept.length).map((event) => event.trace.sessionId));
  expect(jsonAttr(span, "gen_ai.output.messages")[0].parts[0].content).toBe(JSON.stringify(answer));
  expect(seen.some((value) => value.includes("Complete answer"))).toBe(true);
});

function mapperBroke(): never {
  throw Object.assign(new Error("mapper broke"), { name: "MapperError" });
}

const COMPLETE = { chunk: { bytes: new TextEncoder().encode("Complete answer") } };
const AFTER = { chunk: { bytes: new TextEncoder().encode(" after") } };
const UNDECODABLE = { chunk: { bytes: new Uint8Array([0xff]) } };
// "café ok" split inside the é.
const CAFE = new TextEncoder().encode("café ok");

const failingTrace = () => ({
  trace: {
    trace: {
      get failureTrace() {
        return mapperBroke();
      },
    },
  },
});

test.each([
  {
    name: "a text event",
    events: [COMPLETE, UNDECODABLE, AFTER],
    kept: "Complete answer",
    cut: true,
    reported: ["TypeError"],
  },
  {
    // The last text event: a later text event would be rejected, which withholds the output
    // from a mask on its own.
    name: "a masked text event",
    masked: true,
    events: [COMPLETE, UNDECODABLE],
    kept: undefined,
    cut: true,
    reported: ["TypeError"],
  },
  {
    name: "a trace summary",
    events: [COMPLETE, failingTrace(), AFTER],
    kept: "Complete answer after",
    cut: false,
    reported: ["MapperError"],
  },
  {
    // The captured trace content is lost, as a trace dropped by the bound is, but no text is:
    // it is kept, also from a mask.
    name: "masked trace content",
    masked: true,
    captureAgentTrace: true,
    events: [COMPLETE, failingTrace(), AFTER],
    kept: "Complete answer after",
    cut: true,
    reported: ["MapperError"],
  },
  {
    // A character split between two chunks is decoded whole.
    name: "a character split between text events",
    events: [{ chunk: { bytes: CAFE.subarray(0, 4) } }, { chunk: { bytes: CAFE.subarray(4) } }],
    kept: "café ok",
    cut: false,
    reported: [],
  },
  {
    // The stream ends inside the é, so that character is lost.
    name: "text that ends inside a character",
    events: [COMPLETE, { chunk: { bytes: CAFE.subarray(0, 4) } }],
    kept: "Complete answercaf",
    cut: true,
    reported: ["TypeError"],
  },
  {
    // The file metadata is lost, as files dropped by the bound are, but no text is.
    name: "output-file metadata",
    events: [
      COMPLETE,
      {
        files: {
          files: [
            {
              get name() {
                return mapperBroke();
              },
              type: "text/plain",
            },
          ],
        },
      },
      AFTER,
    ],
    kept: "Complete answer after",
    cut: true,
    reported: ["MapperError"],
  },
  {
    name: "the stream end",
    fail: () => vi.spyOn(AgentStreamState.prototype, "finish").mockImplementation(mapperBroke),
    events: [COMPLETE],
    kept: undefined,
    cut: true,
    reported: ["MapperError"],
  },
  {
    // The response's own session ID fails before the text event does, and the stream reports
    // once; its output is still recorded from its events.
    name: "the response fields and a text event",
    sessionId: {
      toString: mapperBroke,
    },
    events: [COMPLETE, UNDECODABLE],
    kept: "Complete answer",
    cut: true,
    reported: ["MapperError"],
  },
])(
  "an InvokeAgent mapping failure in $name is reported once and flags only lost output",
  async ({ masked, captureAgentTrace, fail, sessionId, events, kept, cut, reported }) => {
    fail?.();
    const errors: Error[] = [];

    const spans = setup({
      onError: (error) => errors.push(error),
      ...(masked ? { mask: (value) => value } : {}),
    });

    const client = wrapBedrockAgents(
      new FakeClient([
        {
          completion: streamOf(events),
          sessionId: sessionId ?? "sess-1",
          $metadata: { requestId: "agent-req" },
        },
      ]),
      { captureAgentTrace: captureAgentTrace ?? false },
    );

    const response = (await client.send(
      new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
    )) as { completion: AsyncIterable<unknown> };

    expect(await collect(response.completion)).toHaveLength(events.length);

    expect(errors.map((error) => error.name)).toEqual(reported);
    const [span] = spans.getFinishedSpans();
    expect(span.attributes["gen_ai.response.id"]).toBe("agent-req");
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(cut ? true : undefined);

    if (kept === undefined) {
      expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
    } else {
      // A lost text event keeps no later text, so the output is a prefix of the stream; a lost
      // trace loses no text.
      expect(jsonAttr(span, "gen_ai.output.messages")[0].parts[0].content).toBe(kept);
    }
  },
);

test("masked InvokeAgent keeps complete return control after the text bound", async () => {
  const returnControl = { invocationId: "inv-after-bound" };
  const spans = setup({ mask: (value) => value });

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        completion: streamOf([
          ...Array.from({ length: 1_100 }, () => ({ chunk: { bytes: bytes("x".repeat(100)) } })),
          { returnControl },
        ]),
      },
    ]),
  );

  const response = (await client.send(
    new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(response.completion);

  const [span] = spans.getFinishedSpans();
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(jsonAttr(span, "gen_ai.output.messages")).toEqual({ returnControl });
});

// Return control whose JSON is one byte past MAX_RECORD_BYTES, the bound of its own check.
const oversizedReturnControl = (() => {
  const shape = (actionGroup: string) => ({
    invocationId: "inv-oversized",
    invocationInputs: [{ apiInvocationInput: { actionGroup } }],
  });

  return shape("x".repeat(MAX_RECORD_BYTES - JSON.stringify(shape("")).length + 1));
})();

test("masked InvokeAgent drops return control beyond its own bytes bound", async () => {
  const seen: string[] = [];

  const spans = setup({
    mask: (value) => {
      seen.push(JSON.stringify(value));

      return value;
    },
  });

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        completion: streamOf([
          { chunk: { bytes: bytes("Short answer") } },
          { returnControl: oversizedReturnControl },
        ]),
      },
    ]),
  );

  const response = (await client.send(
    new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(response.completion);

  const [span] = spans.getFinishedSpans();
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(span.attributes["td.metadata.return_control"]).toBe("true");
  expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
  expect(
    seen.some((value) => value.includes("inv-oversized") || value.includes("Short answer")),
  ).toBe(false);
});

test("masked InvokeAgent keeps return control of more than 1,000 items whole", async () => {
  const returnControl = {
    invocationId: "inv-many",
    invocationInputs: Array.from({ length: 1_500 }, () => ({ function: "f" })),
  };

  const spans = setup({ mask: (value) => value });

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        completion: streamOf([{ chunk: { bytes: bytes("Short answer") } }, { returnControl }]),
      },
    ]),
  );

  const response = (await client.send(
    new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "a", sessionId: "s" }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(response.completion);

  const [span] = spans.getFinishedSpans();
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
  expect(span.attributes["td.metadata.return_control"]).toBe("true");
  expect(jsonAttr(span, "gen_ai.output.messages")).toEqual({ returnControl });
});

test("Rerank captures queries, sources, model, ranking, and pagination metadata", async () => {
  const spans = setup();
  const modelArn = "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0";

  const request: RerankCommandInput = {
    queries: [{ type: "TEXT", textQuery: { text: "best observability platform" } }],
    sources: [
      {
        type: "INLINE",
        inlineDocumentSource: { type: "TEXT", textDocument: { text: "Telemetry data" } },
      },
      {
        type: "INLINE",
        inlineDocumentSource: { type: "JSON", jsonDocument: { title: "Other result" } },
      },
    ],
    rerankingConfiguration: {
      type: "BEDROCK_RERANKING_MODEL",
      bedrockRerankingConfiguration: {
        numberOfResults: 2,
        modelConfiguration: {
          modelArn,
          additionalModelRequestFields: { max_tokens_per_doc: 256 },
        },
      },
    },
  };

  const requestSnapshot = structuredClone(request);

  const results = [
    {
      index: 0,
      relevanceScore: 0.91,
      document: { type: "TEXT", textDocument: { text: "Telemetry data" } },
    },
    { index: 1, relevanceScore: 0.12 },
  ];

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        results,
        nextToken: "page-2",
        $metadata: { requestId: "rerank-1", httpStatusCode: 200 },
      },
    ]),
  );

  await client.send(new RerankCommand(request));

  expect(request).toEqual(requestSnapshot);
  expect(client.calls[0]).toEqual(requestSnapshot);
  const [span] = spans.getFinishedSpans();
  expect(span.name).toBe("rerank cohere.rerank-v3-5:0");
  expect(span.attributes["gen_ai.operation.name"]).toBe("rerank");
  expect(span.attributes["gen_ai.provider.name"]).toBe("amazon-bedrock");
  expect(span.attributes["gen_ai.request.model"]).toBe(modelArn);
  expect(span.attributes["gen_ai.response.id"]).toBe("rerank-1");
  expect(span.attributes["td.metadata.requested_result_count"]).toBe("2");
  expect(span.attributes["td.metadata.result_count"]).toBe("2");
  expect(span.attributes["td.metadata.has_next_token"]).toBe("true");
  expect(jsonAttr(span, "gen_ai.input.messages")).toEqual({
    queries: request.queries,
    sources: request.sources,
    additionalModelRequestFields: { max_tokens_per_doc: 256 },
  });
  expect(jsonAttr(span, "gen_ai.output.messages")).toEqual(results);
});

// Rerank sources and results whose JSON passes MAX_RECORD_BYTES, the default capture bound.
const MEBIBYTE_TEXT = "x".repeat(1024 * 1024);

const largeSources = Array.from({ length: 17 }, (_, index) => ({
  type: "INLINE" as const,
  inlineDocumentSource: {
    type: "TEXT" as const,
    textDocument: { text: `source-${index}:${MEBIBYTE_TEXT}` },
  },
}));

const largeResults = Array.from({ length: 17 }, (_, index) => ({
  index,
  relevanceScore: 1 / (index + 1),
  document: { type: "TEXT", textDocument: { text: `result-${index}:${MEBIBYTE_TEXT}` } },
}));

test("Rerank bounds large source and result captures while preserving counts", async () => {
  const spans = setup();

  const client = wrapBedrockAgents(new FakeClient([{ results: largeResults }]));

  await client.send(
    new RerankCommand({
      queries: [{ type: "TEXT", textQuery: { text: "observability" } }],
      sources: largeSources,
      rerankingConfiguration: {
        type: "BEDROCK_RERANKING_MODEL",
        bedrockRerankingConfiguration: {
          modelConfiguration: {
            modelArn: "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0",
          },
        },
      },
    }),
  );

  const [span] = spans.getFinishedSpans();
  const input = jsonAttr(span, "gen_ai.input.messages");
  const output = jsonAttr(span, "gen_ai.output.messages");

  const textsOf = (values: any[]): string[] =>
    values.flatMap((value) => {
      const text = (value.inlineDocumentSource ?? value.document).textDocument.text;

      return text === undefined ? [] : [text];
    });

  const sameTexts = (kept: string[], sent: string[]) =>
    kept.every((text, index) => text === sent[index]);

  // Fifteen 1 MiB texts and their JSON fit in MAX_RECORD_BYTES; the sixteenth does not.
  expect(textsOf(input.sources)).toHaveLength(15);
  expect(sameTexts(textsOf(input.sources), textsOf(largeSources))).toBe(true);
  expect(textsOf(output)).toHaveLength(15);
  expect(sameTexts(textsOf(output), textsOf(largeResults))).toBe(true);
  expect(JSON.stringify(input).length).toBeLessThanOrEqual(MAX_RECORD_BYTES);
  expect(JSON.stringify(output).length).toBeLessThanOrEqual(MAX_RECORD_BYTES);
  expect(span.attributes["td.metadata.result_count"]).toBe("17");
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test("Rerank withholds captures cut to the retention bound from a mask", async () => {
  const keys: unknown[] = [];

  const spans = setup({
    mask: (value, context) => {
      keys.push(context.key);

      return value;
    },
  });

  const client = wrapBedrockAgents(new FakeClient([{ results: largeResults }]));

  await client.send(
    new RerankCommand({
      queries: [{ type: "TEXT", textQuery: { text: "observability" } }],
      sources: largeSources,
      rerankingConfiguration: {
        type: "BEDROCK_RERANKING_MODEL",
        bedrockRerankingConfiguration: {
          modelConfiguration: {
            modelArn: "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0",
          },
        },
      },
    }),
  );

  const [span] = spans.getFinishedSpans();

  expect(keys).not.toContain("gen_ai.input.messages");
  expect(keys).not.toContain("gen_ai.output.messages");
  expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
  expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
  expect(span.attributes["td.metadata.result_count"]).toBe("17");
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test("Rerank without a mask passes cut input to the sampler", async () => {
  const sampled: Attributes[] = [];

  setup({
    sampler: {
      shouldSample(_context, _traceId, _name, _kind, attributes) {
        sampled.push({ ...attributes });

        return { decision: SamplingDecision.RECORD_AND_SAMPLED };
      },
      toString: () => "recording",
    },
  });

  const client = wrapBedrockAgents(new FakeClient([{ results: [] }]));

  await client.send(
    new RerankCommand({
      queries: [{ type: "TEXT", textQuery: { text: "observability" } }],
      sources: largeSources,
      rerankingConfiguration: {
        type: "BEDROCK_RERANKING_MODEL",
        bedrockRerankingConfiguration: {
          modelConfiguration: {
            modelArn: "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0",
          },
        },
      },
    }),
  );

  expect(sampled).toHaveLength(1);
  expect(String(sampled[0]?.["gen_ai.input.messages"])).toContain("source-0");
  expect(sampled[0]?.["telemetry.dev.capture.truncated"]).toBe(true);
});

test("Retrieve and RetrieveAndGenerate capture outputs and citations", async () => {
  const spans = setup();

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        retrievalResults: [{ content: { text: "doc" }, score: 0.9 }],
        guardrailAction: "NONE",
      },
      {
        output: { text: "answer" },
        citations: [{ generatedResponsePart: {} }],
        sessionId: "sess-2",
      },
    ]),
  );

  await client.send(
    new RetrieveCommand({ knowledgeBaseId: "kb-1", retrievalQuery: { text: "question" } }),
  );
  await client.send(
    new RetrieveAndGenerateCommand({
      input: { text: "question" },
      retrieveAndGenerateConfiguration: {
        type: "KNOWLEDGE_BASE",
        knowledgeBaseConfiguration: {
          knowledgeBaseId: "kb-1",
          modelArn: "arn:aws:bedrock:us::model/foo",
        },
      },
    }),
  );

  const [retrieve, rag] = spans.getFinishedSpans();
  expect(retrieve.name).toBe("retrieve kb-1");
  expect(retrieve.attributes["gen_ai.provider.name"]).toBe("amazon-bedrock");
  expect(retrieve.attributes["td.metadata.citation_count"]).toBe("1");
  expect(rag.name).toBe("retrieve_and_generate foo");
  expect(rag.attributes["td.metadata.citation_count"]).toBe("1");
  expect(jsonAttr(rag, "gen_ai.output.messages")[0].parts[0].content).toBe("answer");
});

test("Retrieve records an image query and an image result without the image bytes", async () => {
  const spans = setup();
  const byteContent = "data:image/png;base64,iVBORw0KGgo=";
  const location = { type: "S3", s3Location: { uri: "s3://docs/chart.png" } };
  const response = {
    retrievalResults: [
      { content: { type: "IMAGE", byteContent }, location },
      { content: { type: "TEXT", text: "doc" } },
    ],
  };
  const client = wrapBedrockAgents(new FakeClient([response]));

  const returned = await client.send(
    new RetrieveCommand({
      knowledgeBaseId: "kb-1",
      retrievalQuery: {
        type: "IMAGE",
        image: { format: "png", inlineContent: new Uint8Array([137, 80]) },
      },
    }),
  );

  const [span] = spans.getFinishedSpans();
  expect(jsonAttr(span, "gen_ai.input.messages")).toEqual({
    type: "IMAGE",
    image: { format: "png" },
  });
  expect(jsonAttr(span, "gen_ai.output.messages")).toEqual([
    { content: { type: "IMAGE" }, location },
    { content: { type: "TEXT", text: "doc" } },
  ]);
  expect(returned).toMatchObject({ retrievalResults: [{ content: { byteContent } }, {}] });
});

test("RetrieveAndGenerateStream and InvokeFlow finish from streams", async () => {
  const spans = setup();

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        stream: streamOf([
          { output: { text: "rag" } },
          { citation: {} },
          { guardrail: { action: "NONE" } },
        ]),
        sessionId: "sess-stream",
      },
      {
        responseStream: streamOf([
          {
            flowOutputEvent: { content: { document: { value: 1 } }, nodeName: "n", nodeType: "x" },
          },
          {
            flowMultiTurnInputRequestEvent: { content: { document: { prompt: "more" } } },
          },
          { flowCompletionEvent: { completionReason: "SUCCESS" } },
        ]),
      },
    ]),
  );

  const rag = (await client.send(
    new RetrieveAndGenerateStreamCommand({ input: { text: "q" } }),
  )) as { stream: AsyncIterable<unknown> };

  await collect(rag.stream);

  const flow = (await client.send(
    new InvokeFlowCommand({ flowIdentifier: "flow-1", flowAliasIdentifier: "alias", inputs: [] }),
  )) as { responseStream: AsyncIterable<unknown> };

  await collect(flow.responseStream);

  const [ragSpan, flowSpan] = spans.getFinishedSpans();
  expect(jsonAttr(ragSpan, "gen_ai.output.messages")[0].parts[0].content).toBe("rag");
  expect(ragSpan.attributes["td.metadata.citation_count"]).toBe("1");
  expect(ragSpan.attributes["td.metadata.bedrock_session_id"]).toBe("sess-stream");
  expect(flowSpan.name).toBe("invoke_flow flow-1");
  expect(flowSpan.attributes["gen_ai.provider.name"]).toBe("amazon-bedrock");
  expect(jsonAttr(flowSpan, "gen_ai.output.messages")).toEqual([
    { document: { value: 1 } },
    { document: { prompt: "more" } },
  ]);
  expect(flowSpan.attributes["gen_ai.response.finish_reasons"]).toEqual(["SUCCESS"]);
});

test("modeled stream errors from Agent, RAG, and Flow mark spans as errors", async () => {
  const spans = setup();

  const client = wrapBedrockAgents(
    new FakeClient([
      {
        completion: streamOf([
          { chunk: { bytes: "agent partial" } },
          {
            internalServerException: {
              name: "InternalServerException",
              message: "agent stream failed",
              $metadata: { requestId: "agent-stream-error", httpStatusCode: 500 },
            },
          },
        ]),
      },
      {
        stream: streamOf([
          { output: { text: "rag partial" } },
          {
            throttlingException: {
              name: "ThrottlingException",
              message: "rag stream failed",
              $metadata: { requestId: "rag-stream-error", httpStatusCode: 429 },
            },
          },
        ]),
      },
      {
        responseStream: streamOf([
          { flowOutputEvent: { content: { document: { value: 1 } } } },
          {
            validationException: {
              name: "ValidationException",
              message: "flow stream failed",
              $metadata: { requestId: "flow-stream-error", httpStatusCode: 400 },
            },
          },
        ]),
      },
    ]),
  );

  const agent = (await client.send(
    new InvokeAgentCommand({ agentId: "agent-1", agentAliasId: "alias", sessionId: "sess" }),
  )) as { completion: AsyncIterable<unknown> };

  await collect(agent.completion);

  const rag = (await client.send(
    new RetrieveAndGenerateStreamCommand({ input: { text: "q" } }),
  )) as { stream: AsyncIterable<unknown> };

  await collect(rag.stream);

  const flow = (await client.send(
    new InvokeFlowCommand({ flowIdentifier: "flow-1", flowAliasIdentifier: "alias", inputs: [] }),
  )) as { responseStream: AsyncIterable<unknown> };

  await collect(flow.responseStream);

  const [agentSpan, ragSpan, flowSpan] = spans.getFinishedSpans();
  expect(agentSpan.attributes["error.type"]).toBe("InternalServerException");
  expect(agentSpan.attributes["gen_ai.response.id"]).toBe("agent-stream-error");
  expect(agentSpan.attributes["aws.http.status_code"]).toBe(500);
  expect(jsonAttr(agentSpan, "gen_ai.output.messages")[0].parts[0].content).toBe("agent partial");
  expect(ragSpan.attributes["error.type"]).toBe("ThrottlingException");
  expect(ragSpan.attributes["gen_ai.response.id"]).toBe("rag-stream-error");
  expect(ragSpan.attributes["aws.http.status_code"]).toBe(429);
  expect(jsonAttr(ragSpan, "gen_ai.output.messages")[0].parts[0].content).toBe("rag partial");
  expect(flowSpan.attributes["error.type"]).toBe("ValidationException");
  expect(flowSpan.attributes["gen_ai.response.id"]).toBe("flow-stream-error");
  expect(flowSpan.attributes["aws.http.status_code"]).toBe(400);
  expect(jsonAttr(flowSpan, "gen_ai.output.messages")).toEqual([{ document: { value: 1 } }]);
});

test("global agents instrumentation patches the real client once and restores its inherited send", async () => {
  const spans = setup();
  const proto = BedrockAgentRuntimeClient.prototype;
  const command = new RetrieveCommand({ knowledgeBaseId: "kb-1", retrievalQuery: { text: "q" } });

  const client = new BedrockAgentRuntimeClient({
    region: "us-east-1",
    credentials: { accessKeyId: "test", secretAccessKey: "test" },
    maxAttempts: 1,
    requestHandler: jsonRequestHandler("agent-global-1", {
      retrievalResults: [{ content: { text: "doc" } }],
    }),
  });

  // AWS clients inherit send from the Smithy base class.
  expect(Object.hasOwn(proto, "send")).toBe(false);

  try {
    instrumentBedrockAgents();
    instrumentBedrockAgents();

    await client.send(command);
    expect(spans.getFinishedSpans()).toHaveLength(1);
    expect(spans.getFinishedSpans()[0]!.attributes["gen_ai.response.id"]).toBe("agent-global-1");

    const telemetryWrapper = Object.getOwnPropertyDescriptor(proto, "send")?.value;
    const laterWrapper = async () => ({ retrievalResults: [] });
    Object.defineProperty(proto, "send", {
      configurable: true,
      writable: true,
      value: laterWrapper,
    });
    uninstrumentBedrockAgents();
    expect(Object.getOwnPropertyDescriptor(proto, "send")?.value).toBe(laterWrapper);
    Object.defineProperty(proto, "send", {
      configurable: true,
      writable: true,
      value: telemetryWrapper,
    });
    uninstrumentBedrockAgents();
    expect(Object.hasOwn(proto, "send")).toBe(false);

    await client.send(command);
    expect(spans.getFinishedSpans()).toHaveLength(1);

    const priorOwner = async () => ({ retrievalResults: [] });
    Object.defineProperty(proto, "send", {
      configurable: true,
      writable: true,
      value: priorOwner,
    });
    instrumentBedrockAgents();
    expect(Object.getOwnPropertyDescriptor(proto, "send")?.value).not.toBe(priorOwner);
    uninstrumentBedrockAgents();
    expect(Object.getOwnPropertyDescriptor(proto, "send")?.value).toBe(priorOwner);
  } finally {
    uninstrumentBedrockAgents();
    Reflect.deleteProperty(proto, "send");
  }
});
