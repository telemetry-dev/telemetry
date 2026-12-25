import {
  InMemorySpanExporter,
  SamplingDecision,
  type ReadableSpan,
  type Sampler,
} from "@opentelemetry/sdk-trace-base";
import {
  AggregationTemporality,
  DataPointType,
  type PushMetricExporter,
  type ResourceMetrics,
} from "@opentelemetry/sdk-metrics";
import {
  type ChatMessage,
  flush,
  getPrompt,
  init,
  MAX_RECORD_BYTES,
  shutdown,
  StreamCapture,
} from "@telemetry-dev/sdk";
import * as telemetrySdk from "@telemetry-dev/sdk";
import {
  FunctionCallingConfigMode,
  GoogleGenAI,
  Type,
  type Content,
  type FunctionCall,
  type Part,
  type Tool,
} from "@google/genai";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { wrapGoogleGenAI } from "../src/index.ts";

const SPAN_STATUS_UNSET = 0;
const SPAN_STATUS_ERROR = 2;

type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

// A fake streamed chunk: only the fields the wrapper reads from a generateContentStream response.
interface FakeStreamChunk {
  responseId?: string;
  candidates: Array<{ content: Content; finishReason?: string }>;
  automaticFunctionCallingHistory?: Content[];
}

interface CapturedRequest {
  method: string | undefined;
  path: string;
  body: JsonValue | undefined;
}

function jsonResponse(body: JsonValue): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

function jsonErrorResponse(status: number, message: string): Response {
  return new Response(JSON.stringify({ error: { message, status, code: status } }), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function sseResponse(chunks: JsonValue[]): Response {
  const body = chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join("");

  return new Response(body, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

function erroringSseResponse(chunks: JsonValue | JsonValue[], error: Error): Response {
  const encoder = new TextEncoder();
  const pending = Array.isArray(chunks) ? [...chunks] : [chunks];

  const body = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        const chunk = pending.shift();

        if (chunk !== undefined) {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`));

          return;
        }

        controller.error(error);
      },
    },
    { highWaterMark: 0 },
  );

  return new Response(body, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

function createFakeFetch(...responses: Response[]) {
  const requests: CapturedRequest[] = [];

  const fetchImpl: typeof fetch = async (input, init) => {
    const url = input instanceof Request ? input.url : String(input);

    const bodyText = typeof init?.body === "string" ? init.body : undefined;

    requests.push({
      method: init?.method,
      path: new URL(url).pathname + new URL(url).search,
      body: bodyText ? JSON.parse(bodyText) : undefined,
    });
    const response = responses.shift();

    if (!response) throw new Error(`unexpected request to ${url}`);

    return response;
  };

  return { fetch: fetchImpl, requests };
}

// Most tests reach the stream bound at 48 KiB: another stream holds a byte, and the setup sizes
// the shared bound to leave a stream these tests start 48 KiB.
const STREAM_LIMIT = 48 * 1024;
let otherStream: StreamCapture | undefined;

beforeEach(() => {
  otherStream = new StreamCapture(1);
});

// Requests, unary responses, and AFC history are kept up to MAX_RECORD_BYTES of JSON. As a JSON
// string OVER_RECORD alone is 2 bytes over it; NEAR_RECORD leaves about 5,000 bytes. Built once.
const OVER_RECORD = "x".repeat(MAX_RECORD_BYTES);
const NEAR_RECORD = "p".repeat(MAX_RECORD_BYTES - 5_000);

function setupSpans(
  options: {
    captureInput?: boolean;
    captureOutput?: boolean;
    mask?: (value: unknown, context: { key: string }) => unknown;
    maxAttributeLength?: number;
    onError?: (cause: Error) => void;
    sampler?: Sampler;
    batch?: { maxStreamBytes?: number };
  } = {},
): InMemorySpanExporter {
  const spanExporter = new InMemorySpanExporter();
  init(
    {
      apiKey: "td_live_test",
      serviceName: "google-genai-tests",
      environment: "test",
      exportMode: "immediate",
      logLevel: "silent",
      fetch: async () => new Response(null, { status: 200 }),
      batch: { maxStreamBytes: STREAM_LIMIT + 1 },
      ...options,
    },
    { spanExporter },
  );

  return spanExporter;
}

function setupSpansAndMetrics() {
  const spanExporter = new InMemorySpanExporter();
  const metricBatches: ResourceMetrics[] = [];

  const metricExporter: PushMetricExporter = {
    export: (resourceMetrics, resultCallback) => {
      metricBatches.push(resourceMetrics);
      resultCallback({ code: 0 });
    },
    selectAggregationTemporality: () => AggregationTemporality.DELTA,
    forceFlush: () => Promise.resolve(),
    shutdown: () => Promise.resolve(),
  };

  init(
    {
      apiKey: "td_live_test",
      serviceName: "google-genai-tests",
      environment: "test",
      exportMode: "immediate",
      logLevel: "silent",
      fetch: async () => new Response(null, { status: 200 }),
    },
    { spanExporter, metricExporter },
  );

  return { spanExporter, metricBatches };
}

function outputChunkIntervalCount(metricBatches: ResourceMetrics[]): number {
  let count = 0;

  for (const batch of metricBatches) {
    for (const scope of batch.scopeMetrics) {
      for (const metric of scope.metrics) {
        if (metric.descriptor.name !== "gen_ai.client.operation.time_per_output_chunk") continue;

        if (metric.dataPointType !== DataPointType.HISTOGRAM) throw new Error("expected histogram");

        for (const point of metric.dataPoints) count += point.value.count;
      }
    }
  }

  return count;
}

function clientWith(): GoogleGenAI {
  return wrapGoogleGenAI(new GoogleGenAI({ apiKey: "test" }));
}

async function finishedSpans(
  exporter: InMemorySpanExporter,
  expectedCount: number,
): Promise<ReadableSpan[]> {
  for (let attempt = 0; attempt < 20; attempt += 1) {
    await flush();
    const spans = exporter.getFinishedSpans();

    if (spans.length === expectedCount) return spans;

    if (spans.length > expectedCount) expect(spans).toHaveLength(expectedCount);
    await Promise.resolve();
  }

  expect(exporter.getFinishedSpans()).toHaveLength(expectedCount);

  return exporter.getFinishedSpans();
}

async function exportedSpan(exporter: InMemorySpanExporter): Promise<ReadableSpan> {
  const spans = await finishedSpans(exporter, 1);

  return spans[0]!;
}

function jsonAttr<T>(span: ReadableSpan, key: string): T {
  const value = span.attributes[key];
  expect(Object.prototype.toString.call(value)).toBe("[object String]");

  return JSON.parse(String(value)) as T;
}

function messagesAttr(span: ReadableSpan, key: "gen_ai.input.messages" | "gen_ai.output.messages") {
  return jsonAttr<unknown[]>(span, key);
}

afterEach(async () => {
  otherStream?.release();
  vi.unstubAllGlobals();
  await shutdown();
  vi.restoreAllMocks();
});

test.each([
  { contents: "changed in place", captureInput: true, olderCore: false },
  { contents: "changed in place", captureInput: false, olderCore: false },
  { contents: "new", captureInput: true, olderCore: false },
  { contents: "changed in place", captureInput: true, olderCore: true },
])(
  "generateContent outside withPrompt records the prompt of $contents contents, input capture $captureInput, older core $olderCore",
  async ({ contents: kind, captureInput, olderCore }) => {
    if (olderCore) {
      vi.spyOn(
        telemetrySdk as { promptAttributesFor: unknown },
        "promptAttributesFor",
        "get",
      ).mockReturnValue(undefined);
    }

    const prompt = await getPrompt("support/reply", {
      apiKey: "td_live_a",
      baseUrl: "https://prompts.google-genai.test",
      fetch: async () =>
        Response.json({
          name: "support/reply",
          type: "chat",
          label: "production",
          version: 12,
          messages: [
            { role: "system", content: "You answer for the {{team}} desk." },
            { role: "user", content: "Where is order {{order}}?" },
          ],
          text: null,
          model: { provider: "gcp.gemini", name: "gemini-2.5-flash" },
          parameters: {},
          tools: [],
          responseFormat: { type: "text" },
          rollout: null,
        }),
    });
    const [system, user] = prompt.compile({ team: "billing", order: "#4" }) as ChatMessage[];
    const parts = [{ text: user!.content }];
    // Gemini takes parts: a message changed in place keeps its tag, a new one has none.
    const content = kind === "new" ? { role: "user", parts } : Object.assign(user!, { parts });
    const spans = setupSpans({ captureInput });
    const fake = createFakeFetch(
      jsonResponse({
        candidates: [
          { content: { role: "model", parts: [{ text: "Soon." }] }, finishReason: "STOP" },
        ],
      }),
    );
    vi.stubGlobal("fetch", fake.fetch);

    await clientWith().models.generateContent({
      model: "gemini-2.5-flash",
      contents: [content],
      config: { temperature: 0.2, systemInstruction: system!.content },
    });

    const { attributes } = await exportedSpan(spans);
    expect(attributes["gen_ai.request.temperature"]).toBe(0.2);
    expect(fake.requests[0]!.body).toMatchObject({
      contents: [{ role: "user", parts: [{ text: "Where is order #4?" }] }],
    });

    if (olderCore || kind === "new") {
      expect(attributes["td.prompt.name"]).toBeUndefined();

      return;
    }

    expect(attributes).toMatchObject({
      "td.prompt.name": "support/reply",
      "td.prompt.version": 12,
      "td.prompt.label": "production",
    });
    expect(attributes["td.prompt.variables"]).toBe(
      captureInput ? '{"team":"billing","order":"#4"}' : undefined,
    );
  },
);

test("generateContent maps request, response, usage, finish reason, provider, and sampling attributes", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [
        {
          content: { role: "model", parts: [{ text: "Hello there" }] },
          finishReason: "STOP",
        },
      ],
      modelVersion: "gemini-2.5-flash-001",
      responseId: "resp_123",
      usageMetadata: {
        promptTokenCount: 12,
        candidatesTokenCount: 4,
        totalTokenCount: 16,
        cachedContentTokenCount: 2,
        thoughtsTokenCount: 1,
        toolUsePromptTokenCount: 3,
      },
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const response = await client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: [{ role: "user", parts: [{ text: "Say hello" }] }],
    config: {
      systemInstruction: { parts: [{ text: "Be terse" }] },
      temperature: 0.4,
      topP: 0.9,
      topK: 20,
      maxOutputTokens: 128,
      stopSequences: ["END"],
      seed: 42,
    },
  });

  expect(response.text).toBe("Hello there");
  const span = await exportedSpan(spans);
  expect(span.name).toBe("chat gemini-2.5-flash");
  expect(span.attributes["gen_ai.operation.name"]).toBe("chat");
  expect(span.attributes["gen_ai.provider.name"]).toBe("gcp.gemini");
  expect(span.attributes["gen_ai.request.model"]).toBe("gemini-2.5-flash");
  expect(span.attributes["gen_ai.request.temperature"]).toBe(0.4);
  expect(span.attributes["gen_ai.request.top_p"]).toBe(0.9);
  expect(span.attributes["gen_ai.request.top_k"]).toBe(20);
  expect(span.attributes["gen_ai.request.max_tokens"]).toBe(128);
  expect(span.attributes["gen_ai.request.stop_sequences"]).toEqual(["END"]);
  expect(span.attributes["gen_ai.request.seed"]).toBe(42);
  expect(jsonAttr(span, "gen_ai.system_instructions")).toEqual({ parts: [{ text: "Be terse" }] });
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual([
    { role: "user", parts: [{ text: "Say hello" }] },
  ]);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "Hello there" }] },
  ]);
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(12);
  expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(4);
  expect(span.attributes["gen_ai.usage.total_tokens"]).toBe(16);
  expect(span.attributes["gen_ai.usage.cache_read.input_tokens"]).toBe(2);
  expect(span.attributes["gen_ai.usage.reasoning.output_tokens"]).toBe(1);
  expect(span.attributes["google_genai.usage.tool_use_prompt_tokens"]).toBe(3);
  expect(span.attributes["gen_ai.response.id"]).toBe("resp_123");
  expect(span.attributes["gen_ai.response.model"]).toBe("gemini-2.5-flash-001");
  expect(span.attributes["gen_ai.response.finish_reasons"]).toEqual(["STOP"]);
});

test("generateContent normalizes part-array input before recording", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [{ content: { role: "model", parts: [{ text: "An image." }] } }],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const contents = [
    { text: "Describe this image" },
    { inlineData: { mimeType: "image/png", data: "abc123" } },
  ];

  await client.models.generateContent({ model: "gemini-2.5-flash", contents });

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual([
    {
      role: "user",
      parts: [{ text: "Describe this image" }, { inlineData: { mimeType: "image/png" } }],
    },
  ]);
});

test("structured output records json output type", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [
        {
          content: { role: "model", parts: [{ text: '{"answer":"42"}' }] },
          finishReason: "STOP",
        },
      ],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();
  await client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: "Return JSON",
    config: {
      responseMimeType: "application/json",
      responseJsonSchema: {
        type: "object",
        properties: { answer: { type: "string" } },
      },
    },
  });
  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.output.type"]).toBe("json");
});

test("function tools map definitions, toolConfig, and functionCall output", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [
        {
          content: {
            role: "model",
            parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
          },
          finishReason: "STOP",
        },
      ],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();
  await client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: "Weather?",
    config: {
      tools: [
        {
          functionDeclarations: [
            {
              name: "get_weather",
              description: "Get weather",
              parameters: { type: Type.OBJECT, properties: { city: { type: Type.STRING } } },
            },
            {
              name: "get_time",
              parametersJsonSchema: { type: "object", properties: { zone: { type: "string" } } },
            },
          ],
        },
      ],
      toolConfig: { functionCallingConfig: { mode: FunctionCallingConfigMode.ANY } },
    },
  });
  const span = await exportedSpan(spans);
  expect(jsonAttr(span, "gen_ai.tool.definitions")).toEqual([
    {
      type: "function",
      name: "get_weather",
      description: "Get weather",
      parameters: { type: Type.OBJECT, properties: { city: { type: Type.STRING } } },
    },
    {
      type: "function",
      name: "get_time",
      parameters: { type: "object", properties: { zone: { type: "string" } } },
    },
  ]);
  expect(jsonAttr(span, "google_genai.request.tool_config")).toEqual({
    functionCallingConfig: { mode: FunctionCallingConfigMode.ANY },
  });
  expect(messagesAttr(span, "gen_ai.output.messages")[0]).toEqual({
    role: "model",
    parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
  });
  expect(span.attributes["gen_ai.response.finish_reasons"]).toEqual(["STOP"]);
});

test("generateContent automatic function calls sum usage from internal generateContent calls", async () => {
  const spans = setupSpans();

  const callableTool = {
    name: "get_weather",
    async tool(): Promise<Tool> {
      return {
        functionDeclarations: [
          {
            name: "get_weather",
            description: "Get weather",
            parameters: { type: Type.OBJECT, properties: { city: { type: Type.STRING } } },
          },
        ],
      };
    },
    async callTool(_functionCalls: FunctionCall[]): Promise<Part[]> {
      return [
        {
          functionResponse: {
            name: "get_weather",
            response: { temperature: 21 },
          },
        },
      ];
    },
  };

  const functionCallResponse = {
    responseId: "afc_1",
    candidates: [
      {
        content: {
          role: "model",
          parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
        },
        finishReason: "STOP",
      },
    ],
    usageMetadata: {
      promptTokenCount: 10,
      candidatesTokenCount: 2,
      totalTokenCount: 12,
      toolUsePromptTokenCount: 2,
    },
  };

  const finalResponse = {
    responseId: "afc_2",
    candidates: [
      {
        content: { role: "model", parts: [{ text: "Sunny." }] },
        finishReason: "STOP",
      },
    ],
    usageMetadata: {
      promptTokenCount: 4,
      candidatesTokenCount: 3,
      totalTokenCount: 7,
      toolUsePromptTokenCount: 3,
    },
  };

  const fake = createFakeFetch(jsonResponse(functionCallResponse), jsonResponse(finalResponse));
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const response = await client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: [{ role: "user", parts: [{ text: "Weather?" }] }],
    config: {
      tools: [callableTool],
      automaticFunctionCalling: { maximumRemoteCalls: 2 },
    },
  });

  expect(response.text).toBe("Sunny.");
  expect(fake.requests).toHaveLength(2);
  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual([
    { role: "user", parts: [{ text: "Weather?" }] },
    {
      role: "model",
      parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
    },
    {
      role: "user",
      parts: [{ functionResponse: { name: "get_weather", response: { temperature: 21 } } }],
    },
  ]);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "Sunny." }] },
  ]);
  expect(span.attributes["google_genai.automatic_function_calling"]).toBe(true);
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(14);
  expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(5);
  expect(span.attributes["gen_ai.usage.total_tokens"]).toBe(19);
  expect(span.attributes["google_genai.usage.tool_use_prompt_tokens"]).toBe(5);
});

test("a generateContent call made by an automatic function call keeps its usage on its own span", async () => {
  const spans = setupSpans();

  const response = (part: { [key: string]: JsonValue }, tokens: number) =>
    jsonResponse({
      candidates: [{ content: { role: "model", parts: [part] }, finishReason: "STOP" }],
      usageMetadata: {
        promptTokenCount: tokens,
        totalTokenCount: tokens,
        toolUsePromptTokenCount: tokens,
      },
    });

  const fake = createFakeFetch(
    response({ functionCall: { name: "ask_agent", args: {} } }, 10),
    response({ text: "nested" }, 100),
    response({ text: "done" }, 10),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  await client.models.generateContent({
    model: "outer",
    contents: "go",
    config: {
      tools: [
        {
          async tool(): Promise<Tool> {
            return { functionDeclarations: [{ name: "ask_agent" }] };
          },
          async callTool(): Promise<Part[]> {
            const { text } = await client.models.generateContent({
              model: "nested",
              contents: "go",
            });

            return [{ functionResponse: { name: "ask_agent", response: { text } } }];
          },
        },
      ],
    },
  });

  const [nested, outer] = await finishedSpans(spans, 2);
  expect(nested!.name).toBe("chat nested");
  expect(nested!.attributes["gen_ai.usage.input_tokens"]).toBe(100);
  expect(outer!.name).toBe("chat outer");
  expect(outer!.attributes["gen_ai.usage.input_tokens"]).toBe(20);
  expect(outer!.attributes["gen_ai.usage.total_tokens"]).toBe(20);
  expect(outer!.attributes["google_genai.usage.tool_use_prompt_tokens"]).toBe(20);
});

test("built-in tools map every SDK marker to tool definitions", async () => {
  const spans = setupSpans();

  const client = wrapGoogleGenAI({
    models: {
      generateContent(_params: any) {
        return { text: "ok" };
      },
    },
  });

  client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: "Use tools",
    config: {
      tools: [
        {
          googleSearch: {},
          googleSearchRetrieval: {},
          codeExecution: {},
          urlContext: {},
          computerUse: {},
          fileSearch: {},
          retrieval: {},
          googleMaps: {},
          enterpriseWebSearch: {},
          parallelAiSearch: {},
          mcpServers: [],
        },
      ],
    },
  });
  const span = await exportedSpan(spans);
  expect(jsonAttr(span, "gen_ai.tool.definitions")).toEqual([
    { type: "googleSearch" },
    { type: "googleSearchRetrieval" },
    { type: "codeExecution" },
    { type: "urlContext" },
    { type: "computerUse" },
    { type: "fileSearch" },
    { type: "retrieval" },
    { type: "googleMaps" },
    { type: "enterpriseWebSearch" },
    { type: "parallelAiSearch" },
    { type: "mcpServers" },
  ]);
});

test("multi-candidate responses capture choice count and finish reasons", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [
        {
          index: 0,
          content: { role: "model", parts: [{ text: "A" }] },
          finishReason: "STOP",
        },
        {
          index: 1,
          content: { role: "model", parts: [{ text: "B" }] },
          finishReason: "MAX_TOKENS",
        },
      ],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();
  await client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: "Two answers",
    config: { candidateCount: 2 },
  });
  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.request.choice.count"]).toBe(2);
  expect(span.attributes["gen_ai.response.finish_reasons"]).toEqual(["STOP", "MAX_TOKENS"]);
  expect(messagesAttr(span, "gen_ai.output.messages")).toHaveLength(2);
});

test("streaming aggregates chunks, preserves passthrough, and records time to first chunk", async () => {
  const spans = setupSpans();

  const chunk1 = {
    candidates: [{ content: { role: "model", parts: [{ text: "Hel" }] } }],
    responseId: "stream_1",
    modelVersion: "gemini-2.5-flash-stream",
  };

  const chunk2 = {
    candidates: [{ content: { role: "model", parts: [{ text: "lo" }] } }],
  };

  const chunk3 = {
    candidates: [{ content: { role: "model", parts: [{ text: "!" }] }, finishReason: "STOP" }],
    usageMetadata: {
      promptTokenCount: 3,
      candidatesTokenCount: 2,
      totalTokenCount: 5,
    },
  };

  const fake = createFakeFetch(sseResponse([chunk1, chunk2, chunk3]));
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  });

  const stripTransport = (value: any) => {
    const copy = JSON.parse(JSON.stringify(value)) as { [key: string]: JsonValue };
    delete copy.sdkHttpResponse;

    return copy;
  };

  const seen: object[] = [];

  for await (const chunk of stream) seen.push(stripTransport(chunk));
  expect(seen).toEqual([chunk1, chunk2, chunk3]);
  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.response.time_to_first_chunk"]).toBeDefined();
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(3);
  expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(2);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "Hello!" }] },
  ]);
});

test.each([
  { captureInput: true, captureOutput: true },
  { captureInput: false, captureOutput: true },
  { captureInput: false, captureOutput: false },
])("streaming automatic function calls keep tool turns out of final output %j", async (capture) => {
  const spans = setupSpans(capture);
  const requestContents = [{ role: "user", parts: [{ text: "Weather?" }] }];

  const expectedInput = [
    { role: "user", parts: [{ text: "Weather?" }] },
    {
      role: "model",
      parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
    },
    {
      role: "user",
      parts: [{ functionResponse: { name: "get_weather", response: { temperature: 21 } } }],
    },
  ];

  const functionCallChunk = {
    responseId: "afc_1",
    candidates: [
      {
        content: {
          role: "model",
          parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
        },
      },
    ],
    usageMetadata: {
      promptTokenCount: 10,
      candidatesTokenCount: 2,
      totalTokenCount: 12,
      toolUsePromptTokenCount: 2,
    },
  };

  const functionResponseChunk = {
    candidates: [
      {
        content: {
          role: "user",
          parts: [{ functionResponse: { name: "get_weather", response: { temperature: 21 } } }],
        },
      },
    ],
  };

  const finalChunk = {
    responseId: "afc_2",
    candidates: [
      {
        content: { role: "model", parts: [{ text: "Sunny." }] },
        finishReason: "STOP",
      },
    ],
    usageMetadata: {
      promptTokenCount: 4,
      candidatesTokenCount: 3,
      totalTokenCount: 7,
      toolUsePromptTokenCount: 3,
    },
  };

  const usageChunk = { responseId: "afc_2", usageMetadata: finalChunk.usageMetadata };

  const fake = createFakeFetch(
    sseResponse([functionCallChunk, functionResponseChunk, usageChunk, finalChunk]),
  );
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: requestContents,
  });

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(requestContents).toEqual([{ role: "user", parts: [{ text: "Weather?" }] }]);

  if (capture.captureInput)
    expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(expectedInput);
  else expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();

  if (capture.captureOutput)
    expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
      { role: "model", parts: [{ text: "Sunny." }] },
    ]);
  else expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();

  expect(span.attributes["google_genai.automatic_function_calling"]).toBe(true);
  expect(span.attributes["gen_ai.response.id"]).toBe("afc_2");
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(14);
  expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(5);
  expect(span.attributes["gen_ai.usage.total_tokens"]).toBe(19);
  expect(span.attributes["google_genai.usage.tool_use_prompt_tokens"]).toBe(5);
});

test("streaming AFC input does not consume the resumed output budget", async () => {
  // The history and the output share the stream bound, so it leaves room for both.
  const spans = setupSpans({ batch: { maxStreamBytes: 2 * STREAM_LIMIT } });
  const functionArgument = "x".repeat(47_000);
  const finalText = "y".repeat(3_000);

  const chunks = [
    {
      responseId: "afc_large_1",
      candidates: [
        {
          content: {
            role: "model",
            parts: [{ functionCall: { name: "lookup", args: { value: functionArgument } } }],
          },
        },
      ],
    },
    {
      candidates: [
        {
          content: {
            role: "user",
            parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
          },
        },
      ],
    },
    {
      responseId: "afc_large_2",
      candidates: [{ content: { role: "model", parts: [{ text: finalText }] } }],
    },
  ];

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield* chunks;
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: finalText }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
});

test("streaming AFC applies one cumulative input budget", async () => {
  const spans = setupSpans();
  // The request and the function call each fit, the call within the stream bound, but together
  // they pass the input bound.
  const requestText = NEAR_RECORD;
  const functionArgument = "a".repeat(40_000);
  const finalText = "final";

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          responseId: "afc_bounded_1",
          candidates: [
            {
              content: {
                role: "model",
                parts: [{ functionCall: { name: "lookup", args: { value: functionArgument } } }],
              },
            },
          ],
        };
        yield {
          candidates: [
            {
              content: {
                role: "user",
                parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
              },
            },
          ],
        };
        yield {
          responseId: "afc_bounded_2",
          candidates: [{ content: { role: "model", parts: [{ text: finalText }] } }],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: requestText }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  const input = String(span.attributes["gen_ai.input.messages"]);
  expect(new TextEncoder().encode(input).byteLength).toBeLessThanOrEqual(MAX_RECORD_BYTES);
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual([
    { role: "user", parts: [{ text: requestText }] },
    { role: "user", parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: finalText }] },
  ]);
});

test("authoritative AFC history clears truncation from superseded synthetic turns", async () => {
  const spans = setupSpans();

  const authoritativeHistory = [
    { role: "user", parts: [{ text: "run lookup" }] },
    { role: "model", parts: [{ functionCall: { name: "lookup", args: {} } }] },
    {
      role: "user",
      parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
    },
  ];

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        for (let index = 0; index < 1_001; index += 1) {
          yield { candidates: [{ content: { role: "model", parts: [{ text: "x" }] } }] };
        }

        yield {
          candidates: [
            {
              content: {
                role: "user",
                parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
              },
            },
          ],
        };
        yield {
          automaticFunctionCallingHistory: authoritativeHistory,
          candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "run lookup" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(authoritativeHistory);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "done" }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
});

test("streaming output applies its cumulative limit in UTF-8 bytes", async () => {
  const spans = setupSpans();
  const text = "界".repeat(10_000);

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield { candidates: [{ content: { role: "model", parts: [{ text }] } }] };
        yield { candidates: [{ content: { role: "model", parts: [{ text }] } }] };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  const output = String(span.attributes["gen_ai.output.messages"]);
  expect(new TextEncoder().encode(output).byteLength).toBeLessThanOrEqual(48 * 1024);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test.each([
  [64 * 1024, false],
  [MAX_RECORD_BYTES, true],
] as const)("with the default bounds a stream of %s text bytes is cut: %s", async (length, cut) => {
  otherStream?.release();
  const spans = setupSpans({ batch: {} });
  const piece = OVER_RECORD.slice(0, 1024 * 1024);

  const chunks = Array.from({ length: Math.ceil(length / piece.length) }, (_, index) => ({
    candidates: [
      {
        content: {
          role: "model",
          parts: [{ text: piece.slice(0, Math.min(piece.length, length - index * piece.length)) }],
        },
      },
    ],
  }));

  vi.stubGlobal("fetch", createFakeFetch(sseResponse(chunks)).fetch);
  const stream = await clientWith().models.generateContentStream({
    model: "gemini",
    contents: "go",
  });

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  const output = messagesAttr(span, "gen_ai.output.messages") as Array<{
    parts: Array<{ text: string }>;
  }>;

  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(cut ? true : undefined);
  // The capture holds 2 bytes of [] and 27 of {"role":"model","parts":[]}, then 11 bytes of
  // {"text":""} with the text. A 1 MiB chunk that would pass MAX_RECORD_BYTES is rejected whole,
  // so 15 of the 16 are kept.
  expect(output[0]!.parts[0]!.text.length).toBe(cut ? MAX_RECORD_BYTES - 1024 * 1024 : length);
});

test("streaming capture ignores unretained candidate metadata", async () => {
  const spans = setupSpans();

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: [
            {
              content: { role: "model", parts: [{ text: "kept" }] },
              unusedMetadata: "x".repeat(70_000),
            },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "kept" }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
});

test("streaming capture keeps no output after it rejects a delta, also when the limit rises", async () => {
  const spans = setupSpans();
  const retained = "a".repeat(40_000);

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield { candidates: [{ content: { role: "model", parts: [{ text: retained }] } }] };
        yield {
          candidates: [{ content: { role: "model", parts: [{ text: "b".repeat(10_000) }] } }],
        };
        // The other stream returns its byte, so the limit rises to MAX_RECORD_BYTES.
        otherStream?.release();
        yield {
          candidates: [
            {
              content: { role: "model", parts: [{ text: "c".repeat(10_000) }] },
              finishReason: "STOP",
            },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: retained }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

// A probe that holds nothing sees the room that streams in flight leave. The stream must give
// its bytes back however it ends.
test.each(["ending its span throws", "the provider stream fails", "the caller stops early"])(
  "a stream returns its bytes to the stream bound when %s",
  async (ending) => {
    const spans = setupSpans();

    if (ending === "ending its span throws") {
      const startSpan = telemetrySdk.startSpan;
      vi.spyOn(telemetrySdk, "startSpan").mockImplementation((...args) => {
        const span = startSpan(...args);
        const end = span.end.bind(span);
        vi.spyOn(span, "end").mockImplementation((fields) => {
          end(fields);
          throw new Error("span processor failed");
        });

        return span;
      });
    }

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          yield { candidates: [{ content: { role: "model", parts: [{ text: "first" }] } }] };

          if (ending === "the provider stream fails") throw new Error("stream failed");
          yield {
            candidates: [
              { content: { role: "model", parts: [{ text: " second" }] }, finishReason: "STOP" },
            ],
          };
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "go" }),
    );
    let roomWhileOpen: number | undefined;

    const consumed = (async () => {
      for await (const _chunk of stream) {
        roomWhileOpen ??= new StreamCapture().limit;

        if (ending === "the caller stops early") break;
      }
    })();

    if (ending === "the caller stops early") await consumed;
    else
      await expect(consumed).rejects.toThrow(
        ending === "ending its span throws" ? "span processor failed" : "stream failed",
      );

    expect(roomWhileOpen).toBeLessThan(STREAM_LIMIT);
    expect(new StreamCapture().limit).toBe(STREAM_LIMIT);

    if (ending === "ending its span throws") {
      expect(messagesAttr(await exportedSpan(spans), "gen_ai.output.messages")).toEqual([
        { role: "model", parts: [{ text: "first second" }] },
      ]);
    }
  },
);

test("streamed AFC history holds its bytes in the stream bound until the stream ends", async () => {
  setupSpans();
  const history = "h".repeat(20_000);

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: [{ content: { role: "model", parts: [{ text: "first" }] } }],
          automaticFunctionCallingHistory: [{ role: "user", parts: [{ text: history }] }],
        };
        yield {
          candidates: [
            { content: { role: "model", parts: [{ text: " second" }] }, finishReason: "STOP" },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );
  let roomWhileOpen: number | undefined;

  for await (const _chunk of stream) roomWhileOpen ??= new StreamCapture().limit;

  expect(roomWhileOpen).toBeLessThan(STREAM_LIMIT - history.length);
  expect(new StreamCapture().limit).toBe(STREAM_LIMIT);
});

test("streaming records terminal metadata when the terminal candidate is truncated", async () => {
  const spans = setupSpans();
  const retained = "a".repeat(40_000);

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: [{ index: 1, content: { role: "model", parts: [{ text: retained }] } }],
        };
        yield {
          candidates: [
            {
              index: 1,
              content: { role: "model", parts: [{ text: "b".repeat(50_000) }] },
              finishReason: "MAX_TOKENS",
            },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);

  const output = messagesAttr(span, "gen_ai.output.messages") as Array<{
    role: string;
    parts: Array<{ text?: string }>;
  }>;

  expect(output[0]?.parts[0]?.text).toBe(retained);
  expect(new TextEncoder().encode(JSON.stringify(output)).byteLength).toBeLessThanOrEqual(
    48 * 1024,
  );
  expect(span.attributes["gen_ai.response.finish_reasons"]).toEqual(["MAX_TOKENS"]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test("streaming AFC capture accepts fitting entries after a rejected turn", async () => {
  const spans = setupSpans();

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: [
            {
              content: {
                role: "model",
                parts: [{ functionCall: { name: "lookup", args: { value: "x".repeat(10_000) } } }],
              },
            },
          ],
        };
        yield {
          candidates: [
            {
              content: {
                role: "user",
                parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
              },
            },
          ],
        };
        yield { candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }] };
      },
    },
  });

  // The function call turn does not fit next to the prompt; the function response does.
  const prompt = NEAR_RECORD;

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: prompt }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);

  const input = messagesAttr(span, "gen_ai.input.messages") as Array<{
    role: string;
    parts: unknown[];
  }>;

  expect(input).toHaveLength(2);
  expect(input[0]).toEqual({ role: "user", parts: [{ text: prompt }] });
  expect(input[1]).toEqual({
    role: "user",
    parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
  });
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "done" }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test("unary AFC replacement reports terminal input truncation", async () => {
  const spans = setupSpans();

  const response = {
    candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
    automaticFunctionCallingHistory: [{ role: "user", parts: [{ text: OVER_RECORD }] }],
  };

  const client = wrapGoogleGenAI({
    models: { generateContent: (_params: unknown) => response },
  });

  expect(client.models.generateContent({ model: "gemini", contents: "go" })).toBe(response);

  const span = await exportedSpan(spans);
  const input = String(span.attributes["gen_ai.input.messages"]);
  expect(new TextEncoder().encode(input).byteLength).toBeLessThanOrEqual(MAX_RECORD_BYTES);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test("streaming automatic function history excludes prior synthetic output", async () => {
  const spans = setupSpans();

  const functionCallChunk = {
    responseId: "afc_1",
    candidates: [
      {
        content: {
          role: "model",
          parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
        },
      },
    ],
  };

  const finalChunk = {
    responseId: "afc_2",
    candidates: [
      {
        content: { role: "model", parts: [{ text: "Sunny." }] },
        finishReason: "STOP",
      },
    ],
    automaticFunctionCallingHistory: [
      { role: "user", parts: [{ text: "Weather?" }] },
      {
        role: "model",
        parts: [{ functionCall: { name: "get_weather", args: { city: "Paris" } } }],
      },
      {
        role: "user",
        parts: [{ functionResponse: { name: "get_weather", response: { temperature: 21 } } }],
      },
    ],
  };

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: any) {
        yield functionCallChunk;
        yield finalChunk;
      },
    },
  });

  const stream = await (client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: [{ role: "user", parts: [{ text: "Weather?" }] }],
  }) as any);

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(
    finalChunk.automaticFunctionCallingHistory,
  );
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "Sunny." }] },
  ]);
});

test("streaming keeps thought parts separate from plain text parts", async () => {
  const spans = setupSpans();

  const chunk1 = {
    candidates: [{ content: { role: "model", parts: [{ text: "thinking", thought: true }] } }],
  };

  const chunk2 = {
    candidates: [{ content: { role: "model", parts: [{ text: "answer" }] } }],
  };

  const chunk3 = {
    candidates: [{ finishReason: "STOP" }],
    usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
  };

  const fake = createFakeFetch(sseResponse([chunk1, chunk2, chunk3]));
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Think",
  });

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")[0]).toEqual({
    role: "model",
    parts: [{ text: "thinking", thought: true }, { text: "answer" }],
  });
});

test("streaming mid-stream error records error status with partial output", async () => {
  const spans = setupSpans();

  const chunk = {
    candidates: [{ content: { role: "model", parts: [{ text: "partial" }] } }],
  };

  const fake = createFakeFetch(erroringSseResponse(chunk, new Error("stream failed")));
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  });

  await expect(async () => {
    for await (const _chunk of stream) {
    }
  }).rejects.toThrow("stream failed");
  const span = await exportedSpan(spans);
  expect(span.status.code).toBe(SPAN_STATUS_ERROR);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "partial" }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

function throwingGetter(message: string, enumerable = true): PropertyDescriptor {
  return {
    enumerable,
    get() {
      throw new Error(message);
    },
  };
}

// A parts array that reads as its parts by index, as the chunk timing does, but whose iteration
// fails after it yields `kept`.
function partsThatBreak(kept: object[]): object[] {
  const parts = [...kept, { text: "x" }];
  Object.defineProperty(parts, Symbol.iterator, {
    *value() {
      yield* kept;
      throw new Error("parts broke");
    },
  });

  return parts;
}

type StreamBreak =
  | "parts"
  | "function-call"
  | "function-response"
  | "candidate-metadata"
  | "prompt-feedback"
  | "usage"
  | "afc-history"
  | "chunk-timing"
  | "first-chunk"
  | "end"
  | "parts-uncaptured"
  | "parts-then-usage";

const STREAMED_HISTORY = [
  { role: "user", parts: [{ text: "Weather?" }] },
  { role: "model", parts: [{ functionCall: { name: "lookup", args: {} } }] },
  { role: "user", parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }] },
];

test.each<{
  failure: StreamBreak;
  masked: boolean;
  kept: string | undefined;
  flagged: boolean;
  reported: string;
}>([
  // The part after the failure is not kept, nor the next chunk, so the output is a prefix.
  { failure: "parts", masked: false, kept: "ab", flagged: true, reported: "parts broke" },
  { failure: "parts", masked: true, kept: undefined, flagged: true, reported: "parts broke" },
  // Without a mask the metadata is kept whole, as response content, so its loss is flagged; a
  // mask keeps only its structure, whose loss is not.
  {
    failure: "candidate-metadata",
    masked: false,
    kept: "abc",
    flagged: true,
    reported: "metadata broke",
  },
  {
    failure: "candidate-metadata",
    masked: true,
    kept: "abc",
    flagged: false,
    reported: "metadata broke",
  },
  {
    failure: "prompt-feedback",
    masked: false,
    kept: "abc",
    flagged: true,
    reported: "feedback broke",
  },
  // Each chunk fails, and the stream reports once.
  { failure: "usage", masked: false, kept: "abc", flagged: false, reported: "usage broke" },
  // The history is the only record of the tool calls, so its loss is flagged, also with a mask.
  // It is not output, so the answer is whole, and the history that mapped before is kept.
  { failure: "afc-history", masked: false, kept: "abc", flagged: true, reported: "history broke" },
  { failure: "afc-history", masked: true, kept: "abc", flagged: true, reported: "history broke" },
  { failure: "chunk-timing", masked: false, kept: "abc", flagged: false, reported: "timing broke" },
  { failure: "first-chunk", masked: false, kept: "abc", flagged: false, reported: "update broke" },
  { failure: "end", masked: false, kept: undefined, flagged: true, reported: "end broke" },
  // A failure in an earlier AFC turn keeps no output after it, also once the next turn starts.
  {
    failure: "function-call",
    masked: false,
    kept: undefined,
    flagged: true,
    reported: "parts broke",
  },
  // The function response is lost from the rebuilt history, which is flagged; the answer is whole.
  {
    failure: "function-response",
    masked: false,
    kept: "abc",
    flagged: true,
    reported: "response copy broke",
  },
  // Without output capture the output is not exported, but its loss is still flagged.
  {
    failure: "parts-uncaptured",
    masked: false,
    kept: undefined,
    flagged: true,
    reported: "parts broke",
  },
  // The usage of the next chunk fails too, and the stream reports only the first failure.
  {
    failure: "parts-then-usage",
    masked: false,
    kept: "ab",
    flagged: true,
    reported: "parts broke",
  },
])(
  "a stream whose $failure fails to map reports it and flags only lost content, masked $masked",
  async ({ failure, masked, kept, flagged, reported }) => {
    const errors: Error[] = [];

    const spans = setupSpans({
      onError: (cause) => errors.push(cause),
      ...(masked ? { mask: (value: unknown) => value } : {}),
      ...(failure === "parts-uncaptured" ? { captureOutput: false } : {}),
    });

    const chunks = ["a", "b", "c"].map((text, index) => ({
      responseId: "resp-1",
      candidates: [
        {
          index: 0,
          content: { role: "model", parts: [{ text }] as object[] },
          ...(index === 2 ? { finishReason: "STOP" } : {}),
        },
      ],
      usageMetadata: { promptTokenCount: 3, candidatesTokenCount: index + 1 },
    }));

    // An AFC turn before the answer: a function call, then its response.
    const turns =
      failure === "function-call" || failure === "function-response"
        ? [
            { functionCall: { name: "lookup", args: {} } },
            { functionResponse: { name: "lookup", response: { ok: true } } },
          ].map((part, index) => ({
            responseId: index === 0 ? "turn-1" : undefined,
            candidates: [
              {
                index: 0,
                content: { role: index === 0 ? "model" : "user", parts: [part] as object[] },
              },
            ],
          }))
        : [];

    if (failure === "parts" || failure === "parts-uncaptured" || failure === "parts-then-usage")
      chunks[1]!.candidates[0]!.content.parts = partsThatBreak([{ text: "b" }]);

    if (failure === "function-call") turns[0]!.candidates[0]!.content.parts = partsThatBreak([]);

    if (failure === "function-response")
      Object.defineProperty(
        turns[1]!.candidates[0]!.content.parts[0],
        "extra",
        throwingGetter("response copy broke"),
      );

    if (failure === "parts-then-usage")
      Object.defineProperty(chunks[2], "usageMetadata", throwingGetter("usage broke"));

    if (failure === "candidate-metadata")
      Object.defineProperty(
        chunks[1]!.candidates[0],
        "safetyRatings",
        throwingGetter("metadata broke"),
      );

    if (failure === "prompt-feedback")
      Object.defineProperty(chunks[1], "promptFeedback", throwingGetter("feedback broke"));

    if (failure === "afc-history") {
      Object.assign(chunks[0]!, { automaticFunctionCallingHistory: STREAMED_HISTORY });
      Object.defineProperty(
        chunks[2],
        "automaticFunctionCallingHistory",
        throwingGetter("history broke"),
      );
    }

    for (const chunk of chunks) {
      if (failure === "usage")
        Object.defineProperty(chunk, "usageMetadata", throwingGetter("usage broke"));

      // Not enumerable, so only the chunk timing reads it.
      if (failure === "chunk-timing")
        Object.defineProperty(
          chunk.candidates[0]!.content.parts[0],
          "inlineData",
          throwingGetter("timing broke", false),
        );
    }

    if (failure === "first-chunk") {
      const startSpan = telemetrySdk.startSpan;
      vi.spyOn(telemetrySdk, "startSpan").mockImplementation((...args) => {
        const span = startSpan(...args);
        const update = span.update.bind(span);
        let calls = 0;
        vi.spyOn(span, "update").mockImplementation((fields) => {
          calls += 1;

          if (calls === 1) throw new Error("update broke");

          return update(fields);
        });

        return span;
      });
    }

    let ending = false;

    if (failure === "end") {
      const captureEnabled = telemetrySdk.captureEnabled;
      vi.spyOn(telemetrySdk, "captureEnabled").mockImplementation((...args) => {
        if (ending) throw new Error("end broke");

        return captureEnabled(...args);
      });
    }

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          yield* turns;
          yield* chunks;
          ending = true;
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "Weather?" }),
    );
    const received: unknown[] = [];

    for await (const chunk of stream) received.push(chunk);

    expect(received).toHaveLength(turns.length + 3);
    received.forEach((chunk, index) => expect(chunk).toBe([...turns, ...chunks][index]));
    const span = await exportedSpan(spans);
    expect(errors.map((cause) => cause.message)).toEqual([reported]);
    expect(span.status.code).toBe(SPAN_STATUS_UNSET);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(flagged ? true : undefined);

    if (kept === undefined) expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
    else
      expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
        { role: "model", parts: [{ text: kept }] },
      ]);

    if (failure === "afc-history")
      expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(STREAMED_HISTORY);

    if (failure === "function-response")
      expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(STREAMED_HISTORY.slice(0, 2));
  },
);

test.each<{ partialArgs: JsonValue[] }>([
  { partialArgs: [{ jsonPath: "$.enabled", boolValue: false }] },
  { partialArgs: [{ jsonPath: "$.retries", numberValue: 0 }] },
  {
    partialArgs: [
      { jsonPath: "$.enabled", boolValue: false },
      { jsonPath: "$.retries", numberValue: 0 },
    ],
  },
])("Vertex streaming counts partial values once but not shells: %j", async ({ partialArgs }) => {
  const { spanExporter, metricBatches } = setupSpansAndMetrics();

  const chunks: JsonValue[] = [
    {
      candidates: [
        {
          content: {
            role: "model",
            parts: [
              {
                functionCall: {
                  name: "set_flags",
                  partialArgs: [
                    { jsonPath: "$.enabled", willContinue: true },
                    { jsonPath: "$.label", stringValue: "" },
                  ],
                },
              },
            ],
          },
        },
      ],
    },
    {
      candidates: [
        {
          content: {
            role: "model",
            parts: [
              {
                functionCall: {
                  name: "set_flags",
                  partialArgs,
                },
              },
            ],
          },
        },
      ],
    },
    {
      candidates: [
        {
          content: {
            role: "model",
            parts: [
              {
                functionCall: {
                  name: "set_flags",
                  partialArgs: [{ jsonPath: "$.fallback", nullValue: "NULL_VALUE" }],
                },
              },
            ],
          },
          finishReason: "STOP",
        },
      ],
    },
  ];

  const fake = createFakeFetch(sseResponse(chunks));
  vi.stubGlobal("fetch", fake.fetch);
  const client = wrapGoogleGenAI(new GoogleGenAI({ vertexai: true, apiKey: "test" }));

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Set flags",
  });

  const received = [];

  for await (const chunk of stream) received.push(chunk);

  expect(received).toHaveLength(3);
  expect(received[1]!.candidates?.[0]?.content?.parts?.[0]?.functionCall?.partialArgs).toEqual(
    partialArgs,
  );
  await exportedSpan(spanExporter);
  await flush();
  expect(outputChunkIntervalCount(metricBatches)).toBe(1);
});

test("Vertex streaming retains partial argument chunk intervals when interrupted", async () => {
  const { spanExporter, metricBatches } = setupSpansAndMetrics();

  const first = {
    candidates: [
      {
        content: {
          role: "model",
          parts: [
            {
              functionCall: {
                name: "lookup",
                partialArgs: [{ jsonPath: "$.query", stringValue: "north" }],
              },
            },
          ],
        },
      },
    ],
  };

  const second = {
    candidates: [
      {
        content: {
          role: "model",
          parts: [
            {
              functionCall: {
                name: "lookup",
                partialArgs: [{ jsonPath: "$.limit", numberValue: 0 }],
              },
            },
          ],
        },
      },
    ],
  };

  const fake = createFakeFetch(
    erroringSseResponse([first, second], new Error("stream interrupted")),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = wrapGoogleGenAI(new GoogleGenAI({ vertexai: true, apiKey: "test" }));

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Lookup",
  });

  const iterator = stream[Symbol.asyncIterator]();
  expect(
    (await iterator.next()).value.candidates[0].content.parts[0].functionCall.partialArgs,
  ).toEqual([{ jsonPath: "$.query", stringValue: "north" }]);
  expect(
    (await iterator.next()).value.candidates[0].content.parts[0].functionCall.partialArgs,
  ).toEqual([{ jsonPath: "$.limit", numberValue: 0 }]);
  await expect(iterator.next()).rejects.toThrow("stream interrupted");

  const span = await exportedSpan(spanExporter);
  expect(span.status.code).toBe(SPAN_STATUS_ERROR);
  await flush();
  expect(outputChunkIntervalCount(metricBatches)).toBe(1);
});

test.each(["next", "return", "throw"] as const)(
  "streaming %s timestamps precede telemetry classification",
  async (method) => {
    const spans = setupSpans();
    let now = 0;
    vi.spyOn(performance, "now").mockImplementation(() => now);

    const timings = [
      [100, 30],
      [240, 90],
    ] as const;

    let index = 0;

    const pull = async () => {
      const timing = timings[index++];

      if (!timing) return { done: true as const, value: undefined };
      const [receivedAt, mappingMs] = timing;
      now = receivedAt;

      return {
        done: false as const,
        value: {
          get candidates() {
            now = receivedAt + mappingMs;

            return [{ content: { role: "model", parts: [{ text: "A" }] } }];
          },
        },
      };
    };

    const source = {
      [Symbol.asyncIterator]() {
        return this;
      },
      next: pull,
      return: pull,
      throw: pull,
    };

    const client = wrapGoogleGenAI({
      models: { generateContentStream: async (_params: unknown) => source },
    });

    const stream = await client.models.generateContentStream({
      model: "gemini-2.5-flash",
      contents: "Hi",
    });

    expect((await stream.next()).done).toBe(false);
    expect((await stream[method]()).done).toBe(false);
    expect((await stream.return()).done).toBe(true);
    expect(await exportedSpan(spans)).toMatchObject({
      [Symbol.for("telemetry.dev.outputChunkHistogram")]: {
        count: 1,
        sum: 0.14,
        min: 0.14,
        max: 0.14,
      },
    });
  },
);

test("streaming early break ends span with partial aggregate", async () => {
  const spans = setupSpans();

  const chunk1 = {
    candidates: [{ content: { role: "model", parts: [{ text: "first" }] } }],
  };

  const chunk2 = {
    candidates: [{ content: { role: "model", parts: [{ text: "second" }] } }],
  };

  const fake = createFakeFetch(sseResponse([chunk1, chunk2]));
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  });

  for await (const _chunk of stream) break;
  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "first" }] },
  ]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
});

test.each([0, 5_000])(
  "streaming charges each candidate index against the bound (%i extra indices)",
  async (extraIndices) => {
    const seen: string[] = [];

    const spans = setupSpans({
      mask: (value) => {
        seen.push(JSON.stringify(value));

        return value;
      },
    });

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          yield {
            candidates: [
              { index: 0, content: { role: "model", parts: [{ text: "first" }] } },
              { index: 1, content: { role: "model", parts: [{ text: "second" }] } },
            ],
          };

          for (let start = 2; start < 2 + extraIndices; start += 100) {
            yield {
              candidates: Array.from({ length: 100 }, (_, offset) => ({
                index: start + offset,
                content: { role: "model", parts: [{ text: "y" }] },
                finishReason: "SAFETY",
              })),
            };
          }

          yield {
            candidates: [
              { index: 0, content: { role: "model", parts: [] }, finishReason: "STOP" },
              { index: 1, content: { role: "model", parts: [] }, finishReason: "MAX_TOKENS" },
            ],
          };
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "go" }),
    );

    for await (const _chunk of stream) {
    }

    const span = await exportedSpan(spans);
    const finishReasons = span.attributes["gen_ai.response.finish_reasons"] as string[];
    expect(finishReasons.slice(0, 2)).toEqual(["STOP", "MAX_TOKENS"]);

    if (extraIndices === 0) {
      expect(finishReasons).toEqual(["STOP", "MAX_TOKENS"]);
      expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
      expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
        { role: "model", parts: [{ text: "first" }] },
        { role: "model", parts: [{ text: "second" }] },
      ]);

      return;
    }

    expect(finishReasons.length).toBeLessThanOrEqual(1_000);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
    expect(seen.some((value) => value.includes('"first"'))).toBe(false);
  },
);

test("streaming keeps candidates rejected by the index cap out of response attributes", async () => {
  const spans = setupSpans();

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: Array.from({ length: 1_000 }, (_, index) => ({
            index,
            content: { role: "model", parts: [{ text: "x" }] },
          })),
        };

        yield {
          candidates: Array.from({ length: 5_000 }, (_, offset) => ({
            index: 1_000 + offset,
            content: { role: "model", parts: [{ text: "y" }] },
            finishReason: "SAFETY",
            safetyRatings: [{ category: "rejected-rating" }],
            groundingMetadata: { marker: "rejected-grounding" },
            urlContextMetadata: { marker: "rejected-url-context" },
          })),
        };

        // A rejected new index ahead of an admitted one must not hide the admitted metadata.
        yield {
          candidates: [
            {
              index: 9_999,
              content: { role: "model", parts: [{ text: "z" }] },
              safetyRatings: [{ category: "rejected-late-rating" }],
              groundingMetadata: { marker: "rejected-late-grounding" },
              urlContextMetadata: { marker: "rejected-late-url-context" },
            },
            {
              index: 0,
              content: { role: "model", parts: [{ text: "x" }] },
              safetyRatings: [{ category: "accepted-rating" }],
              groundingMetadata: { marker: "accepted-grounding" },
              urlContextMetadata: { marker: "accepted-url-context" },
            },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  const finishReasons = (span.attributes["gen_ai.response.finish_reasons"] ?? []) as string[];
  expect(finishReasons.length).toBeLessThanOrEqual(1_000);
  expect(finishReasons).not.toContain("SAFETY");
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(JSON.stringify(span.attributes)).not.toMatch(/rejected-/);
  expect(jsonAttr(span, "google_genai.response.safety_ratings")).toEqual([
    { candidateIndex: 0, ratings: [{ category: "accepted-rating" }] },
  ]);
  expect(jsonAttr(span, "google_genai.response.grounding_metadata")).toEqual({
    marker: "accepted-grounding",
  });
  expect(jsonAttr(span, "google_genai.response.url_context_metadata")).toEqual({
    marker: "accepted-url-context",
  });
});

// Every content string carries "private" or the answer's "Grounded" so a leak is easy to spot.
const GROUNDING_METADATA = {
  webSearchQueries: ["private query"],
  searchEntryPoint: { renderedContent: "<div>private query</div>" },
  groundingChunks: [
    {
      web: {
        uri: "https://private.example/page",
        title: "private page",
        domain: "private.example",
      },
    },
    {
      retrievedContext: {
        uri: "gs://private/doc.pdf",
        title: "private doc",
        text: "private retrieved text",
        ragChunk: { text: "private rag text", pageSpan: { firstPage: 1, lastPage: 2 } },
      },
    },
  ],
  groundingSupports: [
    {
      segment: { startIndex: 0, endIndex: 15, partIndex: 0, text: "Grounded answer" },
      groundingChunkIndices: [1, 0],
      confidenceScores: [0.9, 0.4],
    },
  ],
  retrievalMetadata: { googleSearchDynamicRetrievalScore: 0.7 },
};

const URL_CONTEXT_METADATA = {
  urlMetadata: [
    {
      retrievedUrl: "https://private.example/url",
      urlRetrievalStatus: "URL_RETRIEVAL_STATUS_SUCCESS",
    },
    { retrievedUrl: "https://private.example/other", urlRetrievalStatus: "private status" },
  ],
};

const SAFETY_RATINGS = [
  {
    category: "HARM_CATEGORY_HARASSMENT",
    probability: "NEGLIGIBLE",
    probabilityScore: 0.1,
    severity: "HARM_SEVERITY_LOW",
    severityScore: 0.2,
    blocked: false,
    overwrittenThreshold: "BLOCK_ONLY_HIGH",
  },
  {
    category: "private category",
    probability: "LOW",
    severity: "private severity",
    note: "private note",
  },
  { category: "HARM_CATEGORY_NOT_YET_DEFINED" },
];

const SAFETY_RATINGS_STRUCTURE = [SAFETY_RATINGS[0], { probability: "LOW" }, SAFETY_RATINGS[2]];

function captureOptions(capture: "off" | "masked" | "on") {
  if (capture === "off") return { captureOutput: false };

  if (capture === "on") return {};

  return {
    mask: (value: unknown) =>
      JSON.parse(JSON.stringify(value).replaceAll("Grounded", "REDACTED")) as unknown,
  };
}

test.each([
  { name: "generateContent with captureOutput off", stream: false, capture: "off" },
  { name: "generateContent with a mask", stream: false, capture: "masked" },
  { name: "generateContent capturing output", stream: false, capture: "on" },
  { name: "generateContentStream with captureOutput off", stream: true, capture: "off" },
  { name: "generateContentStream with a mask", stream: true, capture: "masked" },
  { name: "generateContentStream capturing output", stream: true, capture: "on" },
] as const)(
  "$name keeps grounding content only when output is captured unmasked",
  async ({ stream, capture }) => {
    const spans = setupSpans(captureOptions(capture));

    const metadata = {
      finishReason: "STOP",
      safetyRatings: SAFETY_RATINGS,
      groundingMetadata: GROUNDING_METADATA,
      urlContextMetadata: URL_CONTEXT_METADATA,
    };

    const content = { role: "model", parts: [{ text: "Grounded answer." }] };

    const client = wrapGoogleGenAI({
      models: {
        generateContent: (_params: unknown) => ({ candidates: [{ content, ...metadata }] }),
        async *generateContentStream(_params: unknown) {
          yield { candidates: [{ index: 0, content }] };
          yield { candidates: [{ index: 0, ...metadata }] };
        },
      },
    });

    if (stream) {
      const chunks = await Promise.resolve(
        client.models.generateContentStream({ model: "gemini", contents: "go" }),
      );

      for await (const _chunk of chunks);
    } else {
      client.models.generateContent({ model: "gemini", contents: "go" });
    }

    const span = await exportedSpan(spans);
    const grounding = jsonAttr(span, "google_genai.response.grounding_metadata");
    const urlContext = jsonAttr(span, "google_genai.response.url_context_metadata");
    const safetyRatings = jsonAttr(span, "google_genai.response.safety_ratings");

    if (capture === "on") {
      expect(grounding).toEqual(GROUNDING_METADATA);
      expect(urlContext).toEqual(URL_CONTEXT_METADATA);
      expect(safetyRatings).toEqual([{ candidateIndex: 0, ratings: SAFETY_RATINGS }]);

      return;
    }

    expect(JSON.stringify(span.attributes)).not.toMatch(/private|Grounded/);
    expect(grounding).toEqual({
      groundingChunks: [{ web: {} }, { retrievedContext: {} }],
      groundingSupports: [
        {
          segment: { startIndex: 0, endIndex: 15, partIndex: 0 },
          groundingChunkIndices: [1, 0],
          confidenceScores: [0.9, 0.4],
        },
      ],
      retrievalMetadata: { googleSearchDynamicRetrievalScore: 0.7 },
    });
    expect(urlContext).toEqual({
      urlMetadata: [{ urlRetrievalStatus: "URL_RETRIEVAL_STATUS_SUCCESS" }, {}],
    });
    expect(safetyRatings).toEqual([{ candidateIndex: 0, ratings: SAFETY_RATINGS_STRUCTURE }]);

    if (capture === "masked") {
      expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
        { role: "model", parts: [{ text: "REDACTED answer." }] },
      ]);
    }
  },
);

test.each([
  { name: "generateContent with captureOutput off", stream: false, capture: "off" },
  { name: "generateContent with a mask", stream: false, capture: "masked" },
  { name: "generateContent capturing output", stream: false, capture: "on" },
  { name: "generateContentStream with captureOutput off", stream: true, capture: "off" },
  { name: "generateContentStream with a mask", stream: true, capture: "masked" },
  { name: "generateContentStream capturing output", stream: true, capture: "on" },
] as const)(
  "$name keeps prompt feedback text only when output is captured unmasked",
  async ({ stream, capture }) => {
    const spans = setupSpans(captureOptions(capture));

    const response = {
      promptFeedback: {
        blockReason: "SAFETY",
        blockReasonMessage: "private block message",
        safetyRatings: SAFETY_RATINGS,
      },
    };

    const client = wrapGoogleGenAI({
      models: {
        generateContent: (_params: unknown) => response,
        async *generateContentStream(_params: unknown) {
          yield response;
        },
      },
    });

    if (stream) {
      const chunks = await Promise.resolve(
        client.models.generateContentStream({ model: "gemini", contents: "go" }),
      );

      for await (const _chunk of chunks);
    } else {
      client.models.generateContent({ model: "gemini", contents: "go" });
    }

    const span = await exportedSpan(spans);
    expect(span.attributes["google_genai.response.block_reason"]).toBe("SAFETY");
    expect(span.status.code).toBe(SPAN_STATUS_UNSET);

    if (capture === "on") {
      expect(span.attributes["google_genai.response.block_reason_message"]).toBe(
        "private block message",
      );
      expect(jsonAttr(span, "google_genai.response.prompt_safety_ratings")).toEqual(SAFETY_RATINGS);

      return;
    }

    expect(JSON.stringify(span.attributes)).not.toMatch(/private/);
    expect(span.attributes["google_genai.response.block_reason_message"]).toBeUndefined();
    expect(jsonAttr(span, "google_genai.response.prompt_safety_ratings")).toEqual(
      SAFETY_RATINGS_STRUCTURE,
    );
  },
);

test.each([false, true])(
  "streaming caps retained finish reasons at a fixed length (output budget spent: %s)",
  async (spent) => {
    const spans = setupSpans();

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          yield {
            candidates: [
              {
                index: 0,
                content: { role: "model", parts: [{ text: "x".repeat(spent ? 60_000 : 10) }] },
              },
              { index: 1, content: { role: "model", parts: [{ text: "second" }] } },
            ],
          };

          yield {
            candidates: [
              { index: 0, content: { role: "model", parts: [] }, finishReason: "R".repeat(10_000) },
              { index: 1, content: { role: "model", parts: [] }, finishReason: "STOP" },
            ],
          };
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "go" }),
    );

    for await (const _chunk of stream) {
    }

    const span = await exportedSpan(spans);
    expect(span.attributes["gen_ai.response.finish_reasons"]).toEqual(["R".repeat(128), "STOP"]);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(spent ? true : undefined);
  },
);

test("streaming takes finish reasons from per-index state when a chunk repeats an index", async () => {
  const spans = setupSpans();

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: [
            { index: 0, finishReason: "R".repeat(10_000) },
            { index: 0, finishReason: "STOP" },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.response.finish_reasons"]).toEqual(["STOP"]);
});

test("masked streaming early break withholds partial output", async () => {
  const seen: string[] = [];

  const spans = setupSpans({
    mask: (value) => {
      seen.push(JSON.stringify(value));

      return value;
    },
  });

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield { candidates: [{ content: { role: "model", parts: [{ text: "first" }] } }] };
        yield { candidates: [{ content: { role: "model", parts: [{ text: "second" }] } }] };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) break;
  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(seen.some((value) => value.includes("first"))).toBe(false);
});

test.each([0, 100, 1024 * 1024])(
  "streaming past the fixed bound is flagged and withheld from a mask (maxAttributeLength %i)",
  async (maxAttributeLength) => {
    const seen: string[] = [];

    const spans = setupSpans({
      maxAttributeLength,
      mask: (value) => {
        seen.push(JSON.stringify(value));

        return value;
      },
    });

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          for (let index = 0; index < 1_100; index += 1) {
            yield {
              candidates: [{ content: { role: "model", parts: [{ text: "x".repeat(100) }] } }],
            };
          }

          yield { candidates: [{ content: { role: "model", parts: [] }, finishReason: "STOP" }] };
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "go" }),
    );

    for await (const _chunk of stream) {
    }

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
    expect(seen.some((value) => value.includes("x".repeat(100)))).toBe(false);
  },
);

test.each([
  [1_000, false, "東".repeat(400)],
  [1_000, true, "[redacted]"],
  [0, false, undefined],
] as const)(
  "maxAttributeLength %i cuts the exported stream output after the mask, not retention (redact %s)",
  async (maxAttributeLength, redact, expected) => {
    const spans = setupSpans({
      maxAttributeLength,
      mask: (value, context) =>
        redact && context.key === "gen_ai.output.messages"
          ? [{ role: "model", parts: [{ text: "[redacted]" }] }]
          : value,
    });

    const text = redact ? "x".repeat(5_000) : "東".repeat(400);

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          yield { candidates: [{ content: { role: "model", parts: [{ text }] } }] };
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "go" }),
    );

    for await (const _chunk of stream) {
    }

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();

    if (expected === undefined) {
      expect(span.attributes["gen_ai.output.messages"] ?? "").toBe("");
    } else {
      const output = jsonAttr<Array<{ parts?: Array<{ text?: string }> }>>(
        span,
        "gen_ai.output.messages",
      );

      expect(output[0]?.parts?.[0]?.text).toBe(expected);
    }
  },
);

test.each([false, true])(
  "masked streaming AFC withholds history holding incomplete model output (authoritative history %s)",
  async (authoritative) => {
    const seen: string[] = [];

    const spans = setupSpans({
      mask: (value) => {
        seen.push(JSON.stringify(value));

        return value;
      },
    });

    const history = [
      { role: "user", parts: [{ text: "go" }] },
      { role: "model", parts: [{ functionCall: { name: "lookup", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }] },
    ];

    const client = wrapGoogleGenAI({
      models: {
        async *generateContentStream(_params: unknown) {
          yield { candidates: [{ content: { role: "model", parts: [{ text: "kept-prefix" }] } }] };
          yield {
            candidates: [{ content: { role: "model", parts: [{ text: "x".repeat(60_000) }] } }],
          };
          yield {
            candidates: [
              {
                content: {
                  role: "user",
                  parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
                },
              },
            ],
          };

          const finalChunk: FakeStreamChunk = {
            candidates: [
              {
                content: { role: "model", parts: [{ text: "final answer" }] },
                finishReason: "STOP",
              },
            ],
          };

          if (authoritative) finalChunk.automaticFunctionCallingHistory = history;

          yield finalChunk;
        },
      },
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({ model: "gemini", contents: "go" }),
    );

    for await (const _chunk of stream) {
    }

    const span = await exportedSpan(spans);
    expect(seen.some((value) => value.includes("kept-prefix"))).toBe(false);
    expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
      { role: "model", parts: [{ text: "final answer" }] },
    ]);

    if (authoritative) {
      expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(history);
      expect(span.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
    } else {
      expect(String(span.attributes["gen_ai.input.messages"] ?? "")).not.toContain("kept-prefix");
      expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    }
  },
);

test("masked streaming AFC flags a cut function response and keeps it from the mask", async () => {
  const seen: string[] = [];

  const spans = setupSpans({
    mask: (value) => {
      seen.push(JSON.stringify(value));

      return value;
    },
  });

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          candidates: [
            {
              content: {
                role: "user",
                parts: [
                  {
                    functionResponse: {
                      name: "lookup",
                      response: { body: `fr-start${OVER_RECORD}` },
                    },
                  },
                ],
              },
            },
          ],
        };
        yield {
          candidates: [
            { content: { role: "model", parts: [{ text: "final answer" }] }, finishReason: "STOP" },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(seen.some((value) => value.includes("fr-start"))).toBe(false);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "final answer" }] },
  ]);
});

test("masked streaming AFC keeps a complete model turn when a later cut function response is dropped", async () => {
  const seen: string[] = [];

  const spans = setupSpans({
    mask: (value) => {
      seen.push(JSON.stringify(value));

      return value;
    },
  });

  const turn = `complete-turn${"t".repeat(30_000)}`;

  const client = wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield { candidates: [{ content: { role: "model", parts: [{ text: turn }] } }] };
        yield {
          candidates: [
            {
              content: {
                role: "user",
                parts: [
                  {
                    functionResponse: {
                      name: "lookup",
                      // The bound drops body and keeps keep, but the cut response then no longer
                      // fits next to the model turn and is left out of the history whole.
                      response: { body: OVER_RECORD, keep: NEAR_RECORD },
                    },
                  },
                ],
              },
            },
          ],
        };
        yield {
          candidates: [
            { content: { role: "model", parts: [{ text: "final answer" }] }, finishReason: "STOP" },
          ],
        };
      },
    },
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({ model: "gemini", contents: "go" }),
  );

  for await (const _chunk of stream) {
  }

  const span = await exportedSpan(spans);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(seen.some((value) => value.includes("complete-turn"))).toBe(true);
  expect(String(span.attributes["gen_ai.input.messages"])).toContain("complete-turn");
});

test("streaming return before first chunk ends span", async () => {
  const spans = setupSpans();
  let returned = false;

  const source = {
    [Symbol.asyncIterator]() {
      return {
        async next() {
          return {
            done: false as const,
            value: { candidates: [{ content: { role: "model", parts: [{ text: "never" }] } }] },
          };
        },
        async return() {
          returned = true;

          return { done: true as const, value: undefined };
        },
      };
    },
  };

  const client = wrapGoogleGenAI({
    models: {
      generateContentStream(_params: any) {
        return source;
      },
    },
  });

  const stream = await (client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  }) as any);

  await stream.return(undefined);
  expect(returned).toBe(true);
  const span = await exportedSpan(spans);
  expect(span.name).toBe("chat gemini-2.5-flash");
  expect(span.status.code).toBe(SPAN_STATUS_UNSET);
});

test("streaming return forwards the source iterator result", async () => {
  const spans = setupSpans();

  const returnChunk = {
    candidates: [
      {
        content: { role: "model", parts: [{ text: "cleanup" }] },
        finishReason: "STOP",
      },
    ],
    usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 2, totalTokenCount: 3 },
  };

  const source = {
    [Symbol.asyncIterator]() {
      let done = false;

      return {
        async next() {
          if (done) return { done: true as const, value: undefined };
          done = true;

          return {
            done: false as const,
            value: {
              candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
              usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 4, totalTokenCount: 7 },
            },
          };
        },
        async return(_value?: any) {
          return { done: false as const, value: returnChunk };
        },
      };
    },
  };

  const client = wrapGoogleGenAI({
    models: {
      generateContentStream(_params: any) {
        return source;
      },
    },
  });

  const stream = await (client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  }) as any);

  await expect(stream.return("stop")).resolves.toEqual({ done: false, value: returnChunk });
  await finishedSpans(spans, 0);
  await expect(stream.next()).resolves.toMatchObject({ done: false });
  await expect(stream.next()).resolves.toEqual({ done: true, value: undefined });
  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "cleanupdone" }] },
  ]);
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(3);
  expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(4);
  expect(span.attributes["gen_ai.usage.total_tokens"]).toBe(7);
});

test("streaming next forwards values to the source iterator", async () => {
  const spans = setupSpans();
  const seen: object[] = [];

  const source = {
    [Symbol.asyncIterator]() {
      return {
        async next(value?: any) {
          seen.push(value);

          return {
            done: false as const,
            value: {
              candidates: [{ content: { role: "model", parts: [{ text: String(value) }] } }],
            },
          };
        },
        async return() {
          return { done: true as const, value: undefined };
        },
      };
    },
  };

  const client = wrapGoogleGenAI({
    models: {
      generateContentStream(_params: any) {
        return source;
      },
    },
  });

  const stream = await (client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  }) as any);

  await expect(stream.next("resume")).resolves.toMatchObject({ done: false });
  await stream.return(undefined);
  expect(seen).toEqual(["resume"]);
  const span = await exportedSpan(spans);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "resume" }] },
  ]);
});

test("streaming return failure records a non-Error rejection", async () => {
  const spans = setupSpans();
  const cleanupFailure = "cleanup failed";

  const source = {
    [Symbol.asyncIterator]() {
      return {
        async next() {
          return { done: false as const, value: { candidates: [] } };
        },
        async return() {
          throw cleanupFailure;
        },
      };
    },
  };

  const client = wrapGoogleGenAI({
    models: {
      generateContentStream<T>(_params: T) {
        return Promise.resolve(source);
      },
    },
  });

  const stream = await client.models.generateContentStream({
    model: "gemini-2.5-flash",
    contents: "Stream",
  });

  const iterator = stream[Symbol.asyncIterator]();

  if (!iterator.return) throw new Error("stream iterator does not support return");

  await expect(iterator.return()).rejects.toBe(cleanupFailure);
  const span = await exportedSpan(spans);
  expect(span.status.code).toBe(SPAN_STATUS_ERROR);
  expect(span.attributes["error.type"]).toBe("Error");
  const exception = span.events.find((event) => event.name === "exception");
  expect(exception?.attributes?.["exception.message"]).toBe(cleanupFailure);
});

test("API error 400 rethrows ApiError and records error span", async () => {
  const spans = setupSpans();
  const fake = createFakeFetch(jsonErrorResponse(400, "bad request"));
  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();
  await expect(
    client.models.generateContent({ model: "gemini-2.5-flash", contents: "fail" }),
  ).rejects.toMatchObject({ name: "ApiError", status: 400 });
  const span = await exportedSpan(spans);
  expect(span.status.code).toBe(SPAN_STATUS_ERROR);
  // ApiError names no cause, so the HTTP status stands in for it.
  expect(span.attributes["error.type"]).toBe("400");
});

test("non-Error unary failures end spans and preserve the thrown values", async () => {
  const spans = setupSpans();
  const rejected = "unary rejected";

  const rejecting = wrapGoogleGenAI({
    models: {
      generateContent<T>(_params: T) {
        return Promise.reject(rejected);
      },
    },
  });

  await expect(
    rejecting.models.generateContent({ model: "gemini-2.5-flash", contents: "fail" }),
  ).rejects.toBe(rejected);

  const thrown = { message: "unary threw" };

  const throwing = wrapGoogleGenAI({
    models: {
      generateContent<T>(_params: T) {
        throw thrown;
      },
    },
  });

  let caught = false;

  try {
    throwing.models.generateContent({ model: "gemini-2.5-flash", contents: "fail" });
  } catch (error) {
    caught = true;
    expect(error).toBe(thrown);
  }

  expect(caught).toBe(true);

  const finished = await finishedSpans(spans, 2);
  expect(finished.every((span) => span.status.code === SPAN_STATUS_ERROR)).toBe(true);
  expect(
    finished.map(
      (span) =>
        span.events.find((event) => event.name === "exception")?.attributes?.["exception.message"],
    ),
  ).toEqual(["unary rejected", "[object Object]"]);
});

test("non-Error stream setup failures end spans and preserve the thrown values", async () => {
  const spans = setupSpans();
  const rejected = "stream setup rejected";

  const rejecting = wrapGoogleGenAI({
    models: {
      generateContentStream<T>(_params: T) {
        return Promise.reject(rejected);
      },
    },
  });

  await expect(
    rejecting.models.generateContentStream({ model: "gemini-2.5-flash", contents: "fail" }),
  ).rejects.toBe(rejected);

  const thrown = { message: "stream setup threw" };

  const throwing = wrapGoogleGenAI({
    models: {
      generateContentStream<T>(_params: T) {
        throw thrown;
      },
    },
  });

  let caught = false;

  try {
    throwing.models.generateContentStream({ model: "gemini-2.5-flash", contents: "fail" });
  } catch (error) {
    caught = true;
    expect(error).toBe(thrown);
  }

  expect(caught).toBe(true);

  const finished = await finishedSpans(spans, 2);
  expect(finished.every((span) => span.status.code === SPAN_STATUS_ERROR)).toBe(true);
  expect(
    finished.map(
      (span) =>
        span.events.find((event) => event.name === "exception")?.attributes?.["exception.message"],
    ),
  ).toEqual(["stream setup rejected", "[object Object]"]);
});

test("embedContent maps embedding span fields without output", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      embeddings: [
        { values: [0.1, 0.2, 0.3], statistics: { tokenCount: 5 } },
        { values: [0.4, 0.5, 0.6], statistics: { tokenCount: 7 } },
      ],
      metadata: { billableCharacterCount: 42 },
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = clientWith();
  await client.models.embedContent({
    model: "gemini-embedding-001",
    contents: ["one", "two"],
    config: { taskType: "RETRIEVAL_DOCUMENT", outputDimensionality: 3 },
  });
  const span = await exportedSpan(spans);
  expect(span.name).toBe("embeddings gemini-embedding-001");
  expect(span.attributes["gen_ai.operation.name"]).toBe("embeddings");
  expect(span.attributes["google_genai.response.embedding_count"]).toBe(2);
  expect(span.attributes["google_genai.response.embedding_dimensions"]).toBe(3);
  expect(span.attributes["google_genai.request.task_type"]).toBe("RETRIEVAL_DOCUMENT");
  expect(span.attributes["google_genai.request.output_dimensionality"]).toBe(3);
  expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(12);
  expect(span.attributes["google_genai.usage.billable_characters"]).toBe(42);
  expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
});

test("chats sendMessage emits span input with history for wrap-before-create and create-before-wrap", async () => {
  const responseBody = {
    candidates: [
      {
        content: { role: "model", parts: [{ text: "Hi back" }] },
        finishReason: "STOP",
      },
    ],
  };

  const history = [{ role: "user", parts: [{ text: "Hi" }] }];
  const spans = setupSpans();
  const fakeBefore = createFakeFetch(jsonResponse(responseBody), jsonResponse(responseBody));
  vi.stubGlobal("fetch", fakeBefore.fetch);
  const wrappedFirst = clientWith();

  const chatBefore = wrappedFirst.chats.create({
    model: "gemini-2.5-flash",
    history,
  });

  await chatBefore.sendMessage({ message: "Again" });
  const spanBefore = (await finishedSpans(spans, 1))[0]!;
  expect(messagesAttr(spanBefore, "gen_ai.input.messages")).toEqual([
    ...history,
    { role: "user", parts: [{ text: "Again" }] },
  ]);
  await shutdown();

  const spansAfter = setupSpans();
  const fakeAfter = createFakeFetch(jsonResponse(responseBody));
  vi.stubGlobal("fetch", fakeAfter.fetch);
  const raw = new GoogleGenAI({ apiKey: "test" });
  const chatAfter = raw.chats.create({ model: "gemini-2.5-flash", history });
  wrapGoogleGenAI(raw);
  await chatAfter.sendMessage({ message: "Later" });
  const spanAfter = (await finishedSpans(spansAfter, 1))[0]!;
  expect(messagesAttr(spanAfter, "gen_ai.input.messages")).toEqual([
    ...history,
    { role: "user", parts: [{ text: "Later" }] },
  ]);
});

test("vertex clients report gcp.vertex_ai provider", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = wrapGoogleGenAI(new GoogleGenAI({ vertexai: true, apiKey: "test" }));
  await client.models.generateContent({ model: "gemini-2.5-flash", contents: "hi" });
  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.provider.name"]).toBe("gcp.vertex_ai");
});

test("double wrapGoogleGenAI emits one span per call", async () => {
  const spans = setupSpans();

  const fake = createFakeFetch(
    jsonResponse({
      candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
    }),
    jsonResponse({
      candidates: [{ content: { role: "model", parts: [{ text: "ok2" }] }, finishReason: "STOP" }],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const once = wrapGoogleGenAI(new GoogleGenAI({ apiKey: "test" }));
  const twice = wrapGoogleGenAI(once);
  await twice.models.generateContent({ model: "gemini-2.5-flash", contents: "one" });
  await twice.models.generateContent({ model: "gemini-2.5-flash", contents: "two" });
  expect((await finishedSpans(spans, 2)).length).toBe(2);
});

test.each<{ operation: string; reported: string; flagged: boolean }>([
  { operation: "generate", reported: "response broke", flagged: true },
  // Two candidates cannot be read and are left out of the output; the call reports once.
  { operation: "generate-candidates", reported: "candidate broke", flagged: true },
  // An AFC turn and the response fail to map, and the call reports once.
  { operation: "generate-afc", reported: "afc usage broke", flagged: true },
  // Only the usage of an AFC turn is lost, so the output is whole.
  { operation: "afc-turn-usage", reported: "afc usage broke", flagged: false },
  { operation: "embed", reported: "response broke", flagged: true },
  { operation: "video-done", reported: "response broke", flagged: true },
  // A polled operation ends on its own span.
  { operation: "video-polled", reported: "response broke", flagged: true },
])(
  "a $operation call fails open when telemetry mapping throws, reports it, and flags lost output",
  async ({ operation, reported, flagged }) => {
    const errors: Error[] = [];
    const spans = setupSpans({ onError: (cause) => errors.push(cause) });

    const turn = Object.defineProperty(
      { candidates: [{ content: { role: "model", parts: [{ functionCall: { name: "f" } }] } }] },
      "usageMetadata",
      throwingGetter("afc usage broke"),
    );

    const answer = {
      candidates: [{ content: { role: "model", parts: [{ text: "Sunny." }] } }],
      usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 3 },
    };

    const submitted = { name: "operations/video", done: false };

    const response = {
      generate: { text: "ok" },
      "generate-candidates": {
        candidates: [
          Object.defineProperty({}, "content", throwingGetter("candidate broke")),
          { content: { role: "model", parts: [{ text: "Sunny." }] } },
          Object.defineProperty({}, "content", throwingGetter("second candidate broke")),
        ],
      },
      "generate-afc": answer,
      "afc-turn-usage": answer,
      embed: {},
      "video-done": { name: submitted.name, done: true },
      "video-polled": { name: submitted.name, done: true },
    }[operation]!;

    const broken = {
      generate: "candidates",
      "generate-afc": "candidates",
      embed: "embeddings",
      "video-done": "response",
      "video-polled": "response",
    }[operation];

    if (broken) Object.defineProperty(response, broken, throwingGetter("response broke"));
    const turns = [turn, response];

    const client = wrapGoogleGenAI({
      models: {
        generateContentInternal: (_params: unknown) => turns.shift(),
        generateContent(
          this: { generateContentInternal: (params: unknown) => unknown },
          params: unknown,
        ) {
          if (operation.startsWith("generate") && operation !== "generate-afc") return response;
          this.generateContentInternal(params);

          return this.generateContentInternal(params);
        },
        embedContent: (_params: unknown) => response,
        generateVideos: (_params: unknown) => (operation === "video-polled" ? submitted : response),
      },
      operations: { get: (_params: unknown) => response },
    });

    let result: unknown;

    if (operation === "embed") result = client.models.embedContent({ model: "gemini-embedding" });
    else if (operation.startsWith("video")) {
      result = client.models.generateVideos({ model: "veo" });

      if (operation === "video-polled") result = client.operations.get({ operation: submitted });
    } else {
      const params = { model: "gemini-2.5-flash", contents: "Weather?" };

      // The request mapping fails as well and falls back to the model name; it is not reported,
      // since no span has started yet.
      if (operation === "generate")
        Object.defineProperty(params, "config", throwingGetter("request broke"));
      else Object.assign(params, { config: { tools: [{ callTool: async () => [] }] } });
      result = client.models.generateContent(params);
    }

    expect(result).toBe(response);
    const exported = await finishedSpans(spans, operation === "video-polled" ? 2 : 1);
    const span = exported.at(-1)!;
    expect(errors.map((cause) => cause.message)).toEqual([reported]);
    expect(span.status.code).toBe(SPAN_STATUS_UNSET);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(flagged ? true : undefined);

    if (operation === "generate") expect(span.name).toBe("chat gemini-2.5-flash");

    if (operation === "generate-candidates")
      expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
        { role: "model", parts: [{ text: "Sunny." }] },
      ]);
    else if (operation === "afc-turn-usage") {
      expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
        { role: "model", parts: [{ text: "Sunny." }] },
      ]);
      // The turn's usage is lost, so the call's usage is undercounted.
      expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(4);
    } else expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();

    if (operation === "video-polled")
      expect(exported[0]!.attributes["telemetry.dev.capture.truncated"]).toBeUndefined();
  },
);

test("wrapped calls fail open when telemetry is not initialized", async () => {
  const fake = createFakeFetch(
    jsonResponse({
      candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
    }),
  );

  vi.stubGlobal("fetch", fake.fetch);
  const client = wrapGoogleGenAI(new GoogleGenAI({ apiKey: "test" }));

  const response = await client.models.generateContent({
    model: "gemini-2.5-flash",
    contents: "hi",
  });

  expect(response.text).toBe("ok");
});

test("usage modality details map text, image, and audio tokens and ignore other modalities", async () => {
  const spans = setupSpans();

  const client = wrapGoogleGenAI({
    models: {
      generateContent(_params: unknown) {
        return {
          usageMetadata: {
            promptTokensDetails: [
              { modality: "TEXT", tokenCount: 2 },
              { modality: "IMAGE", tokenCount: 3 },
              { modality: "VIDEO", tokenCount: 99 },
            ],
            candidatesTokensDetails: [{ modality: "AUDIO", tokenCount: 4 }],
            cacheTokensDetails: [
              { modality: "TEXT", tokenCount: 5 },
              { modality: "IMAGE", tokenCount: 6 },
              { modality: "AUDIO", tokenCount: 7 },
            ],
          },
        };
      },
    },
  });

  client.models.generateContent({ model: "gemini", contents: "hello" });
  const span = await exportedSpan(spans);
  expect(span.attributes["gen_ai.usage.text.input_tokens"]).toBe(2);
  expect(span.attributes["gen_ai.usage.image.input_tokens"]).toBe(3);
  expect(span.attributes["gen_ai.usage.audio.output_tokens"]).toBe(4);
  expect(span.attributes["gen_ai.usage.text.cache_read.input_tokens"]).toBe(5);
  expect(span.attributes["gen_ai.usage.image.cache_read.input_tokens"]).toBe(6);
  expect(span.attributes["gen_ai.usage.audio.cache_read.input_tokens"]).toBe(7);
});

test.each(["generateImages", "editImage", "upscaleImage"] as const)(
  "%s creates image generation spans without binary payloads",
  async (method) => {
    const spans = setupSpans();
    const binary = "base64-secret-image";

    const client = wrapGoogleGenAI({
      vertexai: true,
      models: {
        [method](_params: unknown) {
          return {
            generatedImages: [{ image: { imageBytes: binary, gcsUri: "gs://bucket/output.png" } }],
          };
        },
      },
    });

    client.models[method]({
      model: "imagen-3",
      prompt: "a lighthouse",
      image: { imageBytes: binary, mimeType: "image/png" },
      referenceImages: [{ referenceImage: { imageBytes: binary } }],
      upscaleFactor: "x2",
      config: { numberOfImages: 1, outputGcsUri: "gs://bucket", httpOptions: { headers: {} } },
    });
    const span = await exportedSpan(spans);
    expect(span.attributes["gen_ai.operation.name"]).toBe("generate_content");
    expect(span.attributes["gen_ai.output.type"]).toBe("image");
    expect(span.attributes["gen_ai.provider.name"]).toBe("gcp.vertex_ai");
    expect(span.attributes["google_genai.response.image_count"]).toBe(1);
    expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
      { type: "image", uri: "gs://bucket/output.png" },
    ]);
    expect(JSON.stringify(span.attributes)).not.toContain(binary);
  },
);

test.each([
  { captureInput: false, captureOutput: false, expected: undefined },
  {
    mask: (_value: unknown, context: { key: string }) => `redacted:${context.key}`,
    expected: "redacted",
  },
])("media content obeys capture privacy controls %#", async (options) => {
  const spans = setupSpans(options);

  const client = wrapGoogleGenAI({
    models: {
      generateImages(_params: unknown) {
        return { generatedImages: [{ image: { gcsUri: "gs://secret/output.png" } }] };
      },
    },
  });

  client.models.generateImages({
    model: "imagen-3",
    prompt: "secret prompt",
    image: { gcsUri: "gs://secret/input.png", mimeType: "image/png" },
    config: {
      negativePrompt: "secret negative prompt",
      outputGcsUri: "gs://secret/output-prefix",
      pubsubTopic: "projects/secret/topics/private",
    },
  });

  const span = await exportedSpan(spans);
  const serialized = JSON.stringify(span.attributes);

  expect(serialized).not.toContain("secret prompt");
  expect(serialized).not.toContain("gs://secret");
  expect(serialized).not.toContain("projects/secret");
  expect(span.attributes["google_genai.response.image_count"]).toBe(1);

  if (options.expected) {
    expect(span.attributes["gen_ai.input.messages"]).toContain(options.expected);
    expect(span.attributes["gen_ai.output.messages"]).toContain(options.expected);
  } else {
    expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
    expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
  }
});

test("generateVideos traces submit and tracked polling idempotently", async () => {
  const spans = setupSpans();
  const operation = { name: "operations/video-1", done: false };

  const models = {
    generateVideos(_params: unknown) {
      return Promise.resolve(operation);
    },
  };

  const operations = {
    get(_params: unknown) {
      return Promise.resolve({
        name: operation.name,
        done: true,
        response: { generatedVideos: [{ video: { uri: "gs://bucket/video.mp4" } }] },
      });
    },
  };

  const client = { models, operations };

  expect(wrapGoogleGenAI(client)).toBe(client);
  expect(wrapGoogleGenAI(client)).toBe(client);
  const submitted = await client.models.generateVideos({ model: "veo", prompt: "ocean" });
  const completed = await client.operations.get({ operation: submitted });
  expect(completed.done).toBe(true);
  const exported = await finishedSpans(spans, 2);
  expect(exported[0]!.attributes["gen_ai.response.id"]).toBe(operation.name);
  expect(messagesAttr(exported[1]!, "gen_ai.output.messages")).toEqual([
    { type: "video", uri: "gs://bucket/video.mp4" },
  ]);
  expect(
    Object.keys(exported[1]!.attributes).filter((key) =>
      String(exported[1]!.attributes[key]).includes("gs://bucket/video.mp4"),
    ),
  ).toEqual(["gen_ai.output.messages"]);
  expect(exported.every((span) => span.attributes["gen_ai.output.type"] === "video")).toBe(true);
});

test("a failed video operation records its google.rpc code name as error.type", async () => {
  const spans = setupSpans();
  const operation = { name: "operations/video-quota", done: false };
  const client = {
    models: { generateVideos: (_params: unknown) => Promise.resolve(operation) },
    operations: {
      get: (_params: unknown) =>
        Promise.resolve({ name: operation.name, done: true, error: { code: 8, message: "quota" } }),
    },
  };

  wrapGoogleGenAI(client);
  const submitted = await client.models.generateVideos({ model: "veo", prompt: "ocean" });
  await client.operations.get({ operation: submitted });

  const span = (await finishedSpans(spans, 2))[1]!;
  const exception = span.events.find((event) => event.name === "exception");
  expect(span.status.code).toBe(SPAN_STATUS_ERROR);
  expect(span.attributes["error.type"]).toBe("RESOURCE_EXHAUSTED");
  expect(exception?.attributes?.["exception.message"]).toBe("quota");
});

test("video operation tracking is identity-only and client-local", async () => {
  const spans = setupSpans();
  const operationName = "operations/shared";

  const makeClient = () => ({
    models: {
      generateVideos(_params?: unknown) {
        return { name: operationName, done: false };
      },
    },
    operations: {
      get(_params: unknown) {
        return { name: operationName, done: true };
      },
    },
  });

  const first = wrapGoogleGenAI(makeClient());
  const second = wrapGoogleGenAI(makeClient());

  const submitted = first.models.generateVideos();
  second.operations.get({ operation: { name: operationName } });
  first.operations.get({ operation: submitted });
  first.operations.get({ operation: { name: operationName } });

  const exported = await finishedSpans(spans, 2);
  expect(exported.map((span) => span.name)).toEqual([
    "generate_content unknown",
    "generate_content video operation",
  ]);
});

test.each(["get", "getVideosOperation"] as const)(
  "operations.%s tracks each successful non-terminal response for the next poll",
  async (method) => {
    const spans = setupSpans();
    const submitted = { name: "operations/video-chain", done: false };
    const pending = { name: submitted.name, done: false };
    const completed = { name: submitted.name, done: true };

    const operationMethods = {
      [method]({ operation }: { operation: object }) {
        return operation === submitted ? pending : completed;
      },
    };

    const client = wrapGoogleGenAI({
      models: { generateVideos: () => submitted },
      operations: operationMethods,
    });

    client.models.generateVideos();
    expect(client.operations[method]({ operation: submitted })).toBe(pending);
    expect(client.operations[method]({ operation: pending })).toBe(completed);
    client.operations[method]({ operation: { name: submitted.name } });

    const exported = await finishedSpans(spans, 3);
    expect(exported.map((span) => span.name)).toEqual([
      "generate_content unknown",
      "generate_content video operation",
      "generate_content video operation",
    ]);
  },
);

test.each(["get", "getVideosOperation"] as const)(
  "operations.%s tracks a non-terminal response when telemetry mapping fails",
  async (method) => {
    const spans = setupSpans();
    const submitted = { name: "operations/video-mapping-failure", done: false };

    const pending = Object.defineProperty({ name: submitted.name, done: false }, "response", {
      get() {
        throw new Error("telemetry response getter");
      },
    });

    const completed = { name: submitted.name, done: true };

    const client = wrapGoogleGenAI({
      models: { generateVideos: () => submitted },
      operations: {
        [method]({ operation }: { operation: object }) {
          return operation === submitted ? pending : completed;
        },
      },
    });

    client.models.generateVideos();
    expect(client.operations[method]({ operation: submitted })).toBe(pending);
    expect(client.operations[method]({ operation: pending })).toBe(completed);

    const exported = await finishedSpans(spans, 3);
    expect(exported.map((span) => span.name)).toEqual([
      "generate_content unknown",
      "generate_content video operation",
      "generate_content video operation",
    ]);
  },
);

test("content telemetry strips binary media from unary, streaming, embedding, and AFC history", async () => {
  const spans = setupSpans();
  const binary = "binary-secret";

  const content = {
    role: "model",
    parts: [
      { text: "kept" },
      { inlineData: { mimeType: "image/png", data: binary, displayName: "preview" } },
      { inline_data: { mime_type: "image/jpeg", data: binary, display_name: "snake preview" } },
      { image: { imageBytes: binary, mimeType: "image/png" } },
      { video: { videoBytes: binary, uri: "gs://bucket/video.mp4" } },
      {
        functionResponse: {
          name: "lookup",
          response: {
            data: "useful result",
            mimeType: "application/json",
            inlineData: { data: "nested tool result", mimeType: "application/json" },
            image: { imageBytes: "nested image result" },
            video: { videoBytes: "nested video result" },
          },
        },
      },
    ],
  };

  const unary = wrapGoogleGenAI({
    models: {
      generateContent(_params: unknown) {
        return {
          candidates: [{ content }],
          automaticFunctionCallingHistory: [{ role: "user", parts: content.parts }],
        };
      },
      embedContent(_params: unknown) {
        return { embeddings: [] };
      },
    },
  });

  const streaming = wrapGoogleGenAI({
    models: {
      async generateContentStream(_params: unknown) {
        return (async function* () {
          yield {
            candidates: [{ content }],
            automaticFunctionCallingHistory: [{ role: "user", parts: content.parts }],
          };
        })();
      },
    },
  });

  unary.models.generateContent({
    contents: [{ role: "user", parts: content.parts }],
    config: {
      systemInstruction: {
        parts: [
          { text: "system kept" },
          { inlineData: { mimeType: "image/png", data: binary, displayName: "system preview" } },
        ],
      },
    },
  });

  const stream = await streaming.models.generateContentStream({
    contents: content,
  });

  for await (const _chunk of stream) {
  }

  unary.models.embedContent({ contents: [content] });

  const exported = await finishedSpans(spans, 3);

  for (const span of exported) {
    const serialized = JSON.stringify(span.attributes);
    expect(serialized).not.toContain(binary);
    expect(serialized).toContain("kept");
    expect(serialized).toContain("preview");
    expect(serialized).toContain("snake preview");
    expect(serialized).toContain("gs://bucket/video.mp4");
    expect(serialized).toContain("useful result");
    expect(serialized).toContain("application/json");
    expect(serialized).toContain("nested tool result");
    expect(serialized).toContain("nested image result");
    expect(serialized).toContain("nested video result");
  }

  const unarySerialized = JSON.stringify(exported[0]!.attributes);
  expect(unarySerialized).toContain("system kept");
  expect(unarySerialized).toContain("system preview");
});

test.each(["get", "getVideosOperation"] as const)(
  "operations.%s preserves throwing getters and successful responses",
  async (method) => {
    const spans = setupSpans();
    const operation = { name: "operations/getters", done: false };

    const response = Object.defineProperty({ name: operation.name }, "done", {
      enumerable: true,
      get() {
        throw new Error("response getter");
      },
    });

    let calls = 0;

    const client = wrapGoogleGenAI({
      models: { generateVideos: (_params: unknown) => operation },
      operations: {
        [method](_params: unknown) {
          calls += 1;

          return Promise.resolve(response);
        },
      },
    });

    client.models.generateVideos({ model: "veo" });

    const request = Object.defineProperty({}, "operation", {
      get() {
        throw new Error("request getter");
      },
    });

    await expect(client.operations[method](request)).resolves.toBe(response);
    await expect(client.operations[method]({ operation })).resolves.toBe(response);
    expect(calls).toBe(2);
    await finishedSpans(spans, 2);
  },
);

test("capture traversal stops at the depth limit and at cycles, strips binary data, keeps every part, and preserves provider outcomes", async () => {
  const spans = setupSpans();
  const shared = { text: "shared" };

  interface CaptureFixture {
    role?: string;
    parts?: Array<{ text: string }>;
    inlineData?: { mimeType: string; data: string };
    self?: CaptureFixture;
    next?: CaptureFixture;
  }

  const contents: CaptureFixture = {
    role: "user",
    parts: Array.from({ length: 2_000 }, () => shared),
    inlineData: { mimeType: "image/png", data: "SECRET_BINARY" },
  };

  contents.self = contents;
  let deep = contents;

  for (let index = 0; index < 100; index += 1) {
    const next: CaptureFixture = {};
    deep.next = next;
    deep = next;
  }

  const response = {
    candidates: [{ content: { role: "model", parts: contents.parts } }],
  };

  const generateContent = vi.fn((_params: unknown) => response);
  const client = wrapGoogleGenAI({ models: { generateContent } });

  expect(client.models.generateContent({ model: "gemini", contents })).toBe(response);
  expect(generateContent).toHaveBeenCalledOnce();
  const span = await exportedSpan(spans);
  // contents is at depth 0, so the 31 objects of the chain above depth 32 are kept, the last
  // empty; the reference back to contents is a cycle and is left out.
  let chain: CaptureFixture = {};

  for (let depth = 31; depth > 1; depth -= 1) chain = { next: chain };

  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(String(span.attributes["gen_ai.input.messages"])).not.toContain("SECRET_BINARY");
  // Every one of the 2,000 parts is kept: there is no item limit.
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual([
    {
      role: "user",
      parts: contents.parts,
      inlineData: { mimeType: "image/png" },
      next: chain,
    },
  ]);
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: contents.parts },
  ]);
});

const CUT_CAPTURE_SECRET = `SECRET${OVER_RECORD}`;

function maskSpy() {
  const keys: string[] = [];

  return {
    keys,
    mask: (value: unknown, context: { key: string }) => {
      keys.push(context.key);

      return value;
    },
  };
}

test.each([true, false])(
  "generateContent withholds request and response captures cut to the retention bound from a mask (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const response = {
      candidates: [
        {
          content: { role: "model", parts: [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }] },
          finishReason: "STOP",
        },
      ],
    };

    const client = wrapGoogleGenAI({ models: { generateContent: (_params: unknown) => response } });

    client.models.generateContent({
      model: "gemini",
      contents: [{ role: "user", parts: [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }] }],
      config: { systemInstruction: "complete system instruction" },
    });

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(span.attributes["gen_ai.system_instructions"]).toContain("complete system instruction");

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.input.messages");
      expect(spy.keys).not.toContain("gen_ai.output.messages");
      expect(spy.keys).toContain("gen_ai.system_instructions");
      expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
      expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
    } else {
      for (const key of ["gen_ai.input.messages", "gen_ai.output.messages"]) {
        const captured = String(span.attributes[key]);
        expect(captured).toContain("kept");
        expect(captured).not.toContain("SECRET");
      }
    }
  },
);

test("unary AFC history cut to the retention bound is withheld from a mask while complete output is kept", async () => {
  const spy = maskSpy();
  const spans = setupSpans({ mask: spy.mask });

  const response = {
    candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
    automaticFunctionCallingHistory: [
      { role: "user", parts: [{ text: "kept" }] },
      { role: "user", parts: [{ text: CUT_CAPTURE_SECRET }] },
    ],
  };

  const client = wrapGoogleGenAI({ models: { generateContent: (_params: unknown) => response } });

  client.models.generateContent({ model: "gemini", contents: "go" });

  const span = await exportedSpan(spans);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(spy.keys.filter((key) => key === "gen_ai.input.messages")).toHaveLength(1);
  expect(span.attributes["gen_ai.input.messages"]).toContain("go");
  expect(span.attributes["gen_ai.input.messages"]).not.toContain("kept");
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "done" }] },
  ]);
});

test.each([true, false])(
  "generateContentStream withholds a request cut to the retention bound from a mask (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const client = wrapGoogleGenAI({
      models: {
        generateContentStream: async (_params: unknown) =>
          (async function* () {
            yield { candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }] };
          })(),
      },
    });

    const stream = await client.models.generateContentStream({
      model: "gemini",
      contents: [{ role: "user", parts: [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }] }],
    });

    for await (const _chunk of stream);

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.input.messages");
      expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
    } else {
      const captured = String(span.attributes["gen_ai.input.messages"]);
      expect(captured).toContain("kept");
      expect(captured).not.toContain("SECRET");
    }
  },
);

test.each([true, false])(
  "media requests withhold input cut to the retention bound from a mask (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const client = wrapGoogleGenAI({
      models: {
        generateImages(_params: unknown) {
          return { generatedImages: [{ image: { gcsUri: "gs://bucket/output.png" } }] };
        },
      },
    });

    client.models.generateImages({
      model: "imagen-3",
      prompt: CUT_CAPTURE_SECRET,
      image: { gcsUri: "gs://bucket/kept.png", mimeType: "image/png" },
    });

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(span.attributes["gen_ai.output.messages"]).toContain("gs://bucket/output.png");

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.input.messages");
      expect(spy.keys).toContain("gen_ai.output.messages");
      expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
    } else {
      const captured = String(span.attributes["gen_ai.input.messages"]);
      expect(captured).toContain("gs://bucket/kept.png");
      expect(captured).not.toContain("SECRET");
    }
  },
);

test.each([true, false])(
  "embedContent withholds input cut to the retention bound from a mask (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const client = wrapGoogleGenAI({
      models: {
        embedContent(_params: unknown) {
          return { embeddings: [] };
        },
      },
    });

    client.models.embedContent({ model: "gemini", contents: ["kept", CUT_CAPTURE_SECRET] });

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.input.messages");
      expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
    } else {
      expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(["kept"]);
    }
  },
);

function cutRequestAfcStream(finalChunk: FakeStreamChunk) {
  return wrapGoogleGenAI({
    models: {
      async *generateContentStream(_params: unknown) {
        yield {
          responseId: "afc_cut_1",
          candidates: [
            {
              content: { role: "model", parts: [{ functionCall: { name: "lookup", args: {} } }] },
            },
          ],
        };
        yield {
          candidates: [
            {
              content: {
                role: "user",
                parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }],
              },
            },
          ],
        };
        yield finalChunk;
      },
    },
  });
}

test.each([true, false])(
  "streaming AFC history seeded from a cut request is withheld from a mask (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const client = cutRequestAfcStream({
      responseId: "afc_cut_2",
      candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
    });

    const stream = await Promise.resolve(
      client.models.generateContentStream({
        model: "gemini",
        contents: [{ role: "user", parts: [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }] }],
      }),
    );

    for await (const _chunk of stream);

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(span.attributes["google_genai.automatic_function_calling"]).toBe(true);

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.input.messages");
      expect(span.attributes["gen_ai.input.messages"]).toBeUndefined();
    } else {
      const captured = String(span.attributes["gen_ai.input.messages"]);
      expect(captured).toContain("kept");
      expect(captured).toContain("functionResponse");
      expect(captured).not.toContain("SECRET");
    }
  },
);

test("authoritative streaming AFC history replaces a history seeded from a cut request", async () => {
  const spy = maskSpy();
  const spans = setupSpans({ mask: spy.mask });

  const authoritativeHistory = [
    { role: "user", parts: [{ text: "authoritative request" }] },
    { role: "model", parts: [{ functionCall: { name: "lookup", args: {} } }] },
    { role: "user", parts: [{ functionResponse: { name: "lookup", response: { ok: true } } }] },
  ];

  const client = cutRequestAfcStream({
    responseId: "afc_cut_2",
    automaticFunctionCallingHistory: authoritativeHistory,
    candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
  });

  const stream = await Promise.resolve(
    client.models.generateContentStream({
      model: "gemini",
      contents: [{ role: "user", parts: [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }] }],
    }),
  );

  for await (const _chunk of stream);

  const span = await exportedSpan(spans);
  expect(spy.keys).toContain("gen_ai.input.messages");
  expect(messagesAttr(span, "gen_ai.input.messages")).toEqual(authoritativeHistory);
});

test("generateContent keeps complete text when only candidate metadata is cut", async () => {
  const spy = maskSpy();
  const spans = setupSpans({ mask: spy.mask });

  const response = {
    candidates: [
      {
        content: { role: "model", parts: [{ text: "complete answer" }] },
        finishReason: "STOP",
        groundingMetadata: { searchEntryPoint: { renderedContent: OVER_RECORD } },
      },
    ],
  };

  const client = wrapGoogleGenAI({ models: { generateContent: (_params: unknown) => response } });

  client.models.generateContent({ model: "gemini", contents: "go" });

  const span = await exportedSpan(spans);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
  expect(spy.keys).toContain("gen_ai.output.messages");
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([
    { role: "model", parts: [{ text: "complete answer" }] },
  ]);
});

test.each([
  {
    name: "content filling the byte bound before trailing metadata",
    candidate: {
      // The projection [{"content":{"role":"model","parts":[{"text":…}]}}] is 52 bytes plus the
      // text, so it fills the bound exactly; the whole candidate, with its finish reason, is cut.
      content: { role: "model", parts: [{ text: OVER_RECORD.slice(0, MAX_RECORD_BYTES - 52) }] },
      finishReason: "STOP",
    },
    truncated: true,
  },
  {
    // 1,000 values in the projection and more with the metadata, the old item bound: no item
    // limit cuts them now.
    name: "497 parts and their trailing metadata whole, without the truncation flag,",
    candidate: {
      content: { role: "model", parts: Array.from({ length: 497 }, () => ({ text: "x" })) },
      finishReason: "STOP",
      index: 0,
    },
    truncated: undefined,
  },
])("generateContent keeps $name for a mask", async ({ candidate, truncated }) => {
  const spy = maskSpy();
  const spans = setupSpans({ mask: spy.mask });

  const client = wrapGoogleGenAI({
    models: { generateContent: (_params: unknown) => ({ candidates: [candidate] }) },
  });

  client.models.generateContent({ model: "gemini", contents: "go" });

  const span = await exportedSpan(spans);
  expect(spy.keys).toContain("gen_ai.output.messages");
  expect(messagesAttr(span, "gen_ai.output.messages")).toEqual([candidate.content]);
  expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(truncated);
});

test.each([true, false])(
  "generateContent keeps response fields when candidate content cannot be read (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const response = {
      responseId: "resp_unreadable",
      usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 2, totalTokenCount: 7 },
      candidates: [
        { index: 0, content: { role: "model", parts: [{ text: "readable answer" }] } },
        {
          index: 1,
          finishReason: "STOP",
          content: {
            role: "model",
            get parts(): unknown {
              throw new Error("unreadable parts");
            },
          },
        },
      ],
    };

    const client = wrapGoogleGenAI({ models: { generateContent: (_params: unknown) => response } });

    client.models.generateContent({ model: "gemini", contents: "go" });

    const span = await exportedSpan(spans);
    expect(span.attributes["gen_ai.response.id"]).toBe("resp_unreadable");
    expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(5);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.output.messages");
      expect(span.attributes["gen_ai.output.messages"]).toBeUndefined();
    } else {
      expect(String(span.attributes["gen_ai.output.messages"])).toContain("readable answer");
    }
  },
);

test.each([true, false])(
  "generateContent withholds system instructions cut to the retention bound from a mask (masked: %s)",
  async (masked) => {
    const spy = maskSpy();
    const spans = setupSpans(masked ? { mask: spy.mask } : {});

    const client = wrapGoogleGenAI({
      models: {
        generateContent: (_params: unknown) => ({
          candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }],
        }),
      },
    });

    client.models.generateContent({
      model: "gemini",
      contents: [{ role: "user", parts: [{ text: "complete request" }] }],
      config: { systemInstruction: { parts: [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }] } },
    });

    const span = await exportedSpan(spans);
    expect(span.attributes["telemetry.dev.capture.truncated"]).toBe(true);
    expect(span.attributes["gen_ai.input.messages"]).toContain("complete request");

    if (masked) {
      expect(spy.keys).not.toContain("gen_ai.system_instructions");
      expect(spy.keys).toContain("gen_ai.input.messages");
      expect(span.attributes["gen_ai.system_instructions"]).toBeUndefined();
    } else {
      const captured = String(span.attributes["gen_ai.system_instructions"]);
      expect(captured).toContain("kept");
      expect(captured).not.toContain("SECRET");
    }
  },
);

test.each([
  ["generateContent", "contents"],
  ["generateContent", "systemInstruction"],
  ["generateContentStream", "contents"],
] as const)("%s without a mask passes cut %s to the sampler", async (method, field) => {
  const sampled: Array<ReadableSpan["attributes"]> = [];

  setupSpans({
    sampler: {
      shouldSample(_context, _traceId, _name, _kind, attributes) {
        sampled.push({ ...attributes });

        return { decision: SamplingDecision.RECORD_AND_SAMPLED };
      },
      toString: () => "recording",
    },
  });

  const response = { candidates: [{ content: { role: "model", parts: [{ text: "done" }] } }] };

  const client = wrapGoogleGenAI({
    models: {
      generateContent: (_params: unknown) => response,
      async *generateContentStream(_params: unknown) {
        yield response;
      },
    },
  });

  const cutParts = [{ text: "kept" }, { text: CUT_CAPTURE_SECRET }];

  const params = {
    model: "gemini",
    contents: field === "contents" ? [{ role: "user", parts: cutParts }] : "go",
    config: field === "systemInstruction" ? { systemInstruction: { parts: cutParts } } : {},
  };

  if (method === "generateContent") client.models.generateContent(params);
  else
    for await (const _chunk of await Promise.resolve(client.models.generateContentStream(params)));

  const key = field === "contents" ? "gen_ai.input.messages" : "gen_ai.system_instructions";
  expect(sampled).toHaveLength(1);
  expect(String(sampled[0]?.[key])).toContain("kept");
  expect(sampled[0]?.["telemetry.dev.capture.truncated"]).toBe(true);
});
