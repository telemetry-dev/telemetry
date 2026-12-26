import { InMemoryLogRecordExporter } from "@opentelemetry/sdk-logs";
import {
  InMemorySpanExporter,
  type ReadableSpan,
  type Sampler,
} from "@opentelemetry/sdk-trace-base";
import { HttpResponse } from "@smithy/protocol-http";

import {
  init,
  shutdown,
  StreamCapture,
  type MaskFn,
  type TelemetryOptions,
} from "@telemetry-dev/sdk";

// Most tests reach the stream bound at 48 KiB: another stream holds a byte, and setup sizes the
// shared bound to leave a stream these tests start 48 KiB.
export const STREAM_LIMIT = 48 * 1024;
let otherStream: StreamCapture | undefined;

export function setup(
  options: {
    mask?: MaskFn;
    maxAttributeLength?: number;
    sampler?: Sampler;
    captureInput?: boolean;
    captureOutput?: boolean;
    batch?: { maxStreamBytes?: number };
    onError?: TelemetryOptions["onError"];
  } = {},
): InMemorySpanExporter {
  const spans = new InMemorySpanExporter();
  otherStream?.release();
  otherStream = new StreamCapture(1);
  init(
    {
      apiKey: "td_live_test",
      serviceName: "svc",
      environment: "test",
      exportMode: "immediate",
      logLevel: "silent",
      fetch: async () => new Response(null, { status: 200 }),
      batch: { maxStreamBytes: STREAM_LIMIT + 1 },
      ...options,
    },
    { spanExporter: spans, logRecordExporter: new InMemoryLogRecordExporter() },
  );

  return spans;
}

/** Releases the byte of the other stream, so that a stream may keep up to the default bound. */
export function releaseOtherStream(): void {
  otherStream?.release();
  otherStream = undefined;
}

export async function teardown(): Promise<void> {
  releaseOtherStream();
  await shutdown();
}

export function jsonAttr(span: ReadableSpan, key: string): any {
  const value = span.attributes[key];

  if (String(value) !== value) throw new Error(`${key} is not a string attribute`);

  return JSON.parse(value);
}

export class FakeClient {
  readonly calls: any[] = [];
  constructor(private readonly responses: any[]) {}

  async send(command: any, ..._rest: any[]): Promise<any> {
    this.calls.push(structuredClone(command.input));
    const response = this.responses.shift();

    if (response instanceof Error) throw response;

    return response;
  }
}

/** A Smithy request handler that answers every request with one JSON body, so a real client runs its own send. */
export function jsonRequestHandler(requestId: string, body: unknown) {
  return {
    handle: async () => ({
      response: new HttpResponse({
        statusCode: 200,
        headers: { "content-type": "application/json", "x-amzn-requestid": requestId },
        body: new TextEncoder().encode(JSON.stringify(body)),
      }),
    }),
  };
}

export async function collect<T>(iterable: AsyncIterable<T>, limit?: number): Promise<T[]> {
  const out: T[] = [];

  for await (const item of iterable) {
    out.push(item);

    if (limit !== undefined && out.length >= limit) break;
  }

  return out;
}

export function bytes(value: any): Uint8Array {
  return new TextEncoder().encode(JSON.stringify(value));
}

/** Streams `events`, then throws `error` when the test passes one. */
export async function* streamOf(events: any[], error?: Error): AsyncGenerator<any> {
  yield* events;

  if (error) throw error;
}

export function recordingMask(seen: string[]): MaskFn {
  return (value) => {
    seen.push(JSON.stringify(value));

    return value;
  };
}

export function mapperBroke(): never {
  throw Object.assign(new Error("mapper broke"), { name: "MapperError" });
}
