import type { Attributes } from "@opentelemetry/api";
import { type ExportResult, ExportResultCode } from "@opentelemetry/core";
import {
  ProtobufLogsSerializer,
  ProtobufMetricsSerializer,
  ProtobufTraceSerializer,
} from "@opentelemetry/otlp-transformer";
import type { LogRecordExporter, ReadableLogRecord } from "@opentelemetry/sdk-logs";
import {
  AggregationTemporality,
  type PushMetricExporter,
  type ResourceMetrics,
} from "@opentelemetry/sdk-metrics";
import type { ReadableSpan, SpanExporter } from "@opentelemetry/sdk-trace-base";

import { TRUNCATION_MARKER, truncate } from "./attrs.ts";
import { CAPTURE_PROBE_HEADER, type CapturePolicy, withoutContent } from "./capture.ts";
import { DEFAULT_BATCH } from "./config.ts";
import { reportError } from "./debug.ts";
import { MAX_RECORD_BYTES } from "./queue.ts";

export interface Transport {
  fetchImpl: typeof fetch;
  onError?: (error: Error) => void;
  exportTimeoutMillis?: number;
  /**
   * Failure state shared by the exporters of one SDK client, `TelemetrySpanProcessor`, or
   * generation emitter, so that an outage that stops traces, logs, and metrics is one report.
   * Without it, each exporter keeps its own state.
   */
  failures?: ExportFailures;
  /**
   * The project's capture answer. With it, the exporters ask the ingest for the answer before
   * their first export and leave content out while it is off or unknown; the exporters of one SDK
   * client or `TelemetrySpanProcessor` share one, so that one probe serves them all. Without it,
   * exports carry content as recorded and the ingest drops it when capture is off.
   */
  capture?: CapturePolicy;
}

export interface ExportFailures {
  /** Sends the failure to onError if it is the first failure since an export reached the ingest. */
  report(cause: unknown): void;
  /** Records that an export reached the ingest, so that report() sends the next failure. */
  clear(): void;
  /**
   * Marks a point, such as the start of a flush. The returned function gives the last failed
   * export since that point, which an export of another signal that reaches the ingest later does
   * not clear. Optional, so that an implementation written before it still type-checks; without
   * it, a flush reports `failure` instead.
   */
  since?(): () => Error | undefined;
  /**
   * The last export that the ingest refused with 401 (the API key is not valid) or 403 (the key
   * cannot send telemetry) since an export reached the ingest.
   */
  readonly rejected?: IngestError;
  /** The last failed export since an export reached the ingest. */
  readonly failure?: Error;
}

/**
 * Reports the first failed export, then stays quiet until an export reaches the ingest again.
 * During an outage every batch fails, and a report for each batch floods the console or onError.
 */
export function createExportFailures(onError?: (error: Error) => void): ExportFailures {
  let reported = false;
  let rejected: IngestError | undefined;
  let failure: Error | undefined;
  let reports = 0;
  let lastReport: Error | undefined;

  return {
    report(cause) {
      failure = cause instanceof Error ? cause : new Error(String(cause));
      reports += 1;
      lastReport = failure;

      if (cause instanceof IngestError && (cause.status === 401 || cause.status === 403)) {
        rejected = cause;
      }

      if (reported) return;
      reported = true;
      reportError(onError, cause, exportFailureLine(failure));
    },
    clear() {
      reported = false;
      rejected = undefined;
      failure = undefined;
    },
    since() {
      const mark = reports;

      return () => (reports === mark ? undefined : lastReport);
    },
    get rejected() {
      return rejected;
    },
    get failure() {
      return failure;
    },
  };
}

/**
 * The console line of an export that the ingest refused or that did not reach it: what failed and
 * what to do, without a stack. A refusal of the ingest carries its own advice, except for a key
 * that it does not accept. Undefined for another error, such as a bug, whose stack is kept.
 */
function exportFailureLine(error: Error): string | undefined {
  if (error instanceof IngestError) {
    return error.status === 401
      ? `${error.message}. Check TELEMETRY_DEV_API_KEY or apiKey: the key may be mistyped, revoked, or for another server.`
      : error.message;
  }

  if (invalidHeader.has(error)) return error.message;

  const advice = "Check the network and the ingest URL (TELEMETRY_DEV_BASE_URL or baseUrl)";

  if (timedOut.has(error)) {
    return `${error.message}. ${advice}, or raise the export timeout (batch.exportTimeoutMillis, or exportTimeoutMillis of createTelemetrySpanExporter).`;
  }

  if (!unreached.has(error)) return undefined;

  const cause = error.cause instanceof Error ? ` (${error.cause.message})` : "";

  return `telemetry.dev export failed: ${error.message}${cause}. ${advice}.`;
}

const EXPORT_TIMEOUT = "TimeoutError";

/** The rejections of fetch itself, as opposed to a bug elsewhere in an export. */
const unreached = new WeakSet<object>();

/** The export timeouts of this transport, as opposed to a TimeoutError of a fetch option. */
const timedOut = new WeakSet<object>();

/** The errors of a header value that fetch rejects, with what to check. */
const invalidHeader = new WeakSet<object>();

export interface OtlpTarget {
  url: string;
  headers: Record<string, string>;
}

const RETRY_DELAYS_MS = [100, 500] as const;
const MAX_RETRY_AFTER_MS = 2_000;
const MAX_TIMER_DELAY_MS = 2_147_483_647;

const RETRYABLE_STATUSES = new Set([429, 502, 503, 504]);

const isRetryableStatus = (status: number) => RETRYABLE_STATUSES.has(status);

const HTTP_MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

const HTTP_WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

const HTTP_WEEKDAYS_LONG = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
];

const httpDateTimestamp = (
  weekday: string,
  dayText: string,
  monthText: string,
  yearText: string,
  hourText: string,
  minuteText: string,
  secondText: string,
  weekdays: string[],
): number | undefined => {
  const day = Number(dayText);
  const month = HTTP_MONTHS.indexOf(monthText);
  const year = Number(yearText);
  const hour = Number(hourText);
  const minute = Number(minuteText);
  const second = Number(secondText);

  if (hour > 23 || minute > 59 || second > 59) return undefined;
  const date = new Date(0);
  date.setUTCFullYear(year, month, day);
  date.setUTCHours(hour, minute, second, 0);

  if (
    date.getUTCFullYear() !== year ||
    date.getUTCMonth() !== month ||
    date.getUTCDate() !== day ||
    weekdays[date.getUTCDay()] !== weekday
  ) {
    return undefined;
  }

  return date.getTime();
};

const parseHttpDate = (value: string): number | undefined => {
  const imf =
    /^(Mon|Tue|Wed|Thu|Fri|Sat|Sun), (\d{2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (\d{4}) (\d{2}):(\d{2}):(\d{2}) GMT$/.exec(
      value,
    );

  if (imf)
    return httpDateTimestamp(
      ...(imf.slice(1) as [string, string, string, string, string, string, string]),
      HTTP_WEEKDAYS,
    );

  const rfc850 =
    /^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), (\d{2})-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(\d{2}) (\d{2}):(\d{2}):(\d{2}) GMT$/.exec(
      value,
    );

  if (rfc850) {
    const fields = rfc850.slice(1) as [string, string, string, string, string, string, string];
    const currentYear = new Date().getUTCFullYear();
    let year = Math.floor(currentYear / 100) * 100 + Number(fields[3]);

    if (year > currentYear + 50) year -= 100;
    fields[3] = String(year);

    return httpDateTimestamp(...fields, HTTP_WEEKDAYS_LONG);
  }

  const asctime =
    /^(Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) ( [1-9]|[12]\d|3[01]) (\d{2}):(\d{2}):(\d{2}) (\d{4})$/.exec(
      value,
    );

  if (!asctime) return undefined;
  const [, weekday, month, day, hour, minute, second, year] = asctime;

  return httpDateTimestamp(
    weekday!,
    day!.trim(),
    month!,
    year!,
    hour!,
    minute!,
    second!,
    HTTP_WEEKDAYS,
  );
};

const retryAfterMs = (res: Response): number | undefined => {
  const header = res.headers.get("retry-after")?.trim();

  if (header === undefined) return undefined;

  if (/^\d+$/.test(header)) return Number(header) * 1000;
  const at = parseHttpDate(header);

  return at === undefined ? undefined : Math.max(0, at - Date.now());
};

const delay = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new Error("telemetry.dev export aborted"));
    };

    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);

    if (signal?.aborted) onAbort();
    else signal?.addEventListener("abort", onAbort, { once: true });
  });

const cancelBody = async (res: Response) => {
  try {
    await res.body?.cancel();
  } catch {}
};

type OtlpPost = {
  fetchImpl: typeof fetch;
  url: string;
  headers: Record<string, string>;
  body: Uint8Array;
  signal?: AbortSignal;
};

/**
 * Posts with retries, and returns the last response with its body cancelled.
 *
 * @deprecated Nothing in the SDK calls it, and it will be removed in a future breaking release.
 * Use `createTraceExporter`, `createLogExporter`, or `createMetricExporter` to send OTLP.
 */
export const postOtlp = async (post: OtlpPost) => {
  const res = await postWithRetries(post);

  await cancelBody(res);

  return res;
};

/**
 * Posts with retries. The body of the last response is left to the caller. With `capture`, each
 * attempt takes its own order, so that a retry sent after another export counts as the newer
 * answer.
 */
const postWithRetries = async (
  { fetchImpl, url, headers, body, signal }: OtlpPost,
  capture?: CapturePolicy,
) => {
  // A header value that fetch rejects, such as an API key with a line break, fails here, before
  // fetch would count it as an unreached ingest. Its error quotes the value, so only its name is
  // kept.
  try {
    new Headers(headers);
  } catch (error) {
    const name = error instanceof Error ? error.name : "Error";
    const invalid = new Error(
      `telemetry.dev export failed (${name}). Check TELEMETRY_DEV_API_KEY or apiKey for a line break, a control character, or a character pasted by mistake, such as a zero-width space.`,
    );
    invalidHeader.add(invalid);
    throw invalid;
  }

  for (let attempt = 0; ; attempt += 1) {
    let retryAfter: number | undefined;

    try {
      let res: Response;

      const sent = capture?.sent();

      try {
        res = await fetchImpl(url, {
          method: "POST",
          headers,
          body: body as RequestInit["body"],
          signal,
        });
      } catch (error) {
        if (typeof error === "object" && error !== null) unreached.add(error);
        throw error;
      }

      if (sent !== undefined) capture?.observe(res, sent);
      retryAfter = retryAfterMs(res);

      if (
        res.ok ||
        !isRetryableStatus(res.status) ||
        attempt === RETRY_DELAYS_MS.length ||
        (retryAfter !== undefined && retryAfter > MAX_RETRY_AFTER_MS)
      ) {
        return res;
      }

      await cancelBody(res);
    } catch (error) {
      if (attempt === RETRY_DELAYS_MS.length) throw error;
    }

    await delay(retryAfter ?? RETRY_DELAYS_MS[attempt]!, signal);
  }
};

const GZIP_THRESHOLD_BYTES = 1024;

async function gzipLargeBody(
  body: Uint8Array,
): Promise<{ body: Uint8Array; contentEncoding?: "gzip" }> {
  if (body.byteLength <= GZIP_THRESHOLD_BYTES || globalThis.CompressionStream === undefined) {
    return { body };
  }

  try {
    const stream = new Blob([body as Uint8Array<ArrayBuffer>])
      .stream()
      .pipeThrough(new CompressionStream("gzip"));

    const compressed = new Uint8Array(await new Response(stream).arrayBuffer());

    return { body: compressed, contentEncoding: "gzip" };
  } catch {
    // Fail-open: ship uncompressed rather than lose the batch.
    return { body };
  }
}

/**
 * @deprecated The exporters already gzip a body over 1 KiB. This export will be removed in a
 * future breaking release.
 */
export const maybeGzip = gzipLargeBody;

async function postSerialized(
  body: Uint8Array,
  target: OtlpTarget,
  transport: Transport,
  capture: CapturePolicy | undefined,
  label: string,
  signal?: AbortSignal,
): Promise<void> {
  const { body: finalBody, contentEncoding } = await gzipLargeBody(body);

  const headers = contentEncoding
    ? { ...target.headers, "content-encoding": contentEncoding }
    : target.headers;

  const res = await postWithRetries(
    { fetchImpl: transport.fetchImpl, url: target.url, headers, body: finalBody, signal },
    capture,
  );

  if (!res.ok) {
    const retryAfter = retryAfterMs(res);
    const retryAfterHeader = res.headers.get("retry-after")?.trim();

    const retryDetail =
      retryAfter !== undefined && retryAfter > MAX_RETRY_AFTER_MS && retryAfterHeader !== undefined
        ? `; retry-after ${retryAfterHeader} exceeds ${MAX_RETRY_AFTER_MS / 1000}s retry cap`
        : "";

    const reason = await statusMessage(res);

    throw new IngestError(
      `telemetry.dev ${label} ingest failed: ${res.status}${reason ? ` ${reason}` : ""}${retryDetail}`,
      res.status,
    );
  } else {
    await cancelBody(res);
  }
}

/** A failed export, with the HTTP status that the ingest answered. */
export class IngestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "IngestError";
  }
}

const MAX_ERROR_BODY_BYTES = 4096;

/**
 * The message of an OTLP error response: the `message` of its JSON or protobuf `Status`, as the
 * telemetry.dev ingest sends it, such as "This API key cannot send telemetry. Create a key with
 * Send telemetry access." Undefined for another content type, or a body that cannot be read.
 */
async function statusMessage(res: Response): Promise<string | undefined> {
  try {
    const type = res.headers.get("content-type") ?? "";
    const parse = type.includes("json")
      ? jsonStatusMessage
      : type.includes("protobuf")
        ? protobufStatusMessage
        : undefined;

    if (!parse) {
      await cancelBody(res);

      return undefined;
    }

    const message = parse(await readPrefix(res, MAX_ERROR_BODY_BYTES));

    return message?.trim() || undefined;
  } catch {
    await cancelBody(res);

    return undefined;
  }
}

/** The first `max` bytes of the body. The rest is not downloaded: the body is cancelled. */
async function readPrefix(res: Response, max: number): Promise<Uint8Array> {
  const reader = res.body?.getReader();
  const prefix = new Uint8Array(max);
  let size = 0;

  if (!reader) return prefix.subarray(0, 0);

  try {
    while (size < max) {
      const { done, value } = await reader.read();

      if (done) break;
      const take = value.subarray(0, max - size);
      prefix.set(take, size);
      size += take.length;
    }
  } finally {
    await reader.cancel().catch(() => {});
  }

  return prefix.subarray(0, size);
}

function jsonStatusMessage(bytes: Uint8Array): string | undefined {
  const status: unknown = JSON.parse(new TextDecoder().decode(bytes));
  const message = (status as { message?: unknown } | null)?.message;

  return typeof message === "string" ? message : undefined;
}

/** Field 2 of google.rpc.Status, read with the protobuf wire format. */
function protobufStatusMessage(bytes: Uint8Array): string | undefined {
  let at = 0;

  const varint = () => {
    let value = 0;

    for (let shift = 0; shift < 35; shift += 7) {
      const byte = bytes[at++];

      if (byte === undefined) throw new Error("truncated");
      value += (byte & 0x7f) * 2 ** shift;

      if (byte < 0x80) return value;
    }

    throw new Error("varint too long");
  };

  while (at < bytes.length) {
    const tag = varint();
    const wire = tag & 7;

    if (wire === 0) varint();
    else if (wire === 2) {
      const length = varint();
      const end = at + length;

      if (end > bytes.length) return undefined;

      if (tag >>> 3 === 2) return new TextDecoder().decode(bytes.subarray(at, end));
      at = end;
    } else return undefined;
  }

  return undefined;
}

/**
 * A probe that has no answer by then leaves content out of the export that waits for it, whose
 * own answer then serves the next exports. Short, because a flush waits for the probe and then
 * the export.
 */
const PROBE_TIMEOUT_MS = 2_000;

type ProbedRecord = { readonly resource?: { readonly attributes: Readonly<Attributes> } };

/**
 * Asks the ingest for the capture answer of the records' environment with a request that has
 * their resource and no records. JSON, so that no serializer has to write a resource alone.
 */
async function probeCapture(
  record: ProbedRecord | undefined,
  target: OtlpTarget,
  transport: Transport,
  capture: CapturePolicy,
  label: string,
  signal: AbortSignal,
): Promise<void> {
  const field = label === "log" ? "resourceLogs" : "resourceSpans";
  const attributes = Object.entries(record?.resource?.attributes ?? {}).flatMap(([key, value]) => {
    const any = otlpJsonValue(value);

    return any ? [{ key, value: any }] : [];
  });
  // One attempt, without the retries of an export: a failed probe only leaves content out of
  // the export that waits for it, so retrying would only delay that export.
  const sent = capture.sent();
  // A plain call, not a method call: Workers and browsers reject a fetch whose `this` is not the
  // global object.
  const { fetchImpl } = transport;
  const res = await fetchImpl(target.url, {
    method: "POST",
    headers: {
      ...target.headers,
      "content-type": "application/json",
      [CAPTURE_PROBE_HEADER]: "1",
    },
    body: JSON.stringify({ [field]: [{ resource: { attributes } }] }),
    signal,
  });
  // An ingest without the probe answers it with the 400 of an empty payload. A 400 for anything
  // else, such as a body it cannot decode, says nothing about capture.
  const olderIngest =
    res.status === 400 && ((await statusMessage(res)) ?? "").startsWith("Request contains no ");
  capture.observe(res, sent, olderIngest);
  await cancelBody(res);
}

function otlpJsonValue(value: unknown): Record<string, unknown> | undefined {
  if (typeof value === "string") return { stringValue: value };

  if (typeof value === "boolean") return { boolValue: value };

  if (typeof value === "number") {
    if (Number.isSafeInteger(value)) return { intValue: String(value) };

    // JSON has no NaN or Infinity, and a probe the ingest cannot decode gets no answer.
    return Number.isFinite(value) ? { doubleValue: value } : undefined;
  }

  return undefined;
}

const createExportLifecycle = (transport: Transport) => {
  const inFlight = new Set<Promise<void>>();
  const failures = transport.failures ?? createExportFailures(transport.onError);
  const capture = transport.capture;
  let shutDown = false;

  const configuredTimeoutMillis =
    transport.exportTimeoutMillis ?? DEFAULT_BATCH.exportTimeoutMillis;

  const timeoutMillis =
    Number.isFinite(configuredTimeoutMillis) &&
    configuredTimeoutMillis >= 0 &&
    configuredTimeoutMillis <= MAX_TIMER_DELAY_MS
      ? configuredTimeoutMillis
      : DEFAULT_BATCH.exportTimeoutMillis;

  const callback = (resultCallback: (result: ExportResult) => void, result: ExportResult) => {
    try {
      resultCallback(result);
    } catch (error) {
      reportError(transport.onError, error);
    }
  };

  /** Runs one request with its own timeout, so a batch split into several requests gets one each. */
  const timed = <T>(
    run: (signal: AbortSignal) => Promise<T>,
    limitMillis = timeoutMillis,
  ): Promise<T> => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;

    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        controller.abort();
        const error = new Error(`telemetry.dev export timed out after ${limitMillis}ms`);
        error.name = EXPORT_TIMEOUT;
        timedOut.add(error);
        reject(error);
      }, limitMillis);
    });

    return Promise.race([run(controller.signal), timeout]).finally(() => clearTimeout(timer));
  };

  const exportBatch = (
    send: () => Promise<boolean>,
    resultCallback: (result: ExportResult) => void,
  ) => {
    if (shutDown) {
      const error = new Error("telemetry.dev exporter is shut down");
      callback(resultCallback, { code: ExportResultCode.FAILED, error });

      return;
    }

    let tracked: Promise<void>;
    tracked = Promise.resolve()
      .then(send)
      .then(
        (delivered) => {
          if (delivered) failures.clear();
          callback(resultCallback, { code: ExportResultCode.SUCCESS });
        },
        (cause: unknown) => {
          const error = cause instanceof Error ? cause : new Error(String(cause));
          failures.report(error);
          callback(resultCallback, { code: ExportResultCode.FAILED, error });
        },
      )
      .finally(() => {
        inFlight.delete(tracked);
      });
    inFlight.add(tracked);
  };

  const forceFlush = () => Promise.all(inFlight).then(() => undefined);

  const shutdown = () => {
    shutDown = true;

    return forceFlush();
  };

  return { exportBatch, timed, forceFlush, shutdown, capture, timeoutMillis };
};

const CAPTURE_TRUNCATED_ATTRIBUTE = "telemetry.dev.capture.truncated";

interface Serializer<T> {
  serializeRequest(items: T[]): Uint8Array | undefined;
}

type ExportRecord = {
  readonly attributes: Readonly<Record<string, unknown>>;
  readonly body?: unknown;
  readonly resource?: { readonly attributes: Readonly<Attributes> };
};

/**
 * Cuts the longest string values of a record that alone serializes over the body limit, and
 * marks the record with the truncation flag. The values are the attributes and, for a log
 * record, its body. Returns undefined when no string value is left to cut.
 */
function fitRecord<T extends ExportRecord>(
  record: T,
  serializer: Serializer<T>,
): Uint8Array | undefined {
  const attributes: Record<string, unknown> = {
    ...record.attributes,
    [CAPTURE_TRUNCATED_ATTRIBUTE]: true,
  };

  let { body } = record;

  for (;;) {
    // The prototype keeps the record's other fields and methods, such as spanContext().
    const candidate = Object.create(record, {
      attributes: { value: attributes },
      ...(typeof body === "string" && { body: { value: body } }),
    }) as T;

    const serialized = serializer.serializeRequest([candidate]);

    if (!serialized) return undefined;
    let excessBytes = serialized.byteLength - MAX_RECORD_BYTES;

    if (excessBytes <= 0) return serialized;

    // Cut the excess from the longest values before the next serialization, since each
    // serialization of a record this large is costly. Each UTF-16 unit takes at least one UTF-8
    // byte, so removing excessBytes units removes at least the excess. Multi-byte text removes
    // more, so when no value is left to cut, the next serialization decides.
    let cutAny = false;

    while (excessBytes > 0) {
      let longestKey: string | undefined;
      let longestLength = TRUNCATION_MARKER.length;

      for (const [key, value] of Object.entries(attributes)) {
        if (typeof value === "string" && value.length > longestLength) {
          longestKey = key;
          longestLength = value.length;
        }
      }

      const cutBody = typeof body === "string" && body.length > longestLength;

      if (cutBody) longestLength = (body as string).length;
      else if (longestKey === undefined) break;

      const cut = Math.min(excessBytes, longestLength - TRUNCATION_MARKER.length);

      if (cutBody) body = truncate(body as string, longestLength - cut);
      else
        attributes[longestKey!] = truncate(attributes[longestKey!] as string, longestLength - cut);
      excessBytes -= cut;
      cutAny = true;
    }

    if (!cutAny) return undefined;
  }
}

/** The sender resolves to true when at least one request reached the ingest. */
function createOtlpBatchSender<T extends ExportRecord>(
  serializer: Serializer<T>,
  target: OtlpTarget,
  transport: Transport,
  label: string,
  { timed, capture, timeoutMillis }: ReturnType<typeof createExportLifecycle>,
): (items: T[]) => Promise<boolean> {
  const send = async (items: T[]): Promise<boolean> => {
    let body = serializer.serializeRequest(items);

    if (!body || body.byteLength === 0) return false;

    if (body.byteLength > MAX_RECORD_BYTES) {
      if (items.length > 1) {
        const mid = Math.ceil(items.length / 2);
        const first = await send(items.slice(0, mid));
        const second = await send(items.slice(mid));

        return first || second;
      }

      const fitted = fitRecord(items[0]!, serializer);

      if (fitted === undefined) {
        // A record the ingest can never accept is dropped instead of wedging the batch.
        reportError(
          transport.onError,
          new Error(`telemetry.dev: ${label} record exceeds max export size, dropped`),
        );

        return false;
      }

      reportError(
        transport.onError,
        new Error(
          `telemetry.dev: ${label} record exceeds max export size; its longest values were truncated`,
        ),
      );
      body = fitted;
    }

    const request = body;
    await timed((signal) => postSerialized(request, target, transport, capture, label, signal));

    return true;
  };

  if (!capture) return send;

  return async (items) => {
    if (items.length === 0) return false;
    const probeTimeoutMillis = Math.min(PROBE_TIMEOUT_MS, timeoutMillis);
    // Each export limits its own wait: on Workers, a probe never settles when the request that
    // sent it ends first.
    const allowed = await timed(
      () =>
        capture.allows(() =>
          timed(
            (signal) => probeCapture(items[0], target, transport, capture, label, signal),
            probeTimeoutMillis,
          ),
        ),
      probeTimeoutMillis,
    ).catch(() => false);

    return send(allowed ? items : items.map((item) => withoutContent(item)));
  };
}

export function createTraceExporter(target: OtlpTarget, transport: Transport): SpanExporter {
  const lifecycle = createExportLifecycle(transport);
  const send = createOtlpBatchSender<ReadableSpan>(
    ProtobufTraceSerializer,
    target,
    transport,
    "trace",
    lifecycle,
  );

  return {
    export(spans, resultCallback) {
      lifecycle.exportBatch(() => send(spans), resultCallback);
    },
    forceFlush: lifecycle.forceFlush,
    shutdown: lifecycle.shutdown,
  };
}

export function createLogExporter(target: OtlpTarget, transport: Transport): LogRecordExporter {
  const lifecycle = createExportLifecycle(transport);
  const send = createOtlpBatchSender<ReadableLogRecord>(
    ProtobufLogsSerializer,
    target,
    transport,
    "log",
    lifecycle,
  );

  return {
    export(logs, resultCallback) {
      lifecycle.exportBatch(() => send(logs), resultCallback);
    },
    forceFlush: lifecycle.forceFlush,
    shutdown: lifecycle.shutdown,
  };
}

export function createMetricExporter(target: OtlpTarget, transport: Transport): PushMetricExporter {
  const lifecycle = createExportLifecycle(transport);

  return {
    export(resourceMetrics: ResourceMetrics, resultCallback) {
      lifecycle.exportBatch(async () => {
        const hasData = resourceMetrics.scopeMetrics.some((scope) =>
          scope.metrics.some((metric) => metric.dataPoints.length > 0),
        );

        const body = hasData
          ? ProtobufMetricsSerializer.serializeRequest(resourceMetrics)
          : undefined;

        if (body === undefined || body.byteLength === 0) return false;
        // Not lifecycle.capture: the metrics resource can name another environment than the
        // spans and logs that share the policy, so its answer would overwrite theirs.
        await lifecycle.timed((signal) =>
          postSerialized(body, target, transport, undefined, "metric", signal),
        );

        return true;
      }, resultCallback);
    },
    selectAggregationTemporality: () => AggregationTemporality.DELTA,
    forceFlush: lifecycle.forceFlush,
    shutdown: lifecycle.shutdown,
  };
}

export function otlpHeaders(apiKey: string, sdkName = "@telemetry-dev/otel") {
  return {
    "content-type": "application/x-protobuf",
    authorization: `Bearer ${apiKey}`,
    "x-telemetry-dev-sdk": sdkName,
  };
}
