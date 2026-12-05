import { context as apiContext, propagation, trace, type Tracer } from "@opentelemetry/api";
import type { Logger } from "@opentelemetry/api-logs";
import { W3CTraceContextPropagator } from "@opentelemetry/core";
import { resourceFromAttributes } from "@opentelemetry/resources";
import {
  BatchLogRecordProcessor,
  LoggerProvider,
  type LogRecordExporter,
  type LogRecordProcessor,
  SimpleLogRecordProcessor,
} from "@opentelemetry/sdk-logs";
import type { PushMetricExporter } from "@opentelemetry/sdk-metrics";
import {
  BasicTracerProvider,
  type ReadableSpan,
  type SpanExporter,
} from "@opentelemetry/sdk-trace-base";

import {
  als,
  AlsContextManager,
  BATCHED_METRIC_INTERVAL_MS,
  batchExportTimeoutMillis,
  createExportFailures,
  createLogExporter,
  createMetricExporter,
  createMetricsPipeline,
  createTraceExporter,
  diag,
  DORMANT_INTERVAL_MS,
  type ExportFailures,
  ExportQueueBudget,
  otlpHeaders,
  reportError,
  SCOPE_NAME,
  SCOPE_VERSION,
  sessionRootTracerProvider,
  sessionSampler,
  setLogLevel,
  StampingSpanProcessor,
  type Transport,
  warnMissingApiKey,
} from "@telemetry-dev/otel";

import { type ResolvedConfig, resolveConfig, type TelemetryOptions } from "./config.ts";

/** Test seam: inject in-memory exporters instead of the OTLP fetch transport. */
export interface ClientOverrides {
  spanExporter?: SpanExporter;
  logRecordExporter?: LogRecordExporter;
  metricExporter?: PushMetricExporter;
}

/**
 * Why a client sends nothing: `not_initialized` (init() was not called), `disabled`
 * (`enabled: false`), `no_api_key`, `invalid_options` (init() reported them through onError), or
 * `shut_down`.
 */
export type DisabledReason =
  | "not_initialized"
  | "disabled"
  | "no_api_key"
  | "invalid_options"
  | "shut_down";

/**
 * Whether telemetry reaches telemetry.dev, as known when a flush settles. `export_failed` holds
 * the last failed export since an export last reached the ingest, such as an `IngestError` with
 * the status and the reason of a refusal; a flush that sends nothing new keeps that state.
 * `pending` is true when waitUntil took the export, so the result does not count it yet.
 */
export type FlushResult =
  | { readonly ok: true; readonly pending?: true }
  | {
      readonly ok: false;
      readonly reason: "export_failed";
      readonly error: Error;
      readonly pending?: true;
    }
  | { readonly ok: false; readonly reason: DisabledReason };

export interface TelemetryClient {
  readonly enabled: boolean;
  /** Never rejects; hands the export off to waitUntil when configured. */
  flush(): Promise<FlushResult>;
  /** Flush + teardown + unregister globals; the client becomes a no-op afterwards. */
  shutdown(): Promise<void>;
}

export interface ClientCore {
  config: ResolvedConfig;
  tracer: Tracer;
  ensureLogger(): Logger | undefined;
  failures: ExportFailures;
}

export interface ClientHandle extends TelemetryClient {
  core?: ClientCore;
  /** Set on a client that never sends. */
  readonly disabled?: DisabledReason;
}

function disabledClient(reason: DisabledReason): ClientHandle {
  const result: FlushResult = { ok: false, reason };

  return {
    enabled: false,
    disabled: reason,
    flush: () => Promise.resolve(result),
    shutdown: () => Promise.resolve(),
  };
}

const NOT_INITIALIZED = disabledClient("not_initialized");

let activeClient: ClientHandle | undefined;

function shutdownClient(client: ClientHandle, onError?: (cause: Error) => void): void {
  try {
    void client.shutdown().catch((error: Error) => reportError(onError, error));
  } catch (error) {
    reportError(onError, error instanceof Error ? error : new Error(String(error)));
  }
}

export function currentClient(): ClientHandle {
  return activeClient ?? NOT_INITIALIZED;
}

export function captureEnabled(kind: "input" | "output"): boolean {
  const config = currentClient().core?.config;

  return kind === "input" ? (config?.captureInput ?? false) : (config?.captureOutput ?? false);
}

/** Whether the active client runs captured values through a mask; false before `init`. */
export function captureMasked(): boolean {
  return currentClient().core?.config.mask !== undefined;
}

export function flush(): Promise<FlushResult> {
  return currentClient().flush();
}

export function shutdown(): Promise<void> {
  return currentClient().shutdown();
}

export function init(options?: TelemetryOptions, overrides?: ClientOverrides): TelemetryClient {
  const previousClient = activeClient;

  try {
    setLogLevel(options?.logLevel ?? "warn");

    return initInner(options, overrides);
  } catch (error) {
    reportError(options?.onError, error instanceof Error ? error : new Error(String(error)));

    if (previousClient && previousClient.disabled === undefined) {
      shutdownClient(previousClient, options?.onError);
    }

    const client = disabledClient("invalid_options");

    if (activeClient === previousClient) activeClient = client;

    return client;
  }
}

// The defaults of BatchLogRecordProcessor, set here because the budget must use the same count.
const LOG_MAX_QUEUE_SIZE = 2048;
const LOG_MAX_EXPORT_BATCH_SIZE = 512;

function boundedLogProcessor(
  exporter: LogRecordExporter,
  exporterTimesEachRequest: boolean,
  config: ResolvedConfig,
): LogRecordProcessor {
  const budget = new ExportQueueBudget(
    LOG_MAX_QUEUE_SIZE,
    config.batch.maxQueueBytes,
    "log",
    config.onError,
  );

  const batch = new BatchLogRecordProcessor({
    exporter: budget.releasing(exporter),
    maxQueueSize: LOG_MAX_QUEUE_SIZE,
    maxExportBatchSize: LOG_MAX_EXPORT_BATCH_SIZE,
    exportTimeoutMillis: exporterTimesEachRequest
      ? batchExportTimeoutMillis(config.batch.exportTimeoutMillis, LOG_MAX_EXPORT_BATCH_SIZE)
      : config.batch.exportTimeoutMillis,
  });

  return {
    onEmit: (record) => {
      if (budget.admit(record)) batch.onEmit(record);
    },
    forceFlush: () => batch.forceFlush(),
    shutdown: () => batch.shutdown(),
  };
}

function initInner(options?: TelemetryOptions, overrides?: ClientOverrides): TelemetryClient {
  const config = resolveConfig(options);

  if (activeClient && activeClient.disabled === undefined) {
    diag.warn("init() called again; replacing the previous client");
    // shutdown() synchronously releases global registrations before this init claims them.
    shutdownClient(activeClient, config.onError);
  }

  const enabled = config.enabled && Boolean(config.apiKey ?? overrides?.spanExporter);

  if (!enabled) {
    if (config.enabled) warnMissingApiKey();
    activeClient = disabledClient(config.enabled ? "no_api_key" : "disabled");

    return activeClient;
  }

  if (config.sessionMode === "process") config.processSessionId = globalThis.crypto.randomUUID();

  const resource = resourceFromAttributes({
    "service.name": config.serviceName,
    "deployment.environment.name": config.environment,
    ...config.resourceAttributes,
  });

  // A failed flush repeats the failure of its export, so the flush and the exporters share one
  // failure state.
  const failures = createExportFailures(config.onError);
  const transport: Transport = {
    fetchImpl: config.fetchImpl,
    onError: config.onError,
    exportTimeoutMillis: config.batch.exportTimeoutMillis,
    failures,
  };
  const headers = config.apiKey ? otlpHeaders(config.apiKey, config.sdkName) : undefined;

  const spanExporter =
    overrides?.spanExporter ??
    createTraceExporter({ url: `${config.baseUrl}/v1/traces`, headers: headers! }, transport);

  const metricExporter =
    overrides?.metricExporter ??
    (headers
      ? createMetricExporter({ url: `${config.baseUrl}/v1/metrics`, headers }, transport)
      : undefined);

  const metrics = metricExporter
    ? createMetricsPipeline({
        resource,
        exporter: metricExporter,
        exportIntervalMillis:
          config.exportMode === "batched" ? BATCHED_METRIC_INTERVAL_MS : DORMANT_INTERVAL_MS,
      })
    : undefined;

  const spanFilter =
    config.spanFilter ??
    (config.registerGlobal
      ? (span: ReadableSpan) => span.instrumentationScope.name === SCOPE_NAME
      : undefined);

  const processor = new StampingSpanProcessor({
    exporter: spanExporter,
    exportMode: config.exportMode,
    batch: config.batch,
    spanFilter,
    recordMetrics: metrics ? (span) => metrics.record(span) : undefined,
    onError: config.onError,
    exporterTimesEachRequest: !overrides?.spanExporter,
  });

  // A zero cap only drops content; OpenTelemetry rejects it as a provider limit.
  const backstopLength = config.maxAttributeLength || Number.POSITIVE_INFINITY;

  const provider = new BasicTracerProvider({
    resource,
    sampler: sessionSampler(config.sampler),
    spanProcessors: [processor],
    spanLimits: { attributeValueLengthLimit: backstopLength },
  });

  const tracer = provider.getTracer(SCOPE_NAME, SCOPE_VERSION);

  let registeredTrace = false;
  let registeredContext = false;
  let registeredPropagation = false;

  if (config.registerGlobal) {
    registeredTrace = trace.setGlobalTracerProvider(
      config.sessionRootOf
        ? sessionRootTracerProvider(provider, config.apiKey, config.sessionRootOf, config.onError)
        : provider,
    );

    if (als) {
      registeredContext = apiContext.setGlobalContextManager(new AlsContextManager(als));
    }

    registeredPropagation = propagation.setGlobalPropagator(new W3CTraceContextPropagator());

    if (!registeredTrace) {
      diag.warn(
        "a global TracerProvider is already registered; attach the TelemetrySpanProcessor from '@telemetry-dev/otel' to your own provider instead",
      );
    }
  }

  const logExporter =
    overrides?.logRecordExporter ??
    (headers
      ? createLogExporter({ url: `${config.baseUrl}/v1/logs`, headers }, transport)
      : undefined);

  // Lazy: the log pipeline only exists once log() is first called.
  let logs: { logger: Logger; forceFlush(): Promise<void>; shutdown(): Promise<void> } | undefined;

  const ensureLogger = (): Logger | undefined => {
    if (!logExporter) return undefined;

    if (!logs) {
      const logProcessor =
        config.exportMode === "immediate"
          ? new SimpleLogRecordProcessor({ exporter: logExporter })
          : boundedLogProcessor(logExporter, !overrides?.logRecordExporter, config);

      const loggerProvider = new LoggerProvider({
        resource,
        logRecordLimits: { attributeValueLengthLimit: backstopLength },
        processors: [logProcessor],
      });

      logs = {
        logger: loggerProvider.getLogger(SCOPE_NAME, SCOPE_VERSION),
        forceFlush: () => loggerProvider.forceFlush(),
        shutdown: () => loggerProvider.shutdown(),
      };
    }

    return logs.logger;
  };

  let torn = false;

  const collect = (op: "forceFlush" | "shutdown"): Promise<void> => {
    const parts: Promise<void>[] = [provider[op]()];

    if (logs) parts.push(logs[op]());

    if (metrics) parts.push(metrics[op]());

    const failedSince = failures.since?.();

    return Promise.all(parts)
      .then(() => undefined)
      .catch((error: unknown) => {
        // The exporters report their own failures; OpenTelemetry's providers reject with them
        // again, as an array of errors, or wrapped in a plain Error without the status.
        if (failedSince?.()) return;
        failures.report(Array.isArray(error) ? error[0] : error);
      });
  };

  /** Hands the export to `waitUntil`, or awaits it; resolves to whether it is still running. */
  const handoff = (p: Promise<void>): Promise<boolean> => {
    if (config.waitUntil) {
      try {
        config.waitUntil(p);

        return Promise.resolve(true);
      } catch (error) {
        // Not an export failure: report it, and let the export itself decide the result.
        reportError(config.onError, error instanceof Error ? error : new Error(String(error)));
      }
    }

    return p.then(() => false);
  };

  const outcome = (pending: boolean, failedDuringFlush?: Error): FlushResult => {
    const error = failedDuringFlush ?? failures.failure;
    const still = pending ? ({ pending: true } as const) : {};

    return error ? { ok: false, reason: "export_failed", error, ...still } : { ok: true, ...still };
  };

  const handle: ClientHandle = {
    get enabled() {
      return !torn;
    },
    flush: () => {
      if (torn) return Promise.resolve({ ok: false, reason: "shut_down" });
      const failedSince = failures.since?.();

      return handoff(collect("forceFlush")).then((pending) => outcome(pending, failedSince?.()));
    },
    shutdown: () => {
      if (torn) return Promise.resolve();
      torn = true;

      if (registeredTrace) trace.disable();

      if (registeredContext) apiContext.disable();

      if (registeredPropagation) propagation.disable();
      handle.core = undefined;

      return handoff(collect("shutdown")).then(() => undefined);
    },
  };

  handle.core = { config, tracer, ensureLogger, failures };
  activeClient = handle;

  return handle;
}
