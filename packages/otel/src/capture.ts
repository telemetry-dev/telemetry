import type { Attributes, AttributeValue } from "@opentelemetry/api";

/**
 * The ingest answers each OTLP success with whether the project stores content of the request's
 * environments, `on` or `off`. While it is off or unknown, the exporters leave out the content
 * attributes in CONTENT_KEYS and exception text; names, log bodies, and other attributes are left
 * to the ingest's own capture rules.
 */
export const CAPTURE_HEADER = "x-telemetry-dev-capture";

/** Marks a request with no records that asks only for the capture answer. */
export const CAPTURE_PROBE_HEADER = "x-telemetry-dev-capture-probe";

/**
 * Set on a record whose content the exporter left out because of the project's capture setting,
 * or because the setting was unknown.
 */
export const CAPTURE_OMITTED_ATTRIBUTE = "telemetry.dev.capture.omitted";

/**
 * The content attributes that the telemetry.dev SDKs and the AI SDK record, which the exporter
 * leaves out while capture is off. Each but `ai.schema` is content to the ingest too, which drops
 * it, and every other content key, as a backstop. `docs/sdk-conformance.md` lists them; the
 * Python SDK has the same list.
 */
export const CONTENT_KEYS: ReadonlySet<string> = new Set([
  "gen_ai.input.messages",
  "gen_ai.output.messages",
  "gen_ai.system_instructions",
  "gen_ai.prompt",
  "gen_ai.completion",
  "gen_ai.output.type",
  "gen_ai.tool.call.arguments",
  "gen_ai.tool.call.result",
  "gen_ai.tool.description",
  "td.prompt.variables",
  "process.command_line",
  "process.working_directory",
  // The paths that the pi, omp, and Cursor integrations send outside their capture settings.
  "pi.cwd",
  "omp.cwd",
  "cursor.workspace",
  "cursor.file_path",
  "google_genai.response.grounding_metadata",
  "google_genai.response.url_context_metadata",
  "google_genai.response.block_reason_message",
  "ai.prompt",
  "ai.prompt.messages",
  "ai.prompt.tools",
  "ai.schema",
  "ai.toolCall.args",
  "ai.toolCall.result",
  "ai.response.text",
  "ai.response.object",
  "ai.response.toolCalls",
  "ai.response.reasoning",
  "ai.response.files",
  "ai.response.providerMetadata",
  "ai.value",
  "ai.values",
  "ai.embedding",
  "ai.embeddings",
  "ai.documents",
  "ai.ranking",
  "ai.evaluation.questions",
  "ai.evaluation.state",
  "ai.evaluation.answers",
]);

/** An exception's text can echo the input or the output, as with the SDK's own capture flags. */
export const EXCEPTION_CONTENT_KEYS = ["exception.message", "exception.stacktrace"] as const;

const TOOL_DEFINITIONS_KEY = "gen_ai.tool.definitions";

export interface CapturePolicy {
  /** The order of a request that is being sent, which `observe` takes with its response. */
  sent(): number;
  /**
   * Reads the answer of an OTLP response to the request of order `sent`. An answer to a request
   * sent before the one whose answer applies is stale and is ignored. A success without the
   * header comes from an ingest that does not send it and applies capture itself, so content may
   * go. So does the probe's empty payload 400 from such an ingest, which `olderIngestProbe`
   * marks; any other 400 to the probe leaves the answer unknown.
   */
  observe(res: Response, sent: number, olderIngestProbe?: boolean): void;
  /**
   * Whether an export may carry content. The first export runs `probe` and the exports that
   * start meanwhile wait for it too. A failed probe is not repeated: content stays out until the
   * response of an export gives the answer, so a refused key or an outage does not double each
   * export.
   */
  allows(probe: () => Promise<void>): Promise<boolean>;
}

export function createCapturePolicy(): CapturePolicy {
  let capture: boolean | undefined;
  let probing: Promise<void> | undefined;
  let sentCount = 0;
  let answeredBy = -1;

  return {
    sent: () => sentCount++,
    observe(res, sent, olderIngestProbe = false) {
      const header = res.headers.get(CAPTURE_HEADER)?.trim().toLowerCase();
      const answer =
        header === "on" || header === "off"
          ? header === "on"
          : res.ok || olderIngestProbe
            ? true
            : undefined;

      if (answer === undefined || sent < answeredBy) return;
      capture = answer;
      answeredBy = sent;
    },
    async allows(probe) {
      if (capture !== undefined) return capture;
      probing ??= probe().catch(() => {});
      await probing;

      return capture ?? false;
    },
  };
}

type ContentRecord = {
  readonly attributes: Readonly<Record<string, unknown>>;
  readonly events?: readonly {
    readonly name: string;
    readonly attributes?: Readonly<Attributes>;
  }[];
};

/**
 * The record without its content attributes, marked with CAPTURE_OMITTED_ATTRIBUTE, or the record
 * itself when it holds none. Ended records are shared with the host's other processors, so the
 * result is a copy whose prototype keeps the record's other fields and methods.
 */
export function withoutContent<T extends ContentRecord>(record: T): T {
  let changed = false;
  const attributes: Record<string, unknown> = {};

  for (const [key, value] of Object.entries(record.attributes)) {
    if (CONTENT_KEYS.has(key) || isExceptionContent(key)) {
      changed = true;
      continue;
    }

    if (key === TOOL_DEFINITIONS_KEY && value !== undefined) {
      const names = toolDefinitionNames(value as AttributeValue);

      if (names !== value) changed = true;

      if (names !== undefined) attributes[key] = names;
      continue;
    }

    attributes[key] = value;
  }

  const events = record.events?.map((event) => {
    if (!event.attributes || !EXCEPTION_CONTENT_KEYS.some((key) => key in event.attributes!)) {
      return event;
    }
    changed = true;
    const kept = { ...event.attributes };

    for (const key of EXCEPTION_CONTENT_KEYS) delete kept[key];

    return { ...event, attributes: kept };
  });

  if (!changed) return record;
  attributes[CAPTURE_OMITTED_ATTRIBUTE] = "project";

  return Object.create(record, {
    attributes: { value: attributes, enumerable: true },
    ...(events && { events: { value: events, enumerable: true } }),
  }) as T;
}

/** A log record of an exception holds its text as attributes. */
function isExceptionContent(key: string): boolean {
  return (EXCEPTION_CONTENT_KEYS as readonly string[]).includes(key);
}

/**
 * Each listed tool's type and name, as JSON text, which is what a span keeps of
 * `gen_ai.tool.definitions` with input capture off. The list is JSON text, or an array of one
 * JSON text per tool. Undefined for another value or a list with no names, which leaves the
 * attribute out.
 */
export function toolDefinitionNames(value: AttributeValue): string | undefined {
  const definitions = toolList(value);

  if (definitions === undefined) return undefined;

  const names = definitions.flatMap((definition: unknown) => {
    if (typeof definition !== "object" || definition === null) return [];
    // OpenAI's Chat Completions form nests the name under `function`.
    const {
      type,
      name,
      function: fn,
    } = definition as {
      type?: unknown;
      name?: unknown;
      function?: { name?: unknown } | null;
    };
    const nested = typeof fn === "object" && fn !== null ? fn.name : undefined;
    const named = typeof name === "string" ? name : nested;
    const kept: { type?: string; name?: string } = {};

    if (typeof type === "string") kept.type = type;

    if (typeof named === "string") kept.name = named;

    return Object.keys(kept).length > 0 ? [kept] : [];
  });

  return names.length > 0 ? JSON.stringify(names) : undefined;
}

export function toolList(value: AttributeValue): unknown[] | undefined {
  try {
    if (typeof value === "string") {
      const parsed: unknown = JSON.parse(value);

      return Array.isArray(parsed) ? parsed : undefined;
    }

    if (Array.isArray(value) && value.every((item) => typeof item === "string")) {
      return value.map((item) => JSON.parse(item as string) as unknown);
    }
  } catch {
    // Not JSON: no names to keep.
  }

  return undefined;
}
