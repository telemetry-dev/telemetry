import { Api, VERSION } from "./api.ts";
import { grantedScopes, login, logout, PAYLOADS_SCOPE } from "./auth.ts";
import { CliError, EXIT, notSignedIn, payloadsNotAllowed, usageError } from "./errors.ts";
import { BIN, INSTALL } from "./invocation.ts";
import { printMark } from "./mark.ts";
import {
  DEFAULT_SERVER,
  loadSession,
  type Project,
  serverUrl,
  type Session,
  updateSession,
} from "./session.ts";
import {
  ADDRESS,
  type Cell,
  clean,
  type Column,
  DASH,
  displayWidth,
  formatAge,
  formatCost,
  formatCount,
  formatDuration,
  formatInteger,
  formatPercent,
  fit,
  formatTimestamp,
  oneLine,
  outputWidth,
  type Paint,
  reportStatus,
  shellQuote,
  shellWords,
  style,
  table,
} from "./terminal.ts";
import { cachedLatestVersion } from "./update.ts";
import type {
  Finding,
  FindingPage,
  LogList,
  PayloadPage,
  ProjectList,
  SessionPage,
  Span,
  TraceDetailPage,
  TracePage,
  UsageSummary,
  UsageTotals,
  Window,
} from "./tools.ts";

export type Values = Record<string, string | boolean | undefined>;

export type Context = {
  readonly values: Values;
  readonly positionals: readonly string[];
  /** The command line as typed after `telemetry`, to suggest the next page. */
  readonly argv: readonly string[];
};

export const TAGLINE = "Traces, sessions, logs, and AI usage from your terminal.";

const out = (text = "") => process.stdout.write(`${text}\n`);
const note = (text = "") => process.stderr.write(`${text}\n`);

/**
 * JSON for scripts and agents. JSON.stringify escapes C0 controls but not C1 controls
 * or bidirectional overrides, which some terminals act on, or the line and paragraph
 * separators some line readers split on, so those are escaped too.
 */
export const jsonText = (value: unknown, indent?: number) =>
  JSON.stringify(value, null, indent).replace(
    /[\u0080-\u009f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]/g,
    (char) => `\\u${char.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );

const printJson = (value: unknown) => out(jsonText(value, 2));

const json = (context: Context) => context.values.json === true;

const string = (context: Context, name: string) => {
  const value = context.values[name];

  return typeof value === "string" && value !== "" ? value : undefined;
};

const signedInSession = async () => {
  const session = await loadSession(serverUrl());

  if (!session.tokens) throw notSignedIn();

  return session;
};

/** Runs `work` with an API client and closes it afterwards. */
const withApi = async <A>(work: (api: Api, session: Session) => Promise<A>) => {
  const session = await signedInSession();
  const api = new Api(session);

  try {
    return await work(api, session);
  } finally {
    await api.close();
  }
};

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

// Any workspace member can name a project, so a name is captured text like any other.
const toProject = (project: ProjectList["projects"][number]): Project => ({
  id: oneLine(project.id),
  name: oneLine(project.name),
});

const projectNames = (projects: ProjectList["projects"]) =>
  projects.map((project) => oneLine(project.name)).join(", ");

const matchProject = (projects: ProjectList["projects"], wanted: string): Project => {
  const byId = projects.find((project) => project.id === wanted);

  if (byId) return toProject(byId);

  const byName = projects.filter(
    (project) => oneLine(project.name).toLowerCase() === wanted.toLowerCase(),
  );

  if (byName.length === 1) return toProject(byName[0]!);

  const names = projectNames(projects);

  if (byName.length > 1) {
    throw usageError(
      `Several projects are named "${wanted}". Pass its id instead: ${BIN} projects`,
      { code: "project_ambiguous", hint: `${BIN} projects` },
    );
  }

  throw usageError(`No project "${wanted}" in this workspace. Projects: ${names || "none"}.`, {
    code: "project_not_found",
    hint: `${BIN} projects`,
  });
};

/**
 * The project a command reads: --project, then TELEMETRY_DEV_PROJECT, then the default
 * set with `telemetry use`, then the workspace's only project.
 */
const resolveProject = async (api: Api, context: Context): Promise<Project> => {
  const wanted =
    string(context, "project") ?? (process.env.TELEMETRY_DEV_PROJECT?.trim() || undefined);

  if (!wanted && api.session.project) return api.session.project;

  if (wanted && UUID.test(wanted)) return { id: wanted, name: wanted };

  const { projects } = await api.call<ProjectList>("list_projects", {}, "Finding projects");

  if (wanted) return matchProject(projects, wanted);

  if (projects.length === 1) return toProject(projects[0]!);

  if (projects.length === 0)
    throw new CliError(`This workspace has no projects yet. Create one at ${api.session.server}`, {
      code: "no_projects",
    });

  throw usageError(
    `Choose a project with --project <name>, or set a default with ${BIN} use <name>. Projects: ${projectNames(projects)}.`,
    { code: "project_required", hint: `${BIN} projects` },
  );
};

const limit = (context: Context, maximum = 50) => {
  const value = string(context, "limit");

  if (value === undefined) return undefined;

  const parsed = Number(value);

  if (!Number.isInteger(parsed) || parsed < 1 || parsed > maximum) {
    throw usageError(`--limit must be a whole number from 1 to ${maximum}.`);
  }

  return parsed;
};

const choice = <T extends string | number>(
  context: Context,
  name: string,
  map: Readonly<Record<string, T>>,
) => {
  const value = string(context, name);

  if (value === undefined) return undefined;

  const key = value.toLowerCase();

  if (!Object.hasOwn(map, key))
    throw usageError(`--${name} must be one of: ${Object.keys(map).join(", ")}.`);

  return map[key]!;
};

const DAYS = { "7d": 7, "30d": 30, "90d": 90 } as const;

// As telemetry.dev reads them: a duration back from the server's clock, or an RFC 3339 time.
const DURATION = /^[1-9]\d{0,4}[mhd]$/;
const TIME =
  /^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2})(?::(\d{2})(\.\d{1,9})?)?(Z|([+-])(\d{2}):(\d{2}))?)?$/;

const pad = (value: number, width = 2) => String(value).padStart(width, "0");

/** A time to send, and the instant it names when that doesn't depend on the server's clock. */
type Time = { readonly sent: string; readonly instant?: number };

/**
 * --since or --until as telemetry.dev takes it. A duration and a time with a zone go as
 * typed, so the server's clock resolves the duration. A date or a time without a zone is
 * read in this machine's zone and sent with its offset that day; a date means the start
 * of that local day. Undefined when the option is absent, or for `--until now`.
 */
const timeOption = (context: Context, name: "since" | "until"): Time | undefined => {
  const value = string(context, name);

  if (value === undefined || (name === "until" && value === "now")) return undefined;

  if (DURATION.test(value)) return { sent: value };

  const invalid = () =>
    usageError(
      `--${name} must be a duration such as 30m, 2h, or 7d, a date such as 2026-10-30, or a time such as 2026-10-30T14:00 or 2026-10-30T14:00:00Z${name === "until" ? ", or now" : ""}, not "${value}".`,
    );
  const match = TIME.exec(value);

  if (!match) throw invalid();

  const [, year, month, day, hour = "0", minute = "0", second, fraction = "", zone, sign] = match;
  const [y, mo, d, h, mi, s, zoneHours, zoneMinutes] = [
    year,
    month,
    day,
    hour,
    minute,
    second ?? "0",
    match[10] ?? "0",
    match[11] ?? "0",
  ].map(Number) as [number, number, number, number, number, number, number, number];
  const ms = Number(fraction.slice(1, 4).padEnd(3, "0"));

  // RFC 3339 has seconds whenever it has a zone.
  if (
    h > 23 ||
    mi > 59 ||
    s > 59 ||
    zoneHours > 15 ||
    zoneMinutes > 59 ||
    (zone !== undefined && second === undefined)
  )
    throw invalid();

  if (zone !== undefined) {
    const utc = new Date(Date.UTC(y, mo - 1, d, h, mi, s, ms));
    const offset = (sign === "-" ? -1 : 1) * (zoneHours * 60 + zoneMinutes);

    // Date.UTC rolls 2026-02-30 over to March, and reads years below 100 as 19xx.
    if (utc.getUTCFullYear() !== y || utc.getUTCMonth() !== mo - 1 || utc.getUTCDate() !== d)
      throw invalid();

    return { sent: value, instant: utc.getTime() - offset * 60_000 };
  }

  // The Date constructor applies the offset in force at that local time, so a DST change
  // that day is handled; a time the clocks skip moves forward past the gap.
  const local = new Date(y, mo - 1, d, h, mi, s, ms);

  if (local.getFullYear() !== y || local.getMonth() !== mo - 1 || local.getDate() !== d)
    throw invalid();

  const offset = -Math.round(local.getTimezoneOffset());
  const clock = `${pad(local.getHours())}:${pad(local.getMinutes())}:${pad(local.getSeconds())}${ms ? `.${pad(ms, 3)}` : ""}`;
  const zoneText = `${offset < 0 ? "-" : "+"}${pad(Math.floor(Math.abs(offset) / 60))}:${pad(Math.abs(offset) % 60)}`;

  return { sent: `${year}-${month}-${day}T${clock}${zoneText}`, instant: local.getTime() };
};

/**
 * The --since and --until a command sends, checked before any call. --range is the older
 * way to choose a window, so it can't be combined with them.
 */
const timeWindow = (context: Context) => {
  const since = timeOption(context, "since");
  const until = timeOption(context, "until");

  if (string(context, "range") !== undefined && (since || until))
    throw usageError("--range can't be combined with --since or --until. Use one or the other.");

  if (
    since?.instant !== undefined &&
    until?.instant !== undefined &&
    since.instant >= until.instant
  ) {
    throw usageError(
      `--since must be earlier than --until: ${string(context, "since")} is not before ${string(context, "until")}.`,
    );
  }

  return {
    args: { since: since?.sent, until: until?.sent },
    flags: [...(since ? ["since"] : []), ...(until ? ["until"] : [])],
  };
};

/**
 * Fails when the result lacks `key`, which telemetry.dev adds to answer `flags`. A server
 * from before them drops arguments it doesn't know and returns results without them, so
 * the CLI says so rather than print a list that looks filtered, or page 1 again.
 */
const requireSupport = (
  result: object,
  key: string,
  flags: readonly string[],
  alternative?: string,
) => {
  if (flags.length === 0 || Object.hasOwn(result, key)) return;

  throw unsupported(flags, alternative);
};

/** `ignored` says the server would have answered without the flags; one that refused them didn't. */
const unsupported = (flags: readonly string[], alternative?: string, ignored = true) => {
  const named = flags.map((flag) => `--${flag}`);
  const list =
    named.length === 1
      ? named[0]
      : `${named.slice(0, -1).join(", ")}${named.length > 2 ? "," : ""} and ${named.at(-1)}`;
  const them = named.length === 1 ? "it" : "them";

  return new CliError(
    `This telemetry.dev deployment doesn't support ${list} yet${ignored ? ` and would have ignored ${them}` : ""}. Run the command without ${them}${alternative ? `, or ${alternative}` : ""}.`,
    { code: "server_unsupported" },
  );
};

// Added to search_traces together, after windows.
const AGENT_AND_TOOL: readonly string[] = ["agent", "tool"];

/**
 * A server that refuses arguments it doesn't know answers with its MCP SDK's own text and no
 * error code, such as "…: agent: Expected no excess property", naming only the first. When it
 * names agent or tool, it has neither, so each of them that was sent is refused.
 */
const refusedArguments = (error: unknown, sent: readonly string[]) => {
  if (!(error instanceof CliError) || error.code !== "tool_error") return [];

  const named = [...error.message.matchAll(/(\w+): Expected no excess property/g)].map(
    (match) => match[1],
  );

  return named.some((name) => name !== undefined && AGENT_AND_TOOL.includes(name))
    ? sent.filter((name) => AGENT_AND_TOOL.includes(name))
    : [];
};

/** The window a list covers, in this machine's zone, such as "from Oct 30 09:00:00 to …". */
const windowText = (window: Window) =>
  `from ${formatTimestamp(window.since)} to ${formatTimestamp(window.until)}`;

/**
 * Says on stderr when the project's retention cut the --since asked for. Without --since a
 * window can start at the retention by default, which needs no note.
 */
const noteCapped = (context: Context, window: Window | undefined) => {
  if (json(context) || string(context, "since") === undefined || !window?.capped_by_retention)
    return;

  note(
    style.dim(
      `\nThis project keeps data from ${formatTimestamp(window.since)} on, so the window starts there.`,
      process.stderr,
    ),
  );
};

/**
 * A telemetry command to suggest, quoted for this shell, that keeps this command's
 * project so it reads the same one when pasted. Option values are joined with `=`, so a
 * value starting with `-` isn't read as an option. Undefined when an id starts with `-`,
 * a value holds characters the terminal line can't show as they are, or the shell has
 * no quoting for one, since the printed command would then name something else.
 */
const suggestion = (
  context: Context,
  command: string,
  ids: readonly string[],
  options: Readonly<Record<string, string>> = {},
) => {
  const project = string(context, "project");
  const values = { ...options, ...(project ? { project } : {}) };
  const shown = (text: string) => clean(text) === text && !/[\n\t]/.test(text);

  if (ids.some((id) => id.startsWith("-") || !shown(id))) return undefined;

  if (!Object.values(values).every(shown)) return undefined;

  const args = [
    command,
    ...ids,
    ...Object.entries(values).map(([name, value]) => `--${name}=${value}`),
  ];

  const words = shellWords(args);

  return words === undefined ? undefined : `${BIN} ${words}`;
};

const labelled = (label: string, command: string | undefined) =>
  command === undefined ? undefined : `${label}: ${command}`;

/** Prints likely next commands as one dim block on stderr, never with --json. */
const suggest = (context: Context, ...lines: (string | undefined)[]) => {
  const shown = lines.filter((line): line is string => line !== undefined);

  if (json(context) || shown.length === 0) return;

  note(style.dim(`\n${shown.join("\n")}`, process.stderr));
};

/** The same command with the next page's cursor. */
const nextPage = (context: Context, cursor: string | null) => {
  if (!cursor) return undefined;

  const kept: string[] = [];

  for (let index = 0; index < context.argv.length; index += 1) {
    const arg = context.argv[index]!;

    if (arg === "--cursor") {
      index += 1;
      continue;
    }

    if (arg.startsWith("--cursor=")) continue;
    kept.push(arg);
  }

  // A cursor is base64url, which can start with `-`.
  const command = shellWords([...kept, `--cursor=${cursor}`].map(clean));

  // Still say there is more when no quoting keeps the command as typed. The cursor is
  // plain base64url, so it reads the same in every shell.
  return command === undefined
    ? `More: run the same command with --cursor=${clean(cursor)}`
    : `More: ${BIN} ${command}`;
};

const statusCell = (status: string): Cell =>
  status === "error" ? { text: "error", paint: style.red } : { text: "ok", paint: style.green };

const tokens = (input: number | null, output: number | null) =>
  input === null && output === null ? null : (input ?? 0) + (output ?? 0);

const dim: Paint = style.dim;

const nothing = (what: string) => note(style.dim(what, process.stderr));

export async function home() {
  const session = await loadSession(serverUrl());
  const signedIn = Boolean(session.tokens);

  out();
  await printMark(TAGLINE, { animate: !signedIn });
  out();

  if (!signedIn) {
    out(`Get started: ${style.bold(`${BIN} login`)}`);
    out(style.dim(`Then run ${BIN} --help to see every command.`));
    if (INSTALL) out(style.dim(`To run it as telemetry, install it: ${INSTALL}`));
    out();

    return;
  }

  const who = session.email ? `Signed in as ${style.bold(oneLine(session.email))}` : "Signed in";
  const project = session.project ? ` · project ${style.bold(oneLine(session.project.name))}` : "";
  out(`${who}${project}`);
  out();

  // TELEMETRY_DEV_PROJECT, when set, picks the project for every command.
  if (!session.project && !process.env.TELEMETRY_DEV_PROJECT?.trim()) {
    out(
      `No default project. To set one: ${style.bold(`${BIN} projects`)}, then ${style.bold(`${BIN} use <name>`)}`,
    );
    out();
  }

  const suggestions: [string, string][] = [
    [`${BIN} traces --errors`, "Recent failed runs"],
    [`${BIN} trace <id>`, "A run's spans, timing, and logs"],
    [`${BIN} sessions`, "Conversations and agent runs"],
    [`${BIN} usage`, "Requests, tokens, and cost"],
    [`${BIN} logs --level error`, "Recent error logs"],
  ];

  const width = Math.max(...suggestions.map(([command]) => command.length));

  for (const [command, summary] of suggestions)
    out(`  ${command.padEnd(width)}  ${style.dim(summary)}`);
  out();
  out(style.dim(`Run ${BIN} --help for every command.`));
  if (INSTALL) out(style.dim(`To run it as telemetry, install it: ${INSTALL}`));
  out();
}

export async function loginCommand(context: Context) {
  const server = serverUrl();
  const session = await loadSession(server);
  const stream = process.stderr;
  const asJson = json(context);

  const finish = typeof context.values.finish === "string" ? context.values.finish : undefined;

  if (process.stderr.isTTY && finish === undefined && !asJson) {
    stream.write("\n");
    await printMark(TAGLINE, { animate: true, stream });
    stream.write("\n");
  }

  let authorizationUrl = "";

  const result = await login({
    session,
    browser: context.values["no-browser"] !== true,
    // A program reading JSON can't wait for a person, so it gets the link to pass on.
    defer: asJson,
    finish,
    onAuthorizationUrl: (url, opened) => {
      authorizationUrl = url.href;

      if (asJson) return;

      note(
        opened
          ? "Opening your browser to sign in to telemetry.dev."
          : "Open this link in a browser to sign in to telemetry.dev:",
      );
      note(opened ? style.dim(`If it doesn't open, visit: ${url.href}`, stream) : url.href);
      note();
    },
    onWaiting: () => {
      reportStatus("blocked", "auth");
      note(style.dim("Waiting for you to choose a workspace and select Allow…", stream));
    },
  }).catch((error: unknown) => {
    if (!asJson) reportStatus("error");
    throw error;
  });

  if (result.status === "pending") {
    if (asJson) {
      printJson({
        status: "pending",
        authorization_url: authorizationUrl,
        next: `${BIN} login --finish ${ADDRESS}`,
      });

      return;
    }

    note(
      "After you select Allow, the browser opens an http://127.0.0.1 address that doesn't load. Copy the whole address and run:",
    );
    note();
    note(`  ${BIN} login --finish ${ADDRESS}`);

    return;
  }

  const signedIn = result.session;

  if (!asJson) reportStatus("done");

  // The sign-in is saved by now, so a failed lookup leaves the project unset rather than
  // failing a sign-in that worked.
  const api = new Api(signedIn);
  let projects: ProjectList["projects"] | undefined;
  let lookupFailure: CliError | undefined;

  try {
    ({ projects } = await api.call<ProjectList>("list_projects", {}, "Loading projects"));
  } catch (error) {
    if (!(error instanceof CliError)) throw error;

    lookupFailure = error;
  } finally {
    await api.close();
  }

  // Signing in again, such as after the sign-in expired, keeps the default project when
  // the chosen workspace still has it.
  const kept = projects?.find(({ id }) => id === session.project?.id);
  const chosen = kept ?? (projects?.length === 1 ? projects[0] : undefined);

  if (chosen) {
    const project = toProject(chosen);

    signedIn.project = project;
    await updateSession(signedIn.server, (saved) => ({ ...saved, project }));
  }

  if (asJson) {
    printJson({ status: "signed_in", ...(await sessionJson(signedIn)) });

    return;
  }

  note();
  note(
    `${style.green("✓", stream)} Signed in${signedIn.email ? ` as ${style.bold(signedIn.email, stream)}` : ""}`,
  );

  if (!grantedScopes(signedIn).has(PAYLOADS_SCOPE)) {
    note(
      style.dim(
        `  Captured prompts and outputs stay hidden. Sign in again and allow them to use ${BIN} payload.`,
        stream,
      ),
    );
  }

  if (lookupFailure) {
    note(style.dim(`  Couldn't load your projects: ${oneLine(lookupFailure.message)}`, stream));
    note(style.dim(`  Run ${BIN} projects to list them.`, stream));
  } else if (signedIn.project) {
    note(`  Project ${style.bold(signedIn.project.name, stream)}`);
    note();
    note(`Try ${style.bold(`${BIN} traces`, stream)} or ${style.bold(`${BIN} usage`, stream)}.`);
  } else if (projects && projects.length > 1) {
    note(`  ${projects.length} projects: ${projectNames(projects)}`);
    note();
    note(
      `Choose a default: ${style.bold(`${BIN} use ${shellQuote(toProject(projects[0]!).name) ?? "<name>"}`, stream)}`,
    );
  } else {
    note(`  This workspace has no projects yet. Create one at ${signedIn.server}`);
  }

  if (INSTALL) note(style.dim(`To run it as telemetry, install it: ${INSTALL}`, stream));
}

export async function logoutCommand(context: Context) {
  const session = await loadSession(serverUrl());

  if (!session.tokens) {
    if (json(context)) {
      printJson({ was_signed_in: false, revoked: null });

      return;
    }

    note("You're not signed in.");

    return;
  }

  const { revoked } = await logout(session);

  if (json(context)) {
    printJson({ was_signed_in: true, revoked });

    return;
  }

  note(
    `${style.green("✓", process.stderr)} Signed out${session.email ? ` of ${session.email}` : ""}.`,
  );

  if (!revoked)
    note(
      style.dim(
        `The server didn't confirm the sign-out, so the sign-in may still work elsewhere. To end it, disconnect the CLI in account settings at ${session.server}.`,
        process.stderr,
      ),
    );
}

/** What `status --json` and `login --json` say about a sign-in and this CLI. */
const sessionJson = async (session: Session) => ({
  signed_in: Boolean(session.tokens),
  // Whether telemetry.dev confirmed signed_in, rather than only the saved sign-in.
  sign_in_verified: true,
  server: session.server,
  email: session.email ?? null,
  project: session.project ?? null,
  payloads_allowed: grantedScopes(session).has(PAYLOADS_SCOPE),
  cli_version: VERSION,
  latest_cli_version: await cachedLatestVersion(),
});

export async function statusCommand(context: Context) {
  const server = serverUrl();
  const session = await loadSession(server);
  const scopes = grantedScopes(session);

  // Saved tokens can have expired, been revoked, or belong to a workspace the account
  // left, so one call checks them. A failure for another reason, such as no network,
  // leaves the sign-in reported as saved.
  let refused: CliError | undefined;
  let unchecked: CliError | undefined;

  if (session.tokens) {
    const api = new Api(session);

    try {
      await api.call<ProjectList>("list_projects", {}, "Checking sign-in");
    } catch (error) {
      if (!(error instanceof CliError)) throw error;

      if (error.exitCode === EXIT.auth) refused = error;
      else unchecked = error;
    } finally {
      await api.close();
    }
  }

  const signedIn = Boolean(session.tokens) && !refused;

  if (json(context)) {
    printJson({
      ...(await sessionJson(session)),
      signed_in: signedIn,
      sign_in_verified: !unchecked,
    });
  } else if (refused) {
    out(refused.message);
  } else if (session.tokens) {
    out(
      `${style.green("✓")} Signed in${session.email ? ` as ${style.bold(oneLine(session.email))}` : ""}`,
    );
    out(
      `  Project   ${session.project ? oneLine(session.project.name) : style.dim(`none set · ${BIN} use <name>`)}`,
    );
    out(
      `  Payloads  ${scopes.has(PAYLOADS_SCOPE) ? "allowed" : style.dim("not allowed · sign in again to allow")}`,
    );

    if (server !== DEFAULT_SERVER) out(`  Server    ${server}`);

    if (unchecked) {
      note(style.dim(`Couldn't check the sign-in: ${oneLine(unchecked.message)}`, process.stderr));
    }
  } else {
    out(`Not signed in. Run ${style.bold(`${BIN} login`)}.`);
  }

  if (!signedIn) process.exitCode = EXIT.auth;
}

export async function projectsCommand(context: Context) {
  await withApi(async (api, session) => {
    const result = await api.call<ProjectList>("list_projects", {}, "Loading projects");

    if (json(context)) return printJson(result);

    if (result.projects.length === 0) return nothing("This workspace has no projects yet.");

    out(
      table(
        [
          { header: "" },
          { header: "NAME", flex: true },
          { header: "ID" },
          { header: "RETENTION", align: "right" },
          { header: "CREATED" },
        ],
        result.projects.map((project) => [
          project.id === session.project?.id ? { text: "●", paint: style.green } : "",
          oneLine(project.name),
          { text: oneLine(project.id), paint: dim },
          `${project.retention_days}d`,
          formatAge(project.created_at),
        ]),
      ),
    );
  });
}

export async function useCommand(context: Context) {
  const wanted = context.positionals[0];

  if (!wanted) throw usageError(`Name the project to use: ${BIN} use <name|id>`);

  await withApi(async (api, session) => {
    const { projects } = await api.call<ProjectList>("list_projects", {}, "Finding project");
    const project = matchProject(projects, wanted);

    await updateSession(session.server, (saved) => ({ ...saved, project }));

    if (json(context)) return printJson({ project });

    note(
      `${style.green("✓", process.stderr)} Default project is now ${style.bold(project.name, process.stderr)}.`,
    );
  });
}

const QUICKSTART_URL = "https://telemetry.dev/docs/quickstart";

// A server from before windows would ignore these, so the result must have a window. A server
// with windows but without agent and tool refuses those two (refusedArguments).
const TRACE_FILTERS = [
  "framework",
  "service",
  "model",
  "provider",
  "operation",
  "agent",
  "tool",
] as const;

export async function tracesCommand(context: Context) {
  const window = timeWindow(context);
  const filters = Object.fromEntries(TRACE_FILTERS.map((name) => [name, string(context, name)]));

  await withApi(async (api) => {
    const project = await resolveProject(api, context);

    const sentFilters = TRACE_FILTERS.filter((name) => filters[name] !== undefined);

    const page = await api
      .call<TracePage>(
        "search_traces",
        {
          project_id: project.id,
          name_contains: string(context, "name"),
          status: context.values.errors ? "error" : undefined,
          environment: string(context, "env"),
          session_id: string(context, "session"),
          user_id: string(context, "user"),
          ...filters,
          ...window.args,
          limit: limit(context),
          cursor: string(context, "cursor"),
        },
        "Searching traces",
      )
      .catch((error: unknown) => {
        const refused = refusedArguments(error, sentFilters);

        throw refused.length > 0 ? unsupported(refused, undefined, false) : error;
      });

    requireSupport(page, "window", [...window.flags, ...sentFilters]);

    if (json(context)) return printJson(page);

    if (page.traces.length === 0) {
      const narrowed =
        window.flags.length > 0 ||
        sentFilters.length > 0 ||
        ["name", "env", "session", "user", "cursor"].some((name) => string(context, name)) ||
        context.values.errors === true;

      // Right after sign-in, the first traces command often finds a project with no
      // traces sent yet, and the next step is setting up the SDK, not a wider search.
      // Without --env, telemetry.dev leaves out experiment runs, which may be all there is.
      nothing(
        !narrowed
          ? `No traces in ${project.name} outside experiments, which --env experiment lists. To send some, see ${QUICKSTART_URL}`
          : window.flags.length > 0 && page.window
            ? `No traces match ${windowText(page.window)}.`
            : "No traces match.",
      );

      return noteCapped(context, page.window);
    }

    out(
      table(
        [
          { header: "ID" },
          { header: "NAME", flex: true },
          { header: "STATUS" },
          { header: "DURATION", align: "right" },
          { header: "TOKENS", align: "right" },
          { header: "COST", align: "right" },
          { header: "MODEL" },
          { header: "STARTED" },
        ],
        page.traces.map((trace) => [
          { text: oneLine(trace.id), paint: dim },
          oneLine(trace.name),
          statusCell(trace.status),
          formatDuration(trace.duration_ms),
          formatCount(tokens(trace.input_tokens, trace.output_tokens)),
          formatCost(trace.cost_usd),
          oneLine(trace.models.join(", ")) || DASH,
          formatAge(trace.started_at),
        ]),
      ),
    );

    noteCapped(context, page.window);

    const failure = page.traces.find((trace) => trace.status === "error");

    suggest(
      context,
      failure
        ? labelled("Inspect the newest failure", suggestion(context, "trace", [failure.id]))
        : labelled("Inspect the newest trace", suggestion(context, "trace", [page.traces[0]!.id])),
      nextPage(context, page.next_cursor),
    );
  });
}

const RANGE_HOURS = { "24h": 24, "72h": 72, "7d": 168, "30d": 720 } as const;

/** A hint naming only the --range values wider than this search's. */
const widerRanges = (hours: number = RANGE_HOURS["24h"]) => {
  const wider = (["7d", "30d"] as const)
    .filter((name) => RANGE_HOURS[name] > hours)
    .map((name) => `--range ${name}`);

  return wider.length === 0 ? "" : ` Widen the window with ${wider.join(" or ")}.`;
};

export async function sessionsCommand(context: Context) {
  const window = timeWindow(context);

  await withApi(async (api) => {
    const project = await resolveProject(api, context);
    const hours = choice(context, "range", RANGE_HOURS);

    const page = await api.call<SessionPage>(
      "search_sessions",
      {
        project_id: project.id,
        range_hours: hours,
        ...window.args,
        contains: string(context, "contains"),
        agent: string(context, "agent"),
        model: string(context, "model"),
        user_id: string(context, "user"),
        errors_only: context.values.errors === true ? true : undefined,
        limit: limit(context),
        cursor: string(context, "cursor"),
      },
      "Searching sessions",
    );

    requireSupport(page, "window", window.flags, "use --range");

    if (json(context)) return printJson(page);

    if (page.sessions.length === 0) {
      nothing(
        window.flags.length > 0 && page.window
          ? `No sessions match ${windowText(page.window)}.`
          : `No sessions match.${widerRanges(hours)}`,
      );

      return noteCapped(context, page.window);
    }

    out(
      table(
        [
          { header: "ID", flex: true },
          { header: "AGENT" },
          { header: "TRACES", align: "right" },
          { header: "ERRORS", align: "right" },
          { header: "TOKENS", align: "right" },
          { header: "COST", align: "right" },
          { header: "USER" },
          { header: "ACTIVE" },
        ],
        page.sessions.map((session) => [
          oneLine(session.id),
          oneLine(session.agent_name ?? "") || DASH,
          formatInteger(session.trace_count),
          session.error_trace_count > 0
            ? { text: formatInteger(session.error_trace_count), paint: style.red }
            : { text: "0", paint: dim },
          formatCount(tokens(session.input_tokens, session.output_tokens)),
          formatCost(session.cost_usd),
          oneLine(session.user_id ?? "") || DASH,
          formatAge(session.last_active_at),
        ]),
      ),
    );

    noteCapped(context, page.window);

    suggest(
      context,
      labelled(
        "List the most recent session's traces",
        suggestion(context, "traces", [], { session: page.sessions[0]!.id }),
      ),
      nextPage(context, page.next_cursor),
    );
  });
}

// The CLI stops at the end of the page that reaches this many spans or logs. It counts rows, not
// pages, because get_trace sends only the rows that fit in its result.
const MAX_TRACE_ROWS = 2_000;

// Bars are three-quarter blocks, like the bands of the mark, so stacked rows keep a gap.
const BAR = "▆";

/** A bar from `offset` for `duration` on a timeline `total` ms long, at least one column. */
const timelineBar = (offset: number, duration: number, total: number, width: number) => {
  if (total <= 0) return BAR;

  const start = Math.min(width - 1, Math.max(0, Math.round((offset / total) * width)));
  const length = Math.min(width - start, Math.max(1, Math.round((duration / total) * width)));

  return " ".repeat(start) + BAR.repeat(length);
};

const spanPaint = (span: Span): Paint =>
  span.status === "error"
    ? style.red
    : span.model
      ? style.cyan
      : span.tool_name
        ? style.yellow
        : style.dim;

type TreeRow = { span: Span; prefix: string };

/** Spans in tree order with their guide lines. A span whose parent is missing is a root. */
const spanTree = (spans: readonly Span[]): TreeRow[] => {
  const ids = new Set(spans.map((span) => span.id));
  const children = new Map<string | null, Span[]>();

  for (const span of spans) {
    const parent = span.parent_span_id && ids.has(span.parent_span_id) ? span.parent_span_id : null;
    children.set(parent, [...(children.get(parent) ?? []), span]);
  }

  const rows: TreeRow[] = [];
  const visited = new Set<string>();

  // An explicit stack: a deep agent loop could nest far past the call stack.
  const stack: { span: Span; guide: string; last: boolean; root: boolean }[] = (
    children.get(null) ?? []
  )
    .map((span) => ({ span, guide: "", last: true, root: true }))
    .reverse();

  while (stack.length > 0) {
    const { span, guide, last, root } = stack.pop()!;

    if (visited.has(span.id)) continue;
    visited.add(span.id);
    rows.push({ span, prefix: root ? "" : `${guide}${last ? "└─ " : "├─ "}` });

    const kids = children.get(span.id) ?? [];
    const childGuide = root ? "" : `${guide}${last ? "   " : "│  "}`;

    for (let index = kids.length - 1; index >= 0; index -= 1) {
      stack.push({
        span: kids[index]!,
        guide: childGuide,
        last: index === kids.length - 1,
        root: false,
      });
    }
  }

  return rows;
};

const spanLabel = (span: Span) => {
  const name = oneLine(span.name);
  const extras = [span.model, span.tool_name, span.agent_name]
    .filter((value): value is string => Boolean(value) && !name.includes(value!))
    .map(oneLine);

  return extras.length > 0 ? `${name}  ${extras.join(" · ")}` : name;
};

const levelPaint = (level: string): Paint =>
  level === "error" || level === "fatal"
    ? style.red
    : level === "warn"
      ? style.yellow
      : level === "debug"
        ? style.dim
        : (text) => text;

export async function traceCommand(context: Context) {
  const traceId = context.positionals[0];

  if (!traceId) throw usageError(`Name the trace to show: ${BIN} trace <trace-id>`);

  await withApi(async (api, session) => {
    const project = await resolveProject(api, context);
    let page = await api.call<TraceDetailPage>(
      "get_trace",
      { project_id: project.id, trace_id: traceId },
      "Loading trace",
    );
    const spans = [...page.spans];
    const logs = [...page.logs];

    while (page.next_cursor && spans.length < MAX_TRACE_ROWS && logs.length < MAX_TRACE_ROWS) {
      page = await api
        .call<TraceDetailPage>(
          "get_trace",
          { project_id: project.id, trace_id: traceId, cursor: page.next_cursor },
          `Loading spans (${spans.length} of ${page.span_count})`,
        )
        .catch((error: unknown) => {
          // The cursor came from the server, so a refused one means the server changed
          // between pages, not that the person passed a bad --cursor.
          if (error instanceof CliError && error.code === "invalid_cursor") {
            throw new CliError(
              "telemetry.dev stopped accepting this trace's pages while it loaded. Run the command again.",
              { code: "server_error", retryable: true },
            );
          }

          throw error;
        });
      spans.push(...page.spans);
      logs.push(...page.logs);
    }

    const complete = page.next_cursor === null;

    if (json(context)) {
      return printJson({
        trace: page.trace,
        span_count: page.span_count,
        log_count: page.log_count,
        complete,
        spans,
        logs,
      });
    }

    renderTrace(page, spans, logs);

    if (!complete) {
      note(
        style.dim(
          `\nShowing the first ${formatInteger(spans.length)} of ${formatInteger(page.span_count)} spans and ${formatInteger(logs.length)} of ${formatInteger(page.log_count)} logs. The CLI stops after ${formatInteger(MAX_TRACE_ROWS)} of either, and --json stops at the same point with complete: false.`,
          process.stderr,
        ),
      );
    }

    // The span list carries only the start of an error; payload reads all of it.
    const explained = failureCauses(spans).find((span) => span.error?.trim());

    suggest(
      context,
      explained && grantedScopes(session).has(PAYLOADS_SCOPE)
        ? labelled(
            "Read the full error",
            suggestion(context, "payload", [page.trace.id, explained.id], { field: "error" }),
          )
        : undefined,
    );
  });
}

/**
 * Failed spans with no failed child, in the order they started. Instrumentation marks
 * every span an exception passes through as failed, so these are where failures began.
 */
const failureCauses = (spans: readonly Span[]) => {
  const failed = spans.filter((span) => span.status === "error");
  const failedParents = new Set(failed.map((span) => span.parent_span_id));

  return failed
    .filter((span) => !failedParents.has(span.id))
    .sort((left, right) => Date.parse(left.started_at) - Date.parse(right.started_at));
};

// The Errors and Repeated sections each show this many rows, then a count of the rest.
const SECTION_ROWS = 5;

/** A section title like Logs, saying so when it covers only the spans read so far. */
const sectionTitle = (title: string, count: number, partialOf: number | undefined) =>
  style.bold(
    `${title} ${style.dim(`(${formatInteger(count)}${partialOf === undefined ? "" : ` in the first ${formatInteger(partialOf)} spans`})`)}`,
  );

const more = (count: number) =>
  count > SECTION_ROWS ? [style.dim(`  and ${formatInteger(count - SECTION_ROWS)} more`)] : [];

/** The first line of the span's error text, after its type unless the text starts with it. */
const errorSummary = (span: Span) => {
  const type = oneLine(span.error_type ?? "");
  const first =
    (span.error ?? "")
      .split(/\r\n|\r|\n/)
      .map(oneLine)
      .find(Boolean) ?? "";

  if (!first) return type || "error";

  return !type || first.startsWith(type) ? first : `${type}: ${first}`;
};

const PATH = " › ";

// On a narrow terminal the error text is cut to this many columns before any ancestor
// is dropped from the path, and is left out when fewer than ERROR_MIN columns remain.
const ERROR_ROOM = 30;
const ERROR_MIN = 8;
// The fewest columns worth giving the ancestors before leaving them out.
const ANCESTRY_MIN = 4;

/**
 * A failed span on one line: its ancestors, the span, and its error, fitted to `width`.
 * The span's full error text is in the tree below, so the path keeps priority.
 */
const failureLine = (span: Span, byId: ReadonlyMap<string, Span>, width: number) => {
  const ancestors: string[] = [];
  const seen = new Set([span.id]);
  let parent = span.parent_span_id ? byId.get(span.parent_span_id) : undefined;

  while (parent && !seen.has(parent.id)) {
    seen.add(parent.id);
    ancestors.push(spanLabel(parent));
    parent = parent.parent_span_id ? byId.get(parent.parent_span_id) : undefined;
  }

  ancestors.reverse();

  const leaf = spanLabel(span);
  const error = errorSummary(span);
  const room = width - 2;
  const errorWidth = displayWidth(error);
  const reserve = Math.min(errorWidth, ERROR_ROOM);
  // The root stays, so the path still says which agent or request it was under.
  const shortened = (dropped: number) =>
    dropped === 0 ? ancestors : [ancestors[0]!, "…", ...ancestors.slice(dropped + 1)];
  const fits = (dropped: number) =>
    displayWidth([...shortened(dropped), leaf].join(PATH)) + 2 + reserve <= room;
  let dropped = 0;

  // The fewest ancestors to drop, or all but the root when none fits. The first drop puts
  // "…" where an ancestor was, which can widen the path, so it is checked on its own; each
  // later drop removes a label and a separator, so a binary search finds the rest:
  // measuring each count in turn costs the depth squared on a deep trace.
  if (ancestors.length > 1 && !fits(0)) {
    let low = 1;
    dropped = ancestors.length - 1;

    while (low < dropped) {
      const middle = (low + dropped) >> 1;

      if (fits(middle)) dropped = middle;
      else low = middle + 1;
    }
  }

  const kept = shortened(dropped);

  // When even the shortened path is too wide, the ancestors are cut, not the failed span.
  const ancestry = kept.join(PATH);
  const ancestryRoom = room - displayWidth(leaf) - displayWidth(PATH);
  const lead =
    kept.length === 0
      ? ""
      : displayWidth(ancestry) <= ancestryRoom
        ? `${ancestry}${PATH}`
        : ancestryRoom >= ANCESTRY_MIN
          ? `${fit(ancestry, ancestryRoom)}${PATH}`
          : "";
  const path = fit(`${lead}${leaf}`, room);
  const painted = path === `${lead}${leaf}` ? `${style.dim(lead)}${leaf}` : path;
  const left = room - displayWidth(path) - 2;
  const shown = left >= Math.min(errorWidth, ERROR_MIN) ? `  ${style.red(fit(error, left))}` : "";

  return `  ${painted}${shown}`;
};

/** Milliseconds covered by at least one interval, so calls that overlap count once. */
const wallTime = (intervals: readonly (readonly [number, number])[]) => {
  let covered = 0;
  let reached = Number.NEGATIVE_INFINITY;

  for (const [start, end] of [...intervals].sort((left, right) => left[0] - right[0])) {
    if (end <= reached) continue;
    covered += end - Math.max(start, reached);
    reached = end;
  }

  return covered;
};

/**
 * Where a long trace went wrong and where its time went, above the span tree: failed
 * spans with their path, and operations that ran more than once.
 */
const traceSummary = (spans: readonly Span[], total: number, partialOf: number | undefined) => {
  const lines: string[] = [];
  const byId = new Map(spans.map((span) => [span.id, span]));
  const failed = failureCauses(spans);
  const only = failed.length === 1 ? failed[0] : undefined;
  // A root that failed with no message says nothing the header doesn't.
  const rootOnly =
    only !== undefined &&
    !only.error?.trim() &&
    !(only.parent_span_id && byId.has(only.parent_span_id));

  if (failed.length > 0 && !rootOnly) {
    lines.push(sectionTitle("Errors", failed.length, partialOf));

    for (const span of failed.slice(0, SECTION_ROWS))
      lines.push(failureLine(span, byId, outputWidth()));
    lines.push(...more(failed.length), "");
  }

  // Grouped by the label the span tree shows: the name with its model, tool, or agent.
  const groups = new Map<string, (readonly [number, number])[]>();

  for (const span of spans) {
    const start = Date.parse(span.started_at);

    if (!Number.isFinite(start)) continue;

    const label = spanLabel(span);
    const intervals = groups.get(label) ?? [];

    intervals.push([start, start + Math.max(0, span.duration_ms ?? 0)]);
    groups.set(label, intervals);
  }

  const repeated = [...groups]
    .filter(([, intervals]) => intervals.length > 1)
    .map(([label, intervals]) => ({ label, count: intervals.length, wall: wallTime(intervals) }))
    .sort((left, right) => right.wall - left.wall);

  if (repeated.length > 0) {
    lines.push(sectionTitle("Repeated", repeated.length, partialOf));

    // The empty first column indents the rows; its header line is dropped.
    const rows = table(
      [
        { header: "" },
        { header: "", flex: true },
        { header: "", align: "right" },
        { header: "", align: "right" },
        { header: "", align: "right" },
      ],
      repeated
        .slice(0, SECTION_ROWS)
        .map(({ label, count, wall }) => [
          "",
          label,
          `×${formatInteger(count)}`,
          formatDuration(wall),
          { text: total > 0 ? formatPercent((wall / total) * 100) : DASH, paint: dim },
        ]),
    );

    lines.push(...rows.split("\n").slice(1), ...more(repeated.length), "");
  }

  return lines;
};

/** The server's link, if it is a web address; the server's text is not trusted to be one. */
const dashboardLink = (url: string | undefined) => {
  const parsed = url && URL.canParse(url) ? new URL(url) : undefined;

  return parsed?.protocol === "https:" || parsed?.protocol === "http:" ? parsed.href : undefined;
};

function renderTrace(page: TraceDetailPage, spans: readonly Span[], logs: TraceDetailPage["logs"]) {
  const { trace } = page;
  const failed = trace.status === "error";
  const icon = failed ? style.red("✗") : style.green("✓");
  const errorType = failed && trace.error_type ? `  ${style.red(oneLine(trace.error_type))}` : "";

  out(`${icon} ${style.bold(oneLine(trace.name))}${errorType}`);

  const facts = [
    formatDuration(trace.duration_ms),
    trace.input_tokens !== null || trace.output_tokens !== null
      ? `${formatCount(tokens(trace.input_tokens, trace.output_tokens))} tokens`
      : null,
    trace.cost_usd !== null ? formatCost(trace.cost_usd) : null,
    trace.environment,
    trace.service_name,
    formatAge(trace.started_at),
  ].filter((fact): fact is string => Boolean(fact));

  out(`  ${facts.map(oneLine).join(style.dim(" · "))}`);

  const ids = [
    `trace ${oneLine(trace.id)}`,
    trace.session_id ? `session ${oneLine(trace.session_id)}` : null,
    trace.user_id ? `user ${oneLine(trace.user_id)}` : null,
  ].filter(Boolean);

  out(style.dim(`  ${ids.join("  ")}`));

  const link = dashboardLink(trace.url);

  if (link) out(style.dim(`  View: ${link}`));

  out();

  if (spans.length === 0) {
    nothing("This trace has no spans yet.");

    return;
  }

  const starts = spans.map((span) => Date.parse(span.started_at));
  const origin = Math.min(...starts);
  const end = Math.max(...spans.map((span, index) => starts[index]! + (span.duration_ms ?? 0)));
  const total = Math.max(end - origin, trace.duration_ms ?? 0);

  for (const line of traceSummary(
    spans,
    total,
    page.next_cursor === null ? undefined : spans.length,
  ))
    out(line);

  const terminal = process.stdout.isTTY === true;
  const timelineWidth = terminal ? Math.min(60, Math.max(16, outputWidth() - 72)) : 0;

  const columns: Column[] = [
    { header: "SPAN", flex: true },
    { header: "DURATION", align: "right" },
    { header: "TOKENS", align: "right" },
    terminal ? { header: "TIMELINE" } : { header: "START", align: "right" },
  ];

  const rows: (Cell | string)[][] = [];
  // Error text goes on its own line under the span, outside the columns, so a long
  // message never widens the table.
  const errors = new Map<number, string>();

  for (const { span, prefix } of spanTree(spans)) {
    const offset = Date.parse(span.started_at) - origin;
    const paint = spanPaint(span);
    const failedSpan = span.status === "error";
    const label = `${prefix}${spanLabel(span)}${failedSpan ? `  ✗ ${oneLine(span.error_type ?? "error")}` : ""}`;

    rows.push([
      { text: label, paint: failedSpan ? style.red : undefined },
      formatDuration(span.duration_ms),
      { text: formatCount(tokens(span.input_tokens, span.output_tokens)), paint: dim },
      terminal
        ? { text: timelineBar(offset, span.duration_ms ?? 0, total, timelineWidth), paint }
        : offset === 0
          ? "+0"
          : `+${formatDuration(offset)}`,
    ]);

    // The span id leads, so it survives a cut line: `payload` needs it to read the error.
    if (failedSpan) {
      const guide = prefix.replace(/├─ $/, "│  ").replace(/└─ $/, "   ");
      const error = span.error ? `: ${oneLine(span.error)}` : "";
      errors.set(rows.length - 1, `${guide}   span ${oneLine(span.id)}${error}`);
    }
  }

  const lines = table(columns, rows).split("\n");

  // Line 0 is the header, so row i is line i + 1.
  out(
    lines
      .flatMap((line, index) => {
        const error = errors.get(index - 1);

        return error === undefined
          ? [line]
          : [line, style.dim(style.red(fit(error, outputWidth())))];
      })
      .join("\n"),
  );

  if (logs.length > 0) {
    out();
    out(style.bold(`Logs ${style.dim(`(${formatInteger(page.log_count)})`)}`));

    for (const log of logs) {
      const level = oneLine(log.level).toUpperCase().padEnd(5);
      out(
        `${style.dim(formatTimestamp(log.timestamp))}  ${levelPaint(log.level)(level)}  ${oneLine(log.message)}`,
      );
    }
  }
}

export async function logsCommand(context: Context) {
  const LEVELS = {
    all: "all",
    debug: "debug",
    info: "info",
    warn: "warn",
    error: "error",
  } as const;
  const window = timeWindow(context);

  await withApi(async (api) => {
    const project = await resolveProject(api, context);
    const cursor = string(context, "cursor");

    const result = await api.call<LogList>(
      "list_logs",
      {
        project_id: project.id,
        level: choice(context, "level", LEVELS),
        range_days: choice(context, "range", DAYS),
        ...window.args,
        limit: limit(context),
        cursor,
      },
      "Loading logs",
    );

    requireSupport(result, "window", window.flags, "use --range");
    // A server from before log pages would answer a cursor with the first page again.
    requireSupport(result, "next_cursor", cursor === undefined ? [] : ["cursor"]);

    if (json(context)) return printJson(result);

    const { counts } = result;
    const covered =
      result.range_days === null && result.window
        ? windowText(result.window)
        : `in the last ${result.range_days} days`;

    out(
      style.dim(
        `${formatInteger(counts.totalCount)} logs ${covered} · ${formatInteger(counts.errorCount)} error · ${formatInteger(counts.warnCount)} warn · ${formatInteger(counts.infoCount)} info · ${formatInteger(counts.debugCount)} debug`,
      ),
    );

    if (result.logs.length === 0) {
      nothing("No logs match.");

      return noteCapped(context, result.window);
    }

    out();
    out(
      table(
        [
          { header: "TIME" },
          { header: "LEVEL" },
          { header: "SERVICE" },
          { header: "MESSAGE", flex: true },
          { header: "TRACE" },
        ],
        result.logs.map((log) => [
          { text: formatTimestamp(log.timestamp), paint: dim },
          { text: oneLine(log.level).toUpperCase(), paint: levelPaint(log.level) },
          oneLine(log.service_name ?? "") || DASH,
          oneLine(log.message),
          { text: oneLine(log.trace_id ?? "") || DASH, paint: dim },
        ]),
      ),
    );

    noteCapped(context, result.window);

    // A server from before log pages has more logs than it can return.
    if (result.has_more && !result.next_cursor)
      note(
        style.dim(
          "\nShowing the newest logs. Raise --limit (up to 50) or narrow with --level.",
          process.stderr,
        ),
      );

    suggest(context, nextPage(context, result.next_cursor ?? null));
  });
}

const KINDS = {
  alert: "alert",
  check: "check",
  reported_failure: "reported_failure",
  run_failure: "run_failure",
  policy_break: "policy_break",
} as const;

const POSSIBLE_KINDS: readonly string[] = [
  KINDS.reported_failure,
  KINDS.run_failure,
  KINDS.policy_break,
];

/**
 * Lists the window's findings, newest first. An alert or a failed check in the window sets exit
 * code 3, so a CI step or a coding agent can run it after a deploy and act on what it found. A
 * possible issue sets it only when --kind names its kind: a model judges them, and one can be
 * wrong or come from a user's message rather than the deploy.
 */
export async function findingsCommand(context: Context) {
  const window = timeWindow(context);
  const kind = choice(context, "kind", KINDS);

  await withApi(async (api) => {
    const project = await resolveProject(api, context);

    const result = await api
      .call<FindingPage>(
        "list_findings",
        {
          project_id: project.id,
          kind,
          ...window.args,
          limit: limit(context),
          cursor: string(context, "cursor"),
        },
        "Loading findings",
      )
      .catch((error: unknown) => {
        // A deployment from before findings answers with its MCP SDK's protocol error, which has
        // no telemetry.dev code.
        if (error instanceof CliError && /Tool list_findings not found/.test(error.message)) {
          throw new CliError(
            `This telemetry.dev deployment doesn't have findings yet. Use ${BIN} traces --errors instead.`,
            { code: "server_unsupported" },
          );
        }

        // A deployment from before possible issues, or from before run_failure, refuses newer
        // kinds with its MCP SDK's own text and no error code, such as
        // "…: kind: Expected \"alert\" | \"check\"".
        if (
          error instanceof CliError &&
          error.code === "tool_error" &&
          kind !== undefined &&
          POSSIBLE_KINDS.includes(kind) &&
          /\bkind: Expected/.test(error.message)
        ) {
          throw new CliError(
            `This telemetry.dev deployment doesn't list ${kind} findings yet. Run the command without --kind ${kind}.`,
            { code: "server_unsupported" },
          );
        }

        throw error;
      });

    const { counts } = result;
    // Servers from before possible issues or run_failure omit those counts.
    const reported = counts.reported_failures ?? 0;
    const runFailures = counts.run_failures ?? 0;
    const broken = counts.policy_breaks ?? 0;
    const possibleCount = reported + runFailures + broken;
    const total = counts.alerts + counts.checks + possibleCount;

    const gating =
      kind === KINDS.reported_failure
        ? reported
        : kind === KINDS.run_failure
          ? runFailures
          : kind === KINDS.policy_break
            ? broken
            : counts.alerts + counts.checks;

    if (gating > 0) process.exitCode = EXIT.findings;

    if (json(context)) return printJson(result);

    const count = (n: number, one: string, many: string) =>
      `${formatInteger(n)} ${n === 1 ? one : many}`;

    const asked = (one: string) => kind === undefined || kind === one;
    const hasPossibleCounts =
      counts.reported_failures !== undefined ||
      counts.run_failures !== undefined ||
      counts.policy_breaks !== undefined;

    // The server counts 0 for the kinds that --kind leaves out, so only the asked kinds show. A
    // server from before possible issues sends no count of them, and 0 would claim it checked.
    const byKind = [
      asked(KINDS.alert) &&
        `${count(counts.alerts, "alert", "alerts")} (${formatInteger(counts.open_alerts)} open)`,
      asked(KINDS.check) && count(counts.checks, "failed check", "failed checks"),
      kind === undefined &&
        hasPossibleCounts &&
        `${count(possibleCount, "possible issue", "possible issues")}, judged by a model, which don't set exit code 3`,
      kind === KINDS.reported_failure && count(reported, "reported failure", "reported failures"),
      kind === KINDS.run_failure && count(runFailures, "run failure", "run failures"),
      kind === KINDS.policy_break && count(broken, "policy break", "policy breaks"),
    ].filter((part) => part !== false);

    out(
      style.dim(
        [`${count(total, "finding", "findings")} ${windowText(result.window)}`, ...byKind].join(
          " · ",
        ),
      ),
    );

    if (result.findings.length === 0) {
      nothing("Nothing found wrong in this window.");

      return noteCapped(context, result.window);
    }

    const lines = table(
      [
        { header: "WHEN" },
        { header: "KIND" },
        { header: "STATUS" },
        { header: "FINDING", flex: true },
      ],
      result.findings.map((finding) => [
        { text: formatTimestamp(finding.at), paint: dim },
        oneLine(finding.kind),
        {
          text: oneLine(finding.status),
          paint: statusPaint(finding.status),
        },
        oneLine(findingText(finding)),
      ]),
    ).split("\n");

    // A link goes on its own line under its finding, outside the columns, so it never takes the
    // finding's width. Line 0 is the header, so row i is line i + 1.
    out();
    out(
      lines
        .flatMap((line, index) => {
          const link = index === 0 ? undefined : dashboardLink(result.findings[index - 1]?.url);

          return link === undefined ? [line] : [line, style.dim(`  ${link}`)];
        })
        .join("\n"),
    );

    noteCapped(context, result.window);

    const check = result.findings.find(
      (finding) => finding.kind === KINDS.check && finding.trace_id !== null,
    );

    const possible = result.findings.find(
      (finding) => POSSIBLE_KINDS.includes(finding.kind) && finding.trace_id !== null,
    );

    suggest(
      context,
      check?.trace_id
        ? labelled(
            "Inspect the newest failed check",
            suggestion(context, "trace", [check.trace_id]),
          )
        : possible?.trace_id
          ? labelled(
              "Inspect the run of the newest possible issue",
              suggestion(context, "trace", [possible.trace_id]),
            )
          : undefined,
      nextPage(context, result.next_cursor),
    );
  });
}

/**
 * The text of one finding row. Multi-run `run_failure` findings carry their run count right after
 * the title so narrow terminals do not truncate it off the end of the summary.
 */
const findingText = (finding: Finding) => {
  const runs =
    finding.kind === KINDS.run_failure &&
    typeof finding.occurrences === "number" &&
    Number.isInteger(finding.occurrences) &&
    finding.occurrences > 1
      ? ` (${formatInteger(finding.occurrences)} runs)`
      : "";
  const heading = `${finding.title}${runs}`;

  return finding.summary ? `${heading}: ${finding.summary}` : heading;
};

/**
 * A finding's status: red while something is wrong, green once an alert resolved or a member
 * marked a possible issue fixed, and dim when a member said a possible issue was not a problem.
 */
const statusPaint = (status: string) =>
  status === "resolved" || status === "fixed"
    ? style.green
    : status === "not_a_problem"
      ? dim
      : style.red;

/** The change from the previous range; red or green only where up is worse. */
const change = (current: number, previous: number | undefined, worseWhenUp?: boolean) => {
  if (previous === undefined) return "";

  if (previous === 0) return current === 0 ? style.dim("  –") : style.dim("  new");

  const delta = ((current - previous) / previous) * 100;

  if (Math.abs(delta) < 0.5) return style.dim("  ±0%");

  const text = `  ${delta > 0 ? "↑" : "↓"} ${formatPercent(Math.abs(delta))}`;

  if (worseWhenUp === undefined) return style.dim(text);

  return delta > 0 === worseWhenUp ? style.red(text) : style.green(text);
};

export async function usageCommand(context: Context) {
  const GROUPS = {
    model: "model",
    provider: "provider",
    user: "user",
    operation: "operation",
  } as const;

  await withApi(async (api) => {
    const project = await resolveProject(api, context);

    const summary = await api.call<UsageSummary>(
      "get_usage_summary",
      {
        project_id: project.id,
        range_days: choice(context, "range", DAYS),
        group_by: choice(context, "by", GROUPS),
      },
      "Summarizing usage",
    );

    if (json(context)) return printJson(summary);

    const now: UsageTotals = summary.current;
    const before = summary.previous ?? undefined;
    const comparing = before ? ` vs the ${summary.range_days} days before` : "";

    out(
      `${style.bold(oneLine(project.name))}  ${style.dim(`last ${summary.range_days} days${comparing}`)}`,
    );
    out();

    const totals: [string, string, string][] = [
      [
        "Requests",
        formatCount(now.totalRequests),
        change(now.totalRequests, before?.totalRequests),
      ],
      [
        "Errors",
        formatCount(now.errorCount),
        `${style.dim(`  ${formatPercent(now.errorRate)} of requests`)}${change(now.errorCount, before?.errorCount, true)}`,
      ],
      [
        "p95 latency",
        formatDuration(now.p95DurationMs),
        change(now.p95DurationMs, before?.p95DurationMs, true),
      ],
      [
        "Tokens",
        formatCount(now.totalInputTokens + now.totalOutputTokens),
        `${style.dim(`  ${formatCount(now.totalInputTokens)} in · ${formatCount(now.totalOutputTokens)} out`)}${change(now.totalInputTokens + now.totalOutputTokens, before && before.totalInputTokens + before.totalOutputTokens)}`,
      ],
      ["Cost", formatCost(now.totalCostUsd), change(now.totalCostUsd, before?.totalCostUsd)],
      ["Active users", formatCount(now.activeUsers), change(now.activeUsers, before?.activeUsers)],
    ];

    // Totals that telemetry.dev couldn't read arrive as zeros.
    const metrics = summary.current_unavailable
      ? totals.map(([label]) => [label, DASH, ""] as const)
      : totals;

    const labelWidth = Math.max(...metrics.map(([label]) => label.length));
    const valueWidth = Math.max(...metrics.map(([, value]) => value.length));

    for (const [label, value, detail] of metrics) {
      out(
        `${style.dim(label.padEnd(labelWidth))}  ${style.bold(value.padStart(valueWidth))}${detail}`,
      );
    }

    const unread = [
      ...(summary.current_unavailable ? ["totals"] : []),
      ...(summary.breakdown_unavailable ? ["breakdown"] : []),
    ].join(" and ");

    if (summary.data_incomplete)
      note(
        style.dim(
          unread
            ? `\ntelemetry.dev couldn't read the ${unread}. Run the command again.`
            : "\nSome telemetry was unavailable, so these totals may be low.",
          process.stderr,
        ),
      );

    if (summary.breakdown.length === 0) return;

    const busiest = Math.max(...summary.breakdown.map((row) => row.totalRequests));
    const barWidth = process.stdout.isTTY ? 12 : 0;

    out();
    out(
      table(
        [
          { header: `BY ${oneLine(summary.group_by).toUpperCase()}`, flex: true },
          { header: "REQUESTS", align: "right" },
          ...(barWidth ? [{ header: "" }] : []),
          { header: "ERRORS", align: "right" },
          { header: "P95", align: "right" },
          { header: "TOKENS", align: "right" },
          { header: "COST", align: "right" },
        ],
        summary.breakdown.map((row) => [
          oneLine(row.category ?? "") || style.dim("(none)"),
          formatCount(row.totalRequests),
          ...(barWidth
            ? [{ text: timelineBar(0, row.totalRequests, busiest, barWidth), paint: style.cyan }]
            : []),
          row.errorCount > 0
            ? { text: formatPercent(row.errorRate), paint: style.red }
            : { text: "0%", paint: dim },
          formatDuration(row.p95DurationMs),
          formatCount(row.totalTokens),
          formatCost(row.totalCostUsd),
        ]),
      ),
    );

    if (summary.breakdown.length >= summary.breakdown_limit) {
      note(
        style.dim(`\nThe ${summary.breakdown_limit} busiest groups by requests.`, process.stderr),
      );
    }
  });
}

// Each page holds up to 20,000 characters, and stored payloads are capped well below this.
const MAX_PAYLOAD_PAGES = 50;
const FIELDS = { input: "input", output: "output", error: "error" } as const;

/** Characters as `get_span_payload` counts them: code points, not UTF-16 code units. */
const characterCount = (text: string) => Array.from(text).length;

type Payload = Omit<PayloadPage, "offset" | "next_offset"> & {
  /** False when the CLI stopped reading before the end of the stored text. */
  readonly complete: boolean;
};

const readPayload = async (
  api: Api,
  args: Record<string, unknown>,
  field: keyof typeof FIELDS,
): Promise<Payload> => {
  let offset: number | null = 0;
  let text = "";
  let page: PayloadPage | undefined;

  for (let pages = 0; offset !== null && pages < MAX_PAYLOAD_PAGES; pages += 1) {
    page = await api.call<PayloadPage>(
      "get_span_payload",
      { ...args, field, offset, max_characters: 20_000 },
      `Reading ${field}`,
    );
    text += page.text;
    offset = page.next_offset;
  }

  return {
    field,
    total_characters: page?.total_characters ?? characterCount(text),
    stored_text_truncated: page?.stored_text_truncated ?? false,
    complete: offset === null,
    text,
  };
};

const payloadWarning = (payload: Payload) =>
  !payload.complete
    ? `The CLI read the first ${formatInteger(characterCount(payload.text))} of ${formatInteger(payload.total_characters)} characters.`
    : payload.stored_text_truncated
      ? "telemetry.dev stored only the start of this text."
      : undefined;

/** Pretty-prints JSON text, so a captured message list reads as structure, not one long line. */
const readable = (text: string) => {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
};

export async function payloadCommand(context: Context) {
  const [traceId, spanId] = context.positionals;

  if (!traceId || !spanId) {
    throw usageError(
      `Name the span: ${BIN} payload <trace-id> <span-id>. ${BIN} trace <trace-id> shows the id of each failed span, and --json shows every span's.`,
    );
  }

  const requested = choice(context, "field", FIELDS);

  await withApi(async (api, session) => {
    if (!grantedScopes(session).has(PAYLOADS_SCOPE)) {
      throw payloadsNotAllowed();
    }

    const project = await resolveProject(api, context);
    const args = { project_id: project.id, trace_id: traceId, span_id: spanId };
    const fields = requested ? [requested] : (["input", "output"] as const);
    const payloads: Payload[] = [];

    for (const field of fields) payloads.push(await readPayload(api, args, field));

    if (json(context))
      return printJson(Object.fromEntries(payloads.map((payload) => [payload.field, payload])));

    // One field is plain text, ready for a pipe or a file; any warning goes to stderr.
    if (requested) {
      const [payload] = payloads;
      process.stdout.write(clean(payload!.text));

      if (process.stdout.isTTY && !payload!.text.endsWith("\n")) out();

      const warning = payloadWarning(payload!);

      if (warning) note(style.dim(warning, process.stderr));

      return;
    }

    for (const payload of payloads) {
      out(style.bold(payload.field === "input" ? "Input" : "Output"));
      out(payload.text === "" ? style.dim("(empty)") : clean(readable(payload.text)));

      const warning = payloadWarning(payload);

      if (warning) out(style.dim(`(${warning})`));
      out();
    }
  });
}
