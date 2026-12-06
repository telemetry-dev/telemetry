import { readFileSync } from "node:fs";

import { expect, test } from "vite-plus/test";

import { CONTENT_KEYS, EXCEPTION_CONTENT_KEYS } from "../src/capture.ts";

const read = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");

/** `a.{b,c}` as `a.b` and `a.c`. */
const expand = (key: string): string[] => {
  const match = /^(.*)\{([^}]*)\}(.*)$/.exec(key);

  return match ? match[2]!.split(",").map((part) => `${match[1]}${part}${match[3]}`) : [key];
};

// It reads the Python and docs lists as files, so a change to only one of them runs it by name.
test("the TypeScript, Python, and documented content-key lists agree", () => {
  const policy = read("../../../sdks/python/src/telemetry_dev/_capture_policy.py");
  const quoted = (text: string) => [...text.matchAll(/"([^"]+)"/g)].map((match) => match[1]!);
  const pythonKeys = quoted(/\nCONTENT_KEYS = frozenset\(\s*\{([^}]*)\}/.exec(policy)![1]!);
  const pythonExceptionKeys = quoted(/_EXCEPTION_CONTENT_KEYS = \(([^)]*)\)/.exec(policy)![1]!);

  const docs = read("../../../docs/sdk-conformance.md").replaceAll("\n", " ");
  const listed =
    /remove these attributes from spans and log records: (.*?) and `exception\.message`/.exec(
      docs,
    )![1]!;
  const docKeys = [...listed.matchAll(/`([^`]+)`/g)].flatMap((match) => expand(match[1]!));

  const sorted = (keys: Iterable<string>) => [...keys].sort();
  expect(sorted(pythonKeys)).toEqual(sorted(CONTENT_KEYS));
  expect(sorted(docKeys)).toEqual(sorted(CONTENT_KEYS));
  expect(pythonExceptionKeys).toEqual([...EXCEPTION_CONTENT_KEYS]);
  expect(docs).toContain(
    "and `exception.message` and `exception.stacktrace` (from exception events",
  );
});
