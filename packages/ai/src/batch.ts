import { type GenerationEmitterOverrides, omitUndefined } from "@telemetry-dev/otel";

import type { TelemetryDevOptions } from "./config.ts";
import { reportTelemetryError } from "./shared.ts";
import { type Callable, callRecorder, dataProperty, wrapCall } from "./wrapper.ts";

type BatchOperation = "batch.submit" | "batch.status" | "batch.cancel" | "batch.results";

const FAILURE_TEXT = "Batch request failed";

const scalar = (value: unknown): string | number | boolean | undefined =>
  typeof value === "string" || typeof value === "number" || typeof value === "boolean"
    ? value
    : undefined;

const batchId = (args: readonly unknown[]) =>
  scalar(dataProperty(dataProperty(args[0], "batch"), "id"));

function wrapBatch<F extends Callable>(
  fn: F,
  operation: BatchOperation,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F {
  return wrapCall(
    fn,
    {
      spanName: operation,
      failureText: FAILURE_TEXT,
      startAttributes: (args) => {
        const requests = dataProperty(args[0], "requests");

        return {
          "gen_ai.operation.name": operation,
          "td.ai.batch.id": batchId(args),
          "td.ai.batch.item_count": Array.isArray(requests) ? requests.length : undefined,
        };
      },
      resultAttributes: (result) => {
        const batches = dataProperty(result, "batches");

        return omitUndefined({
          "td.ai.batch.id": scalar(dataProperty(result, "id")),
          "td.ai.batch.status": scalar(dataProperty(result, "status")),
          "td.ai.batch.item_count": Array.isArray(batches) ? batches.length : undefined,
        });
      },
    },
    options,
    overrides,
  );
}

export const wrapStartBatch = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapBatch(fn, "batch.submit", options, overrides);

export const wrapGetBatchStatus = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapBatch(fn, "batch.status", options, overrides);

export const wrapCancelBatch = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => wrapBatch(fn, "batch.cancel", options, overrides);

export const wrapGetBatchResults = <F extends Callable>(
  fn: F,
  options?: TelemetryDevOptions,
  overrides?: GenerationEmitterOverrides,
): F => {
  const recorder = callRecorder(FAILURE_TEXT, options, overrides);

  if (!recorder) return fn;
  const { config, attempt, start, end } = recorder;

  return ((...args: Parameters<F>) => {
    const started = start("batch.results", () => ({
      "gen_ai.operation.name": "batch.results",
      "td.ai.batch.id": batchId(args),
    }));

    if (!started) return fn(...args) as ReturnType<F>;
    const { span } = started;
    let count = 0;
    let finished = false;

    const finish = (failed: boolean, completed: boolean, error?: unknown) => {
      if (finished) return;
      finished = true;
      attempt(() => span.setAttribute("td.ai.batch.item_count", count));
      attempt(() => span.setAttribute("td.ai.batch.completed", completed));
      end(started, failed ? { error } : undefined);
    };

    let value: ReturnType<F>;

    try {
      value = fn(...args) as ReturnType<F>;
    } catch (error) {
      finish(true, false, error);
      throw error;
    }

    try {
      if (value instanceof ReadableStream) {
        const reader = value.getReader();
        let cancelling = false;
        let released = false;

        const release = () => {
          if (released) return;
          released = true;
          reader.releaseLock();
        };

        const stream = new ReadableStream({
          async pull(controller) {
            try {
              const next = await reader.read();

              if (cancelling) return;

              if (next.done) {
                controller.close();
                finish(false, true);
                release();
              } else {
                count += 1;
                controller.enqueue(next.value);
              }
            } catch (error) {
              if (cancelling) return;
              controller.error(error);
              finish(true, false, error);
              release();
            }
          },
          async cancel(reason) {
            cancelling = true;

            try {
              await reader.cancel(reason);
              finish(false, false);
            } catch (error) {
              finish(true, false, error);
              throw error;
            } finally {
              release();
            }
          },
        });

        Object.defineProperty(stream, Symbol.asyncIterator, {
          configurable: true,
          value: () => {
            const streamReader = stream.getReader();
            let released = false;
            let terminal = false;

            const release = () => {
              if (released) return;
              released = true;
              streamReader.releaseLock();
            };

            return {
              async next() {
                if (terminal) return { done: true as const, value: undefined };

                try {
                  const next = await streamReader.read();

                  if (next.done) {
                    terminal = true;
                    release();
                  }

                  return next;
                } catch (error) {
                  terminal = true;
                  release();
                  throw error;
                }
              },
              async return(reason?: unknown) {
                if (terminal) return { done: true as const, value: reason };
                terminal = true;

                try {
                  await streamReader.cancel(reason);
                } finally {
                  release();
                }

                return { done: true as const, value: reason };
              },
              async throw(error?: unknown) {
                if (terminal) throw error;
                terminal = true;

                try {
                  await streamReader.cancel(error);
                } finally {
                  release();
                }

                throw error;
              },
              [Symbol.asyncIterator]() {
                return this;
              },
            };
          },
        });

        return stream as ReturnType<F>;
      }

      const iterable = dataProperty(value, Symbol.asyncIterator);

      if (typeof iterable === "function") {
        let claimed = false;

        const facade = {
          [Symbol.asyncIterator]() {
            return iterable.call(value) as AsyncIterator<unknown>;
          },
        };

        const wrapped = {
          async *[Symbol.asyncIterator]() {
            if (claimed) throw new Error("Batch results can only be iterated once");
            claimed = true;
            let failed = false;
            let completed = false;
            let error: unknown;

            try {
              for await (const item of facade) {
                count += 1;
                yield item;
              }

              completed = true;
            } catch (cause) {
              failed = true;
              error = cause;
              throw cause;
            } finally {
              finish(failed, completed, error);
            }
          },
        };

        return wrapped as ReturnType<F>;
      }

      finish(false, true);

      return value;
    } catch (error) {
      reportTelemetryError(config.onError, error);
      finish(false, false);

      return value;
    }
  }) as F;
};
