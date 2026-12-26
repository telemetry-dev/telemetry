export type JsonObject = { [key: string]: JsonValue | undefined };

export type JsonValue = string | number | boolean | null | undefined | JsonValue[] | JsonObject;

export function asJsonObject<T>(value: T): (T & JsonObject) | undefined {
  return value instanceof Object && !Array.isArray(value) ? (value as T & JsonObject) : undefined;
}
