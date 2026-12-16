/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Object keys skipped when copying or camel-casing untrusted records so
 * prototype chains cannot be mutated or walked.
 */
export const DISALLOWED_OBJECT_KEYS: ReadonlySet<string> = new Set([
  '__proto__',
  'constructor',
  'prototype',
]);

/**
 * Reports whether `value` is a non-null plain object record.
 */
export function isPlainRecord(
  value: unknown,
): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Converts a snake_case key segment to camelCase.
 */
export function toCamelCase(key: string): string {
  return key.replace(/_([a-z0-9])/g, (_, c: string) => c.toUpperCase());
}

/**
 * Converts the keys of every plain object in `value` to camelCase.
 */
export function camelCaseKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(camelCaseKeysDeep);
  }
  if (!isPlainRecord(value)) {
    return value;
  }
  const result: Record<string, unknown> = {};
  for (const [key, nested] of camelCaseEntries(value)) {
    result[key] = camelCaseKeysDeep(nested);
  }
  return result;
}

/**
 * Returns the entries of `record` with camelCase keys, skipping prototype keys
 * and any raw keys in `ignoredRawKeys`. When a record has both spellings of one
 * key, the camelCase spelling wins.
 */
export function camelCaseEntries(
  record: Record<string, unknown>,
  ignoredRawKeys?: ReadonlySet<string>,
): Array<[string, unknown]> {
  const entries: Array<[string, unknown]> = [];
  for (const [key, value] of Object.entries(record)) {
    // Reject prototype keys before camel-casing (`__proto__` would become `_Proto__`).
    if (DISALLOWED_OBJECT_KEYS.has(key) || ignoredRawKeys?.has(key)) {
      continue;
    }
    const camelKey = toCamelCase(key);
    if (DISALLOWED_OBJECT_KEYS.has(camelKey)) {
      continue;
    }
    if (camelKey !== key && Object.hasOwn(record, camelKey)) {
      continue;
    }
    entries.push([camelKey, value]);
  }
  return entries;
}
