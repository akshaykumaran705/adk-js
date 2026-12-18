/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  context,
  type Context,
  createContextKey,
  type HrTime,
} from '@opentelemetry/api';

const NANOS_PER_SECOND = 1_000_000_000;
const NANOS_PER_MILLISECOND = 1_000_000;
const MILLIS_PER_SECOND = 1000;

const TRACE_CLOCK_KEY = createContextKey('adk_trace_clock');
const TRACE_CLOCK_SYMBOL = Symbol.for('google.adk.telemetry.traceClock');

/**
 * Clock sources injected into {@link createTraceClock}.
 */
export interface TraceClockOptions {
  /** Epoch clock in milliseconds used to anchor the trace start time. */
  readonly dateNow?: () => number;
  /** High-resolution monotonic clock in milliseconds, or `undefined` when absent. */
  readonly performanceNow?: () => number | undefined;
}

/**
 * A monotonic `HrTime` clock anchored to a trace's starting wall time.
 */
export interface TraceClock {
  /** Returns the trace's anchored `HrTime` origin. */
  origin(): HrTime;
  /** Returns the current monotonic `HrTime` timestamp on this trace clock. */
  now(): HrTime;
}

/**
 * Result of entering or inheriting a trace clock on an OpenTelemetry `Context`.
 */
export interface EnteredTraceClock {
  /** Active monotonic clock for the trace. */
  readonly clock: TraceClock;
  /** Context carrying the active trace clock. */
  readonly context: Context;
  /** Monotonic `HrTime` start timestamp captured when entering this scope. */
  readonly startTime: HrTime;
}

interface ContextTraceClock extends TraceClock {
  readonly [TRACE_CLOCK_SYMBOL]: true;
}

function isContextTraceClock(value: unknown): value is ContextTraceClock {
  return (
    typeof value === 'object' && value !== null && TRACE_CLOCK_SYMBOL in value
  );
}

function getTraceClock(ctx: Context): TraceClock | undefined {
  const value = ctx.getValue(TRACE_CLOCK_KEY);
  return isContextTraceClock(value) ? value : undefined;
}

function readGlobalPerformanceNow(): number | undefined {
  if (
    typeof performance !== 'undefined' &&
    performance !== null &&
    typeof performance.now === 'function'
  ) {
    return performance.now();
  }
  return undefined;
}

function millisToHrTime(millis: number): HrTime {
  let seconds = Math.floor(millis / MILLIS_PER_SECOND);
  let nanos = Math.round(
    (millis - seconds * MILLIS_PER_SECOND) * NANOS_PER_MILLISECOND,
  );
  if (nanos >= NANOS_PER_SECOND) {
    seconds += 1;
    nanos -= NANOS_PER_SECOND;
  }
  return [seconds, nanos];
}

function addHrTimes(a: HrTime, b: HrTime): HrTime {
  let seconds = a[0] + b[0];
  let nanos = a[1] + b[1];
  if (nanos >= NANOS_PER_SECOND) {
    seconds += 1;
    nanos -= NANOS_PER_SECOND;
  }
  return [seconds, nanos];
}

/**
 * Compares two OpenTelemetry `HrTime` tuples in chronological order.
 */
export function compareHrTime(a: HrTime, b: HrTime): number {
  if (a[0] !== b[0]) {
    return a[0] - b[0];
  }
  return a[1] - b[1];
}

function createContextTraceClock(
  options: TraceClockOptions = {},
): ContextTraceClock {
  const dateNow = options.dateNow ?? (() => Date.now());
  const performanceNow = options.performanceNow ?? readGlobalPerformanceNow;
  const originHr = millisToHrTime(dateNow());
  const originPerf = performanceNow();
  let last: HrTime = [originHr[0], originHr[1]];

  return {
    [TRACE_CLOCK_SYMBOL]: true,
    origin(): HrTime {
      return [originHr[0], originHr[1]];
    },
    now(): HrTime {
      const currentPerf =
        originPerf === undefined ? undefined : performanceNow();
      const current =
        originPerf !== undefined && currentPerf !== undefined
          ? addHrTimes(
              originHr,
              millisToHrTime(Math.max(0, currentPerf - originPerf)),
            )
          : millisToHrTime(dateNow());

      if (compareHrTime(current, last) < 0) {
        return [last[0], last[1]];
      }
      last = [current[0], current[1]];
      return current;
    },
  };
}

/**
 * Creates a monotonic `HrTime` clock anchored to the current `Date.now()`
 * reading and advanced by `performance.now()` deltas.
 */
export function createTraceClock(options: TraceClockOptions = {}): TraceClock {
  return createContextTraceClock(options);
}

/**
 * Enters an existing trace clock from `parentContext`, or anchors a new one
 * onto a derived context when entering the outermost ADK scope.
 *
 * Anchoring one `Date.now()` origin per trace intentionally prioritizes
 * intra-trace ADK span ordering over tracking mid-trace wall-clock jumps or
 * freshly anchored third-party spans in long-lived traces. Because nested ADK
 * spans add sub-millisecond `performance.now()` deltas to the anchored origin,
 * their start times can differ from a non-ADK child span's
 * millisecond-truncated `Date.now()` start time by up to 1 ms (preceding or
 * following it) when third-party instrumentation starts spans inside a nested
 * ADK span.
 */
export function enterTraceClock(
  parentContext: Context = context.active(),
): EnteredTraceClock {
  const existing = getTraceClock(parentContext);
  if (existing !== undefined) {
    return {
      clock: existing,
      context: parentContext,
      startTime: existing.now(),
    };
  }
  const clock = createContextTraceClock();
  return {
    clock,
    context: parentContext.setValue(TRACE_CLOCK_KEY, clock),
    startTime: clock.origin(),
  };
}

/**
 * Returns the current monotonic `HrTime` from `ctx`'s trace clock, or
 * converts `Date.now()` when called outside an ADK trace clock scope.
 */
export function nowHrTime(ctx: Context = context.active()): HrTime {
  const existing = getTraceClock(ctx);
  if (existing !== undefined) {
    return existing.now();
  }
  return millisToHrTime(Date.now());
}
