/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {type HrTime, ROOT_CONTEXT} from '@opentelemetry/api';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {
  compareHrTime,
  createTraceClock,
  enterTraceClock,
  nowHrTime,
} from '../../src/telemetry/api/internal/trace/clock.js';

const NANOS_PER_SECOND = 1_000_000_000;

function expectValidHrTime(value: HrTime): void {
  expect(value).toHaveLength(2);
  expect(Number.isInteger(value[0])).toBe(true);
  expect(Number.isInteger(value[1])).toBe(true);
  expect(value[0]).toBeGreaterThanOrEqual(0);
  expect(value[1]).toBeGreaterThanOrEqual(0);
  expect(value[1]).toBeLessThan(NANOS_PER_SECOND);
}

describe('trace HrTime clock', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('returns a valid HrTime tuple from nowHrTime', () => {
    expectValidHrTime(nowHrTime());
  });

  it('is monotonic non-decreasing across 1,000 rapid nowHrTime calls', () => {
    const entered = enterTraceClock(ROOT_CONTEXT);
    let previous = entered.startTime;
    expectValidHrTime(previous);

    for (let i = 0; i < 1000; i++) {
      const current = nowHrTime(entered.context);
      expectValidHrTime(current);
      expect(compareHrTime(current, previous)).toBeGreaterThanOrEqual(0);
      previous = current;
    }
  });

  it('anchors to Date.now independently of stale performance.timeOrigin and preserves sub-microsecond deltas', () => {
    let perfMillis = 100;
    let wallMillis = 1_766_008_786_123;
    vi.stubGlobal('performance', {
      timeOrigin: 1_000_000_000_000,
      now: () => perfMillis,
    });
    vi.spyOn(Date, 'now').mockImplementation(() => wallMillis);

    const clock = createTraceClock();
    expect(clock.origin()).toEqual([1_766_008_786, 123_000_000]);

    perfMillis = 100.0001;
    wallMillis += 3_600_000;
    expect(clock.now()).toEqual([1_766_008_786, 123_000_100]);

    perfMillis = 100.0002;
    expect(clock.now()).toEqual([1_766_008_786, 123_000_200]);
  });

  it('normalizes nanosecond overflow inside millisToHrTime and addHrTimes', () => {
    let perfMillis = 0;
    const roundedOriginClock = createTraceClock({
      dateNow: () => 999.9999999,
      performanceNow: () => perfMillis,
    });
    expect(roundedOriginClock.origin()).toEqual([1, 0]);

    perfMillis = 10;
    const carryClock = createTraceClock({
      dateNow: () => 1_600,
      performanceNow: () => perfMillis,
    });
    perfMillis = 710;
    expect(carryClock.now()).toEqual([2, 300_000_000]);
  });

  it('re-anchors each new trace after a simulated snapshot restore or NTP jump', () => {
    let wallMillis = 1_766_008_786_100;
    let perfMillis = 50;
    vi.spyOn(Date, 'now').mockImplementation(() => wallMillis);
    vi.spyOn(performance, 'now').mockImplementation(() => perfMillis);

    const traceOne = enterTraceClock(ROOT_CONTEXT);
    expect(traceOne.startTime).toEqual([1_766_008_786, 100_000_000]);

    // Simulate a 3-hour wall-clock forward jump while monotonic uptime stays frozen.
    wallMillis += 3 * 3_600 * 1000;
    const traceTwo = enterTraceClock(ROOT_CONTEXT);
    expect(traceTwo.startTime).toEqual([1_766_019_586, 100_000_000]);
    perfMillis = 55;
    expect(traceTwo.clock.now()).toEqual([1_766_019_586, 105_000_000]);

    // Simulate a 5-hour backward NTP step on a subsequent trace.
    wallMillis -= 5 * 3_600 * 1000;
    const traceThree = enterTraceClock(ROOT_CONTEXT);
    expect(traceThree.startTime).toEqual([1_766_001_586, 100_000_000]);
    perfMillis = 57;
    expect(traceThree.clock.now()).toEqual([1_766_001_586, 102_000_000]);
  });

  it('isolates fake-timer traces across system time changes', () => {
    vi.useFakeTimers();

    vi.setSystemTime(new Date('2099-01-01T00:00:00.000Z'));
    const futureTrace = enterTraceClock(ROOT_CONTEXT);
    vi.advanceTimersByTime(5);
    const futureEnd = futureTrace.clock.now();
    expect(futureTrace.startTime[0]).toBe(
      Math.floor(Date.UTC(2099, 0, 1) / 1000),
    );
    expect(compareHrTime(futureEnd, futureTrace.startTime)).toBeGreaterThan(0);

    vi.setSystemTime(new Date('2025-06-01T00:00:00.000Z'));
    const earlierTrace = enterTraceClock(ROOT_CONTEXT);
    vi.advanceTimersByTime(5);
    const earlierEnd = earlierTrace.clock.now();
    expect(earlierTrace.startTime[0]).toBe(
      Math.floor(Date.UTC(2025, 5, 1) / 1000),
    );
    expect(compareHrTime(earlierEnd, earlierTrace.startTime)).toBeGreaterThan(
      0,
    );
  });

  it('reuses one trace clock across nested contexts without an extra performance.now read on root entry', () => {
    let wallMillis = 1_766_008_786_200;
    let perfMillis = 10;
    const dateSpy = vi.spyOn(Date, 'now').mockImplementation(() => wallMillis);
    const perfSpy = vi
      .spyOn(performance, 'now')
      .mockImplementation(() => perfMillis);

    const root = enterTraceClock(ROOT_CONTEXT);
    expect(root.startTime).toEqual([1_766_008_786, 200_000_000]);
    expect(dateSpy).toHaveBeenCalledTimes(1);
    expect(perfSpy).toHaveBeenCalledTimes(1);

    perfMillis = 12;
    wallMillis += 1_000;
    const nested = enterTraceClock(root.context);
    expect(nested.clock).toBe(root.clock);
    expect(nested.context).toBe(root.context);
    expect(nested.startTime).toEqual([1_766_008_786, 202_000_000]);
    expect(dateSpy).toHaveBeenCalledTimes(1);
    expect(perfSpy).toHaveBeenCalledTimes(2);

    perfMillis = 15;
    expect(nowHrTime(nested.context)).toEqual([1_766_008_786, 205_000_000]);
    expect(dateSpy).toHaveBeenCalledTimes(1);
    expect(perfSpy).toHaveBeenCalledTimes(3);
  });

  it('falls back to Date.now when performanceNow returns undefined', () => {
    let epochMillis = 1_766_008_786_456;
    const clock = createTraceClock({
      dateNow: () => epochMillis,
      performanceNow: () => undefined,
    });

    expect(clock.origin()).toEqual([1_766_008_786, 456_000_000]);
    epochMillis = 1_766_008_787_005;
    expect(clock.now()).toEqual([1_766_008_787, 5_000_000]);

    // Backwards Date.now step clamps to the previous timestamp.
    epochMillis = 1_766_008_786_000;
    expect(clock.now()).toEqual([1_766_008_787, 5_000_000]);
  });

  it.each([
    {label: 'performance is undefined', value: undefined},
    {label: 'performance is null', value: null},
    {label: 'performance.now is missing', value: {}},
  ])('falls back to Date.now when $label', ({value}) => {
    vi.stubGlobal('performance', value);
    let epochMillis = 1_766_008_786_789;
    vi.spyOn(Date, 'now').mockImplementation(() => epochMillis);
    const clock = createTraceClock();

    expect(clock.origin()).toEqual([1_766_008_786, 789_000_000]);
    epochMillis = 1_766_008_786_795;
    expect(clock.now()).toEqual([1_766_008_786, 795_000_000]);
  });

  it('clamps backwards clock steps and isolates returned tuples from mutation', () => {
    let perfMillis = 500;
    const clock = createTraceClock({
      dateNow: () => 1000,
      performanceNow: () => perfMillis,
    });

    const origin = clock.origin();
    expect(origin).toEqual([1, 0]);
    origin[0] = 999;
    origin[1] = 999;

    perfMillis = 800;
    const first = clock.now();
    expect(first).toEqual([1, 300_000_000]);
    first[0] = 888;
    first[1] = 888;

    // Backwards step within the same second.
    perfMillis = 600;
    const clampedSameSecond = clock.now();
    expect(clampedSameSecond).toEqual([1, 300_000_000]);
    clampedSameSecond[0] = 777;
    clampedSameSecond[1] = 777;

    // Backwards step below originPerf.
    perfMillis = 100;
    expect(clock.now()).toEqual([1, 300_000_000]);

    // Advance into a higher second, then step backwards across seconds.
    perfMillis = 1_600;
    expect(clock.now()).toEqual([2, 100_000_000]);
    perfMillis = 900;
    expect(clock.now()).toEqual([2, 100_000_000]);

    // Forward step after clamping advances normally.
    perfMillis = 1_700;
    expect(clock.now()).toEqual([2, 200_000_000]);
  });
});
