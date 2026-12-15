import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createPoller } from './poller';

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe('createPoller', () => {
  it('runs a single chain when restart is called during a pending tick', async () => {
    const pending: Array<() => void> = [];
    const tick = vi.fn(
      () => new Promise<void>((resolve) => pending.push(resolve))
    );
    const poller = createPoller(tick, () => 1000);

    poller.restart();
    poller.restart();
    expect(tick).toHaveBeenCalledTimes(2);

    pending.splice(0).forEach((resolve) => resolve());
    await vi.advanceTimersByTimeAsync(0);
    tick.mockClear();

    await vi.advanceTimersByTimeAsync(1000);
    expect(tick).toHaveBeenCalledTimes(1);
    pending.splice(0).forEach((resolve) => resolve());
    await vi.advanceTimersByTimeAsync(1000);
    expect(tick).toHaveBeenCalledTimes(2);
    poller.stop();
  });

  it('aborts the previous tick signal on restart and on stop', () => {
    const signals: AbortSignal[] = [];
    const poller = createPoller((signal) => {
      signals.push(signal);
      return new Promise<void>(() => undefined);
    }, () => 1000);
    poller.restart();
    poller.restart();
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(false);
    poller.stop();
    expect(signals[1].aborted).toBe(true);
  });

  it('reads the interval after each tick', async () => {
    let ms = 1000;
    const tick = vi.fn(async () => {
      ms = 250;
    });
    const poller = createPoller(tick, () => ms);
    poller.restart();
    await vi.advanceTimersByTimeAsync(0);
    expect(tick).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(250);
    expect(tick).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(250);
    expect(tick).toHaveBeenCalledTimes(3);
    poller.stop();
  });

  it('keeps polling after a tick throws', async () => {
    const tick = vi.fn().mockRejectedValueOnce(new Error('boom')).mockResolvedValue(undefined);
    const poller = createPoller(tick, () => 1000);
    poller.restart();
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(1000);
    expect(tick).toHaveBeenCalledTimes(2);
    poller.stop();
  });
});
