// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { usePlayer } from './usePlayer';

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const wait = (ms: number) => act(() => void vi.advanceTimersByTime(ms));
const player = (autoplay: boolean, speed = 4) => renderHook(() => usePlayer(10_000, speed, autoplay)).result;
const near = (ms: number) => (v: number) => Math.abs(v - ms) <= 200;

describe('usePlayer', () => {
  it('shows the end until somebody presses play, then starts from the beginning', () => {
    const p = player(false);
    expect([p.current.at, p.current.playing]).toEqual([10_000, false]);
    act(() => p.current.play());
    expect([p.current.at, p.current.playing]).toEqual([0, true]);
  });

  it('runs at its speed and rests at the end', () => {
    const p = player(true);
    wait(1000);
    expect(p.current.at).toSatisfy(near(4000));
    wait(5000);
    expect([p.current.at, p.current.playing]).toEqual([10_000, false]);
  });

  it('goes on from where it was paused', () => {
    const p = player(true);
    wait(1000);
    act(() => p.current.pause());
    const paused = p.current.at;
    wait(3000);
    expect([p.current.at, p.current.playing]).toEqual([paused, false]);
    act(() => p.current.play());
    wait(500);
    expect(p.current.at).toSatisfy(near(paused + 2000));
  });

  it('restarts from the beginning, also from the middle', () => {
    const p = player(true);
    wait(1000);
    act(() => p.current.restart());
    expect([p.current.at, p.current.playing]).toEqual([0, true]);
  });

  it('stops where it is moved to', () => {
    const p = player(true);
    act(() => p.current.seek(2500));
    wait(1000);
    expect([p.current.at, p.current.playing]).toEqual([2500, false]);
  });

  it('does not run on while the tab gets no animation frames', () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => frames.push(cb));
    const p = player(true, 1);
    act(() => frames.shift()!(0));
    act(() => frames.shift()!(60_000));
    expect(p.current.at).toBeLessThanOrEqual(100);
    vi.unstubAllGlobals();
  });
});
