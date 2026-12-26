// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ServerStats } from '../api/types';
import { trimStats, type Recording } from '../lib/recording';
import { LoadPage } from './LoadPage';

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  window.localStorage.clear();
});

const base = {
  active: 1, waiting: 0, prefilling: false, max_batch: 4, max_queue: 8,
  rows: [{ id: 'a', generated: 5, max_tokens: 128 }], total_tokens_per_sec: 31.2,
  memory_gb: 0, memory_bytes: 0, avg_ttft_ms: 0, avg_decode_tps: 0,
  totals: { requests: 0, completed: 0, rejected_429: 0, cancelled: 0, errors: 0, tokens_generated: 0 },
  ttft_histogram: { le: [], cumulative_counts: [], count: 0, sum_s: 0 },
  batching: 'on',
  prefix_cache: { entries: 0, max_entries: 0, memory_mb: 0, max_memory_mb: 0, hits: 0, misses: 0, evictions: 0, hit_rate: 0 },
} as ServerStats;

const live = { t: 1_000_000, stats: base };
const off = (waiting: number) => trimStats({ ...base, batching: 'off', waiting, total_tokens_per_sec: 12.3 });
const recording: Recording = {
  format: 1,
  label: 'batching off, 8 users',
  recorded_at: '2026-12-15T10:00:00+05:30',
  source: 'http://127.0.0.1:8000/v1/stats',
  interval_ms: 250,
  frames: [
    { t: 0, stats: off(0) },
    { t: 250, stats: off(4) },
    { t: 500, stats: off(8) },
  ],
};

const page = (recordings: Recording[]) => <LoadPage snapshot={live} status="ready" history={[]} sampleMs={250} recordings={recordings} />;

describe('LoadPage recorded run', () => {
  it('explains how to make a recording when there are none', () => {
    render(page([]));
    screen.getByText(/No recorded run yet\. To make one/);
    expect(screen.queryByRole('button', { name: 'Play recorded run' })).toBeNull();
    screen.getByText('Slot 4');
  });

  it('plays recorded frames into the timeline under a label, then returns to live', () => {
    render(page([recording]));
    expect(screen.queryByText(/Not live/)).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Play recorded run' }));
    screen.getByText(/Recorded 2026-12-15 10:00, batching off, 8 users\. Not live\./);
    screen.getByText('Slot 1');
    expect(screen.queryByText('Slot 2')).toBeNull();
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(0);
    expect(screen.getAllByText('Batching off').length).toBeGreaterThan(0);

    act(() => void vi.advanceTimersByTime(250));
    act(() => void vi.advanceTimersByTime(250));
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(8);
    expect(screen.getAllByText('8 waiting').length).toBeGreaterThan(0);

    act(() => void vi.advanceTimersByTime(10_000));
    screen.getByText(/Not live/);
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(8);
    expect(screen.getAllByText('8 waiting').length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('button', { name: 'Back to live' }));
    expect(screen.queryByText(/Not live/)).toBeNull();
    screen.getByText('Slot 4');
    expect(screen.getAllByText('Batching on').length).toBeGreaterThan(0);
  });

  it('feeds the headline from the recording and hides the history chart while it plays', () => {
    render(page([recording]));
    screen.getByText('31.2');
    fireEvent.click(screen.getByRole('button', { name: 'Play recorded run' }));
    screen.getByText('12.3');
    expect(screen.queryByText('31.2')).toBeNull();
    expect(document.querySelector('.spark')).toBeNull();
  });

  it('restarts from the first frame on a second play', () => {
    render(page([recording]));
    fireEvent.click(screen.getByRole('button', { name: 'Play recorded run' }));
    act(() => void vi.advanceTimersByTime(250));
    act(() => void vi.advanceTimersByTime(250));
    fireEvent.click(screen.getByRole('button', { name: 'Back to live' }));
    fireEvent.click(screen.getByRole('button', { name: 'Play recorded run' }));
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(0);
    act(() => void vi.advanceTimersByTime(250));
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(4);
  });

  it('holds the previous frame when a poll inside the recording failed', () => {
    const gap: Recording = { ...recording, frames: [recording.frames[0], recording.frames[1], { t: 500, stats: null }, { t: 750, stats: off(8) }] };
    render(page([gap]));
    fireEvent.click(screen.getByRole('button', { name: 'Play recorded run' }));
    act(() => void vi.advanceTimersByTime(250));
    act(() => void vi.advanceTimersByTime(250));
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(4);
    screen.getByText('12.3');
    act(() => void vi.advanceTimersByTime(250));
    expect(document.querySelectorAll('.queue-sq[data-full="true"]')).toHaveLength(8);
  });
});

describe('LoadPage user count', () => {
  it('marks the chosen number of users as the pressed button', () => {
    render(page([]));
    const four = screen.getByRole('button', { name: '4' });
    expect(four.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(four);
    expect(four.getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: '2' }).getAttribute('aria-pressed')).toBe('false');
  });
});
