// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ServerStats } from '../api/types';
import { fakeRun } from '../lib/recording.fixture';
import type { RunPair } from '../lib/recordings';
import { LoadPage } from './LoadPage';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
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
const page = (recorded: RunPair | null) => <LoadPage snapshot={live} status="ready" history={[]} sampleMs={250} recorded={recorded} />;

describe('LoadPage recorded runs', () => {
  it('says how to make them when there are none', () => {
    render(page(null));
    screen.getByText('make record-demo');
    expect(screen.queryByText('Play')).toBeNull();
  });

  it('shows both runs under the live board, with the day, the machine and the load', () => {
    render(page({ on: fakeRun('on'), off: fakeRun('off') }));
    screen.getByText('Recorded on 29 December 2026 on a MacBook Air with an Apple M2 and 16 GB. 3 users ask 1 question each, with at most 128 tokens per answer.');
    screen.getByText('Batching on', { selector: 'h3' });
    screen.getByText('Batching off', { selector: 'h3' });
    screen.getByText('Play');
    screen.getByText('31.2');
    const board = screen.getByText('Batch slots, last 20 seconds').closest('section')!;
    within(board).getByText('Slot 4');
    expect(within(board).queryByText('Slot 5')).toBeNull();
  });
});

describe('LoadPage start', () => {
  it('keeps running after a double click', async () => {
    vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
    render(page(null));
    const start = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(start);
    fireEvent.click(start);
    await screen.findByText(/^0 of 6 requests done/);
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(vi.mocked(fetch).mock.calls.map(([, init]) => init?.signal?.aborted)).toEqual([false, false]);
    screen.getByRole('button', { name: 'Stop' });
  });
});

describe('LoadPage user count', () => {
  it('marks the chosen number of users as the pressed button', () => {
    render(page(null));
    const four = screen.getByRole('button', { name: '4' });
    expect(four.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(four);
    expect(four.getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: '2' }).getAttribute('aria-pressed')).toBe('false');
  });
});
