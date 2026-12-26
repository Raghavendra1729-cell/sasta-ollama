// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import type { ServerStats } from '../api/types';
import { advance, emptyTimeline, WINDOW_MS, type TimelineState } from '../lib/timeline';
import { LaneTimeline } from './LaneTimeline';

afterEach(cleanup);

// jsdom has no layout, so the chart uses its 1000-wide fallback: labels take 56, the plot runs from 56 to 1000.
const LEFT = 56;
const RIGHT = 1000;
const PLOT = RIGHT - LEFT;

type Row = [id: string, generated: number, prefill?: boolean];
type Over = Partial<ServerStats> & { rejected?: number };

function stats(rows: Row[], over: Over = {}): ServerStats {
  const { rejected = 0, ...rest } = over;
  return {
    active: rows.length,
    waiting: 0,
    prefilling: rows.some((r) => r[2]),
    max_batch: 4,
    max_queue: 8,
    rows: rows.map(([id, generated, prefill]) => ({ id, generated, max_tokens: 128, ...(prefill ? { state: 'prefill' as const } : {}) })),
    total_tokens_per_sec: 0,
    memory_gb: 0,
    memory_bytes: 0,
    totals: { requests: 0, completed: 0, rejected_429: rejected, cancelled: 0, errors: 0, tokens_generated: 0 },
    ttft_histogram: { le: [], cumulative_counts: [], count: 0, sum_s: 0 },
    avg_ttft_ms: 0,
    avg_decode_tps: 0,
    batching: 'on',
    prefix_cache: { entries: 0, max_entries: 0, memory_mb: 0, max_memory_mb: 0, hits: 0, misses: 0, evictions: 0, hit_rate: 0 },
    ...rest,
  };
}

type Frames = Array<[number, ServerStats | null]>;

function play(frames: Frames): { timeline: TimelineState; now: number } {
  const timeline = frames.reduce((s, [t, st]) => advance(s, { t, stats: st }), emptyTimeline());
  return { timeline, now: frames[frames.length - 1][0] };
}

const view = (frames: Frames, sampleMs = 250) => {
  const { timeline, now } = play(frames);
  return <LaneTimeline timeline={timeline} now={now} windowMs={WINDOW_MS} sampleMs={sampleMs} />;
};
const segs = (phase: string) => Array.from(document.querySelectorAll(`rect[data-phase="${phase}"]`));
const num = (el: Element, attr: string) => Number(el.getAttribute(attr));
const right = (el: Element) => num(el, 'x') + num(el, 'width');
const xAt = (ago: number) => LEFT + ((WINDOW_MS - ago) / WINDOW_MS) * PLOT;

describe('LaneTimeline geometry', () => {
  it('draws a joining request as a prefill rect only, ending at now', () => {
    render(view([[5000, stats([['a', 0, true]])], [5500, stats([['a', 0, true]])]]));
    expect(segs('decode')).toHaveLength(0);
    const [pre] = segs('prefill');
    expect(num(pre, 'x')).toBeCloseTo(xAt(500));
    expect(right(pre)).toBeCloseTo(RIGHT);
  });

  it('puts prefill before decode and ends the live decode rect at the right edge of the plot', () => {
    render(view([[0, stats([['a', 0, true]])], [500, stats([['a', 3]])], [5000, stats([['a', 40]])]]));
    const [pre] = segs('prefill');
    const [dec] = segs('decode');
    expect(num(pre, 'width')).toBeCloseTo((500 / WINDOW_MS) * PLOT);
    expect(right(pre)).toBeCloseTo(num(dec, 'x'));
    expect(right(dec)).toBeCloseTo(RIGHT);
    expect(dec.getAttribute('data-live')).toBe('true');
  });

  it('grows the decode rect between frames and fades it with its token count once the request leaves', () => {
    const base: Frames = [[1000, stats([['a', 0, true]])], [1250, stats([['a', 2]])], [3000, stats([['a', 20]])]];
    const { rerender } = render(view(base));
    const w1 = num(segs('decode')[0], 'width');
    screen.getByText('20 tok');

    rerender(view([...base, [5000, stats([['a', 60]])]]));
    expect(num(segs('decode')[0], 'width')).toBeGreaterThan(w1);

    rerender(view([...base, [5000, stats([['a', 60]])], [6000, stats([])]]));
    const done = segs('decode')[0];
    expect(done.getAttribute('data-live')).toBe('false');
    expect(right(done)).toBeLessThan(RIGHT);
    screen.getByText('60+ tok');
    expect(done.parentElement!.querySelector('title')!.textContent).toMatch(/at least 60 tokens/);
  });

  it('gives a request first seen decoding no prefill rect and clips it at the window start', () => {
    render(view([[0, stats([['a', 5]])], [25_000, stats([['a', 300]])]]));
    expect(segs('prefill')).toHaveLength(0);
    expect(num(segs('decode')[0], 'x')).toBeCloseTo(LEFT);
  });

  it('draws nothing for a request that ended at the window start', () => {
    render(view([[0, stats([['a', 5]])], [1000, stats([])], [20_000, stats([])]]));
    expect(document.querySelectorAll('rect[data-phase]')).toHaveLength(0);
    expect(screen.getByText(/Waiting for requests/).closest('svg')).toBeNull();
  });

  it('puts overlapping requests on different rows', () => {
    render(view([[0, stats([['a', 1]])], [250, stats([['a', 2], ['b', 0, true]])], [500, stats([['a', 3], ['b', 1]])]]));
    const ys = segs('decode').map((r) => num(r, 'y'));
    expect(new Set(ys).size).toBe(2);
    screen.getByText('Slot 4');
  });

  it('draws nothing once the server goes down', () => {
    const { rerender, container } = render(view([[0, stats([['a', 1]])]]));
    expect(segs('decode')).toHaveLength(1);
    rerender(view([[0, stats([['a', 1]])], [250, null]]));
    expect(container.firstChild).toBeNull();
  });

  it('draws one row when batching is off, even with max_batch 4', () => {
    render(view([[0, stats([['a', 1]], { batching: 'off', max_batch: 4 })]]));
    screen.getByText('Slot 1');
    expect(screen.queryByText('Slot 2')).toBeNull();
    expect(screen.getByText(/^1 of 1 slots busy/)).toBeDefined();
  });

  it('describes an idle chart', () => {
    render(view([[0, stats([])]]));
    expect(screen.getByRole('img').getAttribute('aria-label')).toBe('Batch slots over the last 20 seconds');
    expect(screen.getByText('0 of 4 slots busy, 0 waiting, 0 finished in the last 20 s')).toBeDefined();
  });
});

describe('LaneTimeline labels', () => {
  it('has a text legend, a title on each segment and the sample note', () => {
    render(view([[0, stats([['req-abc123', 0, true]])], [500, stats([['req-abc123', 3]])], [5000, stats([['req-abc123', 40]])]]));
    screen.getByText('Reading the prompt');
    screen.getByText('Writing tokens');
    screen.getByText('Request abc123, reading the prompt');
    screen.getByText('Request abc123, writing, 40 tokens');
    screen.getByText('Sampled every 0.25 s, so start and end times are within a quarter second.');
  });

  it('states the slow interval when polling slowly', () => {
    render(view([[0, stats([['a', 5]])]], 1000));
    screen.getByText('Sampled every 1 s, so start and end times are within a second.');
  });

  it('keeps an outside token label clear of the next request on the same lane', () => {
    // a finishes early with a short bar; b starts right after on the same lane
    const frames: Frames = [
      [0, stats([['a', 1]])],
      [1500, stats([['a', 20]])],
      [1750, stats([['b', 0, true]])],
      [3000, stats([['b', 5]])],
    ];
    render(view(frames));
    const [a] = segs('decode');
    const bStart = Math.min(...segs('prefill').map((r) => num(r, 'x')));
    const label = screen.queryByText('20 tok');
    if (label) {
      const x = num(label, 'x');
      const outside = label.getAttribute('text-anchor') === 'start';
      expect(outside ? x + 5 * 7.2 <= bStart : x <= right(a)).toBe(true);
    }
  });
});

describe('LaneTimeline queue', () => {
  const full = () => Array.from(document.querySelectorAll('[data-full="true"]')).length;

  it('fills three of eight squares for three waiting', () => {
    render(view([[0, stats([], { waiting: 3 })]]));
    expect(document.querySelectorAll('[data-full]')).toHaveLength(8);
    expect(full()).toBe(3);
    screen.getByText('3 waiting');
  });

  it('fills every square when the queue is full', () => {
    render(view([[0, stats([], { waiting: 8 })]]));
    expect(full()).toBe(8);
  });

  it('flashes after rejections rise, not on first mount', () => {
    const first: Frames = [[0, stats([], { rejected: 0 })], [250, stats([], { rejected: 1 })]];
    const { unmount } = render(view(first));
    expect(document.querySelector('[data-flashing]')?.getAttribute('data-flashing')).toBe('false');
    screen.getByText('1 turned away since you opened this page');
    unmount();

    const { rerender } = render(view([[0, stats([])]]));
    rerender(view(first));
    expect(document.querySelector('[data-flashing]')?.getAttribute('data-flashing')).toBe('true');
  });
});
