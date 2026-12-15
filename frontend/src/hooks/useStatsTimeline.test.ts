// @vitest-environment jsdom
import { cleanup, renderHook } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import type { ServerStats, TtftHistogram } from '../api/types';
import type { Snapshot } from '../lib/timeline';
import { useStatsTimeline } from './useStatsTimeline';

afterEach(cleanup);

const LE = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];
const histogram = (cumulative: number[]): TtftHistogram => ({
  le: LE,
  cumulative_counts: cumulative,
  count: cumulative[cumulative.length - 1],
  sum_s: 1,
});

const snap = (t: number, ids: string[], cumulative = [0, 0, 0, 0, 0, 0, 0, 0]): Snapshot => ({
  t,
  stats: {
    rows: ids.map((id) => ({ id, generated: 1, max_tokens: 64 })),
    waiting: 0,
    max_batch: 4,
    max_queue: 8,
    batching: 'on',
    totals: { rejected_429: 0 },
    ttft_histogram: histogram(cumulative),
  } as unknown as ServerStats,
});

const render = (first: Snapshot | null) =>
  renderHook(({ s }: { s: Snapshot | null }) => useStatsTimeline(s), { initialProps: { s: first } });

describe('useStatsTimeline', () => {
  it('clears the timeline when the server goes down', () => {
    const { result, rerender } = render(snap(0, ['a']));
    expect(result.current.timeline.tracks).toHaveLength(1);
    rerender({ s: null });
    expect(result.current.timeline.tracks).toEqual([]);
    expect(result.current.timeline.lanes).toBe(0);
    expect(result.current.now).toBe(0);
  });

  it('reports ttft over the last 10 s from two histograms', () => {
    const { result, rerender } = render(snap(0, [], [0, 0, 0, 0, 0, 0, 0, 0]));
    expect(result.current.ttft).toBeNull();
    rerender({ s: snap(8000, [], [0, 0, 1, 1, 1, 1, 1, 1]) });
    expect(result.current.ttft).toEqual({ count: 1, medianLe: 0.25 });
    expect(result.current.now).toBe(8000);
  });

  it('does not advance twice for the same snapshot object', () => {
    const first = snap(0, ['a']);
    const { result, rerender } = render(first);
    const before = result.current.timeline;
    rerender({ s: first });
    expect(result.current.timeline).toBe(before);
    rerender({ s: snap(250, ['a']) });
    expect(result.current.timeline).not.toBe(before);
    expect(result.current.timeline.tracks[0].lastSeen).toBe(250);
  });
});
