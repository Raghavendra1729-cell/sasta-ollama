import { describe, expect, it } from 'vitest';
import type { ServerStats, StatsRow } from '../api/types';
import { advance, emptyTimeline, type TimelineState } from './timeline';

type Row = [id: string, generated: number, prefill?: boolean];

function stats(rows: Row[], over: Partial<ServerStats> = {}): ServerStats {
  return {
    active: rows.length,
    waiting: 0,
    prefilling: rows.some((r) => r[2]),
    max_batch: 4,
    max_queue: 8,
    rows: rows.map<StatsRow>(([id, generated, prefill]) => ({
      id,
      generated,
      max_tokens: 128,
      ...(prefill ? { state: 'prefill' as const } : {}),
    })),
    totals: { requests: 0, completed: 0, rejected_429: 0, cancelled: 0, errors: 0, tokens_generated: 0 },
    batching: 'on',
    ...over,
  } as ServerStats;
}

function play(frames: Array<[number, ServerStats | null]>, windowMs?: number): TimelineState {
  return frames.reduce((s, [t, st]) => advance(s, { t, stats: st }, windowMs), emptyTimeline());
}

const track = (s: TimelineState, id: string) => s.tracks.find((t) => t.id === id)!;

describe('advance', () => {
  it('follows a request from prefill to decode', () => {
    const s = play([
      [0, stats([['a', 0, true]])],
      [250, stats([['a', 0, true]])],
      [500, stats([['a', 3]])],
      [750, stats([['a', 9]])],
    ]);
    expect(track(s, 'a')).toMatchObject({ firstSeen: 0, decodeSeen: 500, lastSeen: 750, generated: 9, live: true, lane: 0 });
  });

  it('keeps a request that was only seen in prefill', () => {
    const s = play([[0, stats([['a', 0, true]])], [250, stats([])]]);
    expect(track(s, 'a')).toMatchObject({ decodeSeen: null, live: false, lastSeen: 0 });
  });

  it('marks a leaver not live, keeps it in the window, then drops it', () => {
    const frames: Array<[number, ServerStats]> = [[0, stats([['a', 5]])], [1000, stats([])]];
    expect(track(play(frames), 'a')).toMatchObject({ live: false, lastSeen: 0 });
    expect(play([...frames, [19_000, stats([])]]).tracks).toHaveLength(1);
    expect(play([...frames, [20_001, stats([])]]).tracks).toHaveLength(0);
  });

  it('gives overlapping requests different lanes and keeps them', () => {
    const s = play([
      [0, stats([['a', 1]])],
      [250, stats([['a', 2], ['b', 0, true]])],
      [500, stats([['b', 1]])],
      [750, stats([['b', 2], ['c', 0, true]])],
    ]);
    expect([track(s, 'a').lane, track(s, 'b').lane, track(s, 'c').lane]).toEqual([0, 1, 0]);
  });

  it('reuses a lane freed by a finished request', () => {
    const s = play([
      [0, stats([['a', 1], ['b', 1]])],
      [250, stats([['b', 2]])],
      [500, stats([['b', 3], ['c', 0, true]])],
    ]);
    expect(track(s, 'c').lane).toBe(0);
    expect(track(s, 'a').lane).toBe(0);
  });

  it('runs back to back on one lane with batching off', () => {
    const off = { batching: 'off' as const, max_batch: 1 };
    const s = play([
      [0, stats([['a', 4]], off)],
      [250, stats([], off)],
      [500, stats([['b', 0, true]], off)],
    ]);
    expect(s.lanes).toBe(1);
    expect([track(s, 'a').lane, track(s, 'b').lane]).toEqual([0, 0]);
    expect(s.batching).toBe('off');
  });

  it('never has fewer lanes than the highest lane in use', () => {
    const s = play([[0, stats([['a', 1], ['b', 1], ['c', 1]], { max_batch: 2 })]]);
    expect(s.lanes).toBe(3);
  });

  it('clears every track when the server is down', () => {
    const s = play([[0, stats([['a', 1]])], [250, null]]);
    expect(s).toEqual(emptyTimeline());
  });

  it('counts queue pressure and rejections since connecting', () => {
    const totals = (n: number) => ({ requests: 0, completed: 0, rejected_429: n, cancelled: 0, errors: 0, tokens_generated: 0 });
    const full = (n: number) => stats([], { waiting: 8, max_queue: 8, totals: totals(n) });
    let s = play([[0, full(5)], [250, full(5)], [500, full(7)]]);
    expect(s).toMatchObject({ waiting: 8, maxQueue: 8, rejected: 2 });
    s = advance(s, { t: 750, stats: full(1) });
    expect(s.rejected).toBe(0);
    s = advance(s, { t: 1000, stats: full(2) });
    expect(s.rejected).toBe(1);
  });

  it('gives a lane freed in the same snapshot to the new request', () => {
    const s = play([
      [0, stats([['a', 1], ['b', 1]])],
      [250, stats([['b', 2], ['c', 0, true]])],
    ]);
    expect(track(s, 'c').lane).toBe(0);
    expect(track(s, 'b').lane).toBe(1);
  });

  it('keeps a track exactly at the window edge and drops it one ms later', () => {
    const frames: Array<[number, ServerStats]> = [[0, stats([['a', 1]])], [250, stats([])]];
    expect(play([...frames, [20_000, stats([])]]).tracks).toHaveLength(1);
    expect(play([...frames, [20_001, stats([])]]).tracks).toHaveLength(0);
  });

  it('rebases when the rejected counter drops by one', () => {
    const rej = (n: number) => stats([], { totals: { requests: 0, completed: 0, rejected_429: n, cancelled: 0, errors: 0, tokens_generated: 0 } });
    const s = play([[0, rej(5)], [250, rej(7)], [500, rej(6)]]);
    expect(s.rejected).toBe(0);
    expect(advance(s, { t: 750, stats: rej(7) }).rejected).toBe(1);
  });

  it('shows one lane with batching off even when max_batch says 4', () => {
    expect(play([[0, stats([], { batching: 'off', max_batch: 4 })]]).lanes).toBe(1);
  });
});
