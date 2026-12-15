import { useState } from 'react';
import type { TtftHistogram } from '../api/types';
import { advance, emptyTimeline, WINDOW_MS, type Snapshot, type TimelineState } from '../lib/timeline';
import { recentTtft, type RecentTtft } from '../lib/ttft';

const TTFT_SPAN_MS = 10_000;

interface Held {
  timeline: TimelineState;
  now: number;
  histograms: Array<{ t: number; histogram: TtftHistogram }>;
  ttft: RecentTtft | null;
}

export interface StatsTimeline {
  timeline: TimelineState;
  now: number;
  windowMs: number;
  ttft: RecentTtft | null;
}

const start: Held = { timeline: emptyTimeline(), now: 0, histograms: [], ttft: null };

function step(prev: Held, snap: Snapshot): Held {
  const timeline = advance(prev.timeline, snap);
  if (!snap.stats) return { ...start, timeline, now: prev.now };
  const histogram = snap.stats.ttft_histogram;
  const histograms = [...prev.histograms, { t: snap.t, histogram }].filter((x) => x.t >= snap.t - WINDOW_MS);
  const older = histograms.find((x) => x.t >= snap.t - TTFT_SPAN_MS);
  return { timeline, now: snap.t, histograms, ttft: older ? recentTtft(older.histogram, histogram) : null };
}

// Advances once per new snapshot object, so callers must pass one stable object per sample.
// It never reads the clock, so a recorded snapshot played back later works the same.
export function useStatsTimeline(snapshot: Snapshot | null): StatsTimeline {
  const [state, setState] = useState<{ seen: Snapshot | null; held: Held }>(() => ({ seen: null, held: start }));
  let { held } = state;
  if (snapshot !== state.seen) {
    held = step(held, snapshot ?? { t: held.now, stats: null });
    setState({ seen: snapshot, held });
  }
  return { timeline: held.timeline, now: held.now, windowMs: WINDOW_MS, ttft: held.ttft };
}
