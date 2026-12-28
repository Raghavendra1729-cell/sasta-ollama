import type { ServerStats, StatsRow } from '../api/types';

export interface Track {
  id: string;
  lane: number;
  firstSeen: number;
  decodeSeen: number | null;
  lastSeen: number;
  generated: number;
  live: boolean;
}

export interface TimelineState {
  tracks: Track[];
  lanes: number;
  waiting: number;
  maxQueue: number;
  rejectedBase: number | null;
  rejected: number;
  batching: 'on' | 'off' | null;
}

// What the lanes are drawn from. A recording keeps only this part of /v1/stats.
export interface LaneStats extends Pick<ServerStats, 'waiting' | 'max_batch' | 'max_queue' | 'batching'> {
  rows: Array<Pick<StatsRow, 'id' | 'generated' | 'state'>>;
  totals: Pick<ServerStats['totals'], 'rejected_429'>;
}

export interface Snapshot {
  t: number;
  stats: ServerStats | null;
}

export const WINDOW_MS = 20_000;

export function emptyTimeline(): TimelineState {
  return { tracks: [], lanes: 0, waiting: 0, maxQueue: 0, rejectedBase: null, rejected: 0, batching: null };
}

function lowestFree(held: Set<number>): number {
  let lane = 0;
  while (held.has(lane)) lane += 1;
  return lane;
}

function countRejected(state: TimelineState, counter: number): Pick<TimelineState, 'rejectedBase' | 'rejected'> {
  if (state.rejectedBase === null || counter < state.rejectedBase + state.rejected) {
    return { rejectedBase: counter, rejected: 0 };
  }
  return { rejectedBase: state.rejectedBase, rejected: counter - state.rejectedBase };
}

export function advance(state: TimelineState, snap: { t: number; stats: LaneStats | null }, windowMs = WINDOW_MS): TimelineState {
  const { t, stats } = snap;
  if (!stats) return emptyTimeline();

  const previous = new Map(state.tracks.map((tr) => [tr.id, tr]));
  const inRows = new Set(stats.rows.map((r) => r.id));
  const held = new Set<number>();
  for (const r of stats.rows) {
    const tr = previous.get(r.id);
    if (tr) held.add(tr.lane);
  }

  const next = new Map<string, Track>();
  for (const tr of state.tracks) {
    if (!inRows.has(tr.id)) next.set(tr.id, { ...tr, live: false });
  }
  for (const r of stats.rows) {
    const tr = previous.get(r.id);
    const decoding = r.state !== 'prefill';
    if (tr) {
      next.set(r.id, {
        ...tr,
        lastSeen: t,
        generated: r.generated,
        decodeSeen: tr.decodeSeen ?? (decoding ? t : null),
        live: true,
      });
    } else {
      const lane = lowestFree(held);
      held.add(lane);
      next.set(r.id, { id: r.id, lane, firstSeen: t, decodeSeen: decoding ? t : null, lastSeen: t, generated: r.generated, live: true });
    }
  }

  const tracks = [...next.values()].filter((tr) => tr.lastSeen >= t - windowMs);
  const used = Math.max(0, ...tracks.map((tr) => tr.lane + 1));
  const slots = stats.batching === 'off' ? 1 : stats.max_batch;

  return {
    tracks,
    lanes: Math.max(slots, used),
    waiting: stats.waiting,
    maxQueue: stats.max_queue,
    ...countRejected(state, stats.totals.rejected_429),
    batching: stats.batching,
  };
}
