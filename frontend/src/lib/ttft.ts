import type { TtftHistogram } from '../api/types';

export interface RecentTtft {
  count: number;
  medianLe: number;
}

const perBucket = (h: TtftHistogram) => h.cumulative_counts.map((c, i) => c - (h.cumulative_counts[i - 1] ?? 0));

// Median bucket (upper bound, seconds) of requests that finished between two histograms. Infinity means above the last bucket.
// Any counter that went down means the server restarted, so there is nothing to compare.
export function recentTtft(older: TtftHistogram | null | undefined, newer: TtftHistogram): RecentTtft | null {
  if (!older || older.le.length !== newer.le.length || older.le.some((v, i) => v !== newer.le[i])) return null;
  const before = perBucket(older);
  const after = perBucket(newer);
  if (after.some((n, i) => n < before[i]) || newer.count < older.count || newer.sum_s < older.sum_s) return null;
  const count = newer.count - older.count;
  if (count === 0) return null;
  const rank = Math.ceil(count / 2);
  const i = newer.cumulative_counts.findIndex((c, k) => c - older.cumulative_counts[k] >= rank);
  return { count, medianLe: i < 0 ? Infinity : newer.le[i] };
}

// Infinity means above the last bucket, so the text names that bucket's bound from the histogram.
export function ttftLabel(medianLe: number, le: number[]): string {
  if (Number.isFinite(medianLe)) return `under ${medianLe} s`;
  const top = le[le.length - 1];
  return top === undefined ? 'above the slowest bucket' : `over ${top} s`;
}
