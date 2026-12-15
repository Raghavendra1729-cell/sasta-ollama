import type { ServerStats } from '../api/types';
import type { BoardStats } from './timeline';

const KEPT = [
  'active',
  'waiting',
  'prefilling',
  'max_batch',
  'max_queue',
  'rows',
  'total_tokens_per_sec',
  'totals',
  'ttft_histogram',
  'batching',
] as const;

export type TrimmedStats = BoardStats;

export interface Recording {
  format: 1;
  label: string;
  recorded_at: string;
  source: string;
  interval_ms: number;
  frames: Array<{ t: number; stats: TrimmedStats | null }>;
}

export function trimStats(stats: ServerStats): TrimmedStats {
  return Object.fromEntries(KEPT.map((k) => [k, stats[k]])) as TrimmedStats;
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const isNum = (v: unknown) => typeof v === 'number' && Number.isFinite(v);

function validStats(v: unknown): boolean {
  return (
    isObj(v) &&
    ['active', 'waiting', 'max_batch', 'max_queue', 'total_tokens_per_sec'].every((k) => isNum(v[k])) &&
    Array.isArray(v.rows) &&
    isObj(v.totals) &&
    isObj(v.ttft_histogram) &&
    (v.batching === 'on' || v.batching === 'off')
  );
}

export function parseRecording(raw: unknown): Recording | null {
  if (!isObj(raw) || raw.format !== 1) return null;
  if (typeof raw.label !== 'string' || typeof raw.recorded_at !== 'string' || typeof raw.source !== 'string') return null;
  if (!isNum(raw.interval_ms) || !Array.isArray(raw.frames) || raw.frames.length === 0) return null;
  let last = -Infinity;
  for (const f of raw.frames) {
    if (!isObj(f) || !isNum(f.t) || (f.stats !== null && !validStats(f.stats))) return null;
    if ((f.t as number) < last) return null;
    last = f.t as number;
  }
  return raw as unknown as Recording;
}

// Shown as written in recorded_at, not converted to the viewer's time zone.
export function recordedDate(rec: Recording): string {
  const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/.exec(rec.recorded_at);
  return m ? `${m[1]} ${m[2]}` : rec.recorded_at;
}
