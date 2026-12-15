import { describe, expect, it } from 'vitest';
import type { ServerStats } from '../api/types';
import { parseRecording, recordedDate, trimStats } from './recording';

const full = {
  active: 1, waiting: 2, prefilling: false, max_batch: 4, max_queue: 8,
  rows: [{ id: 'a', generated: 3, max_tokens: 128 }], total_tokens_per_sec: 31.2,
  memory_gb: 9, memory_bytes: 9e9, avg_ttft_ms: 5, avg_decode_tps: 7,
  totals: { requests: 1, completed: 0, rejected_429: 0, cancelled: 0, errors: 0, tokens_generated: 3 },
  ttft_histogram: { le: [0.5], cumulative_counts: [1], count: 1, sum_s: 0.3 },
  batching: 'off',
  prefix_cache: { entries: 0, max_entries: 0, memory_mb: 0, max_memory_mb: 0, hits: 0, misses: 0, evictions: 0, hit_rate: 0 },
} as ServerStats;

const rec = (frames: unknown[], over: object = {}) => ({
  format: 1, label: 'x', recorded_at: '2026-12-15T10:00:00+05:30', source: 's', interval_ms: 250, frames, ...over,
});

describe('trimStats', () => {
  it('keeps only the fields the timeline and headline use', () => {
    const t = trimStats(full);
    expect(Object.keys(t).sort()).toEqual(
      ['active', 'batching', 'max_batch', 'max_queue', 'prefilling', 'rows', 'total_tokens_per_sec', 'totals', 'ttft_histogram', 'waiting']
    );
  });
});

describe('parseRecording', () => {
  it('accepts a valid recording with a failed poll', () => {
    expect(parseRecording(rec([{ t: 0, stats: trimStats(full) }, { t: 251, stats: null }]))).not.toBeNull();
  });

  it('rejects other formats, empty frames, unsorted frames and malformed stats', () => {
    expect(parseRecording(rec([{ t: 0, stats: null }], { format: 2 }))).toBeNull();
    expect(parseRecording(rec([]))).toBeNull();
    expect(parseRecording(rec([{ t: 300, stats: null }, { t: 100, stats: null }]))).toBeNull();
    expect(parseRecording(rec([{ t: 0, stats: { active: 1 } }]))).toBeNull();
    expect(parseRecording(rec([{ t: 0, stats: null }], { label: 4 }))).toBeNull();
    expect(parseRecording(null)).toBeNull();
  });
});

describe('recordedDate', () => {
  it('shows the date and time as written, whatever the offset', () => {
    expect(recordedDate(rec([{ t: 0, stats: null }]) as never)).toBe('2026-12-15 10:00');
    expect(recordedDate({ recorded_at: '2026-12-15T23:30:00-08:00' } as never)).toBe('2026-12-15 23:30');
  });
});
