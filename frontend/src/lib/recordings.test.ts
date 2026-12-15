import { describe, expect, it } from 'vitest';
import { loadRecordings } from './recordings';

const rec = (label: string, at: string) => ({ format: 1, label, recorded_at: at, source: 's', interval_ms: 250, frames: [{ t: 0, stats: null }] });

describe('loadRecordings', () => {
  it('drops invalid files and sorts newest first', () => {
    const list = loadRecordings({
      a: rec('old', '2026-12-01T10:00:00+05:30'),
      b: { format: 9 },
      c: rec('new', '2026-12-15T10:00:00+05:30'),
    });
    expect(list.map((r) => r.label)).toEqual(['new', 'old']);
  });

  it('gives an empty list when there are no files', () => {
    expect(loadRecordings({})).toEqual([]);
  });
});
