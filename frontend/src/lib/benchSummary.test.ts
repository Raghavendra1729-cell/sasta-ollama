// @vitest-environment node
import { describe, expect, it } from 'vitest';
import virtualSummary from 'virtual:bench-summary';
import { fileURLToPath } from 'node:url';
import { readBenchFiles } from '../../scripts/benchFiles';
import { summariseBench } from './benchSummary';

function file(name: string, label: string, date: string, tokS: number, extra: object = {}) {
  return {
    name,
    data: {
      label,
      settings: { date, ...extra },
      levels: [{ users: 1, summary: { total_tok_s: tokS, ttft_p50: 110.4 } }],
    },
  };
}

describe('summariseBench', () => {
  it('keeps the newest file per label by settings.date, across time zones', () => {
    const { series } = summariseBench([
      file('old.json', 'on', '2026-12-14T18:00:00+05:30', 20),
      file('newest.json', 'on', '2026-12-14T20:30:00+05:30', 31.24, {
        max_tokens: 128,
        machine: { cpu: 'Apple M2' },
      }),
      file('middle.json', 'on', '2026-12-14T14:00:00Z', 25),
    ]);

    expect(series).toEqual([
      {
        label: 'on',
        file: 'newest.json',
        date: '2026-12-14T20:30:00+05:30',
        machine: 'Apple M2',
        maxTokens: 128,
        levels: [{ users: 1, totalTokS: 31.2, ttftP50Ms: 110 }],
      },
    ]);
  });

  it('skips files that do not have the benchmark shape', () => {
    const date = '2026-12-14T20:00:00Z';
    const { series } = summariseBench([
      { name: 'null.json', data: null },
      { name: 'array.json', data: [] },
      {
        name: 'soak.json',
        data: { label: 'soak', settings: { date }, summary: { total_tok_s: 63.7 } },
      },
      { name: 'scaling.json', data: { label: 'scaling', date, rows: {} } },
      { name: 'empty.json', data: { label: 'empty', settings: { date }, levels: [] } },
      {
        name: 'bad-level.json',
        data: {
          label: 'bad',
          settings: { date },
          levels: [
            { users: 1, summary: { total_tok_s: 30, ttft_p50: 100 } },
            { users: '2', summary: { total_tok_s: 50, ttft_p50: 120 } },
          ],
        },
      },
      file('nan.json', 'nan', date, Number.NaN),
      file('good.json', 'good', date, 40),
    ]);

    expect(series.map((s) => s.file)).toEqual(['good.json']);
    expect(series[0].machine).toBeNull();
    expect(series[0].maxTokens).toBeNull();
  });

  it('sorts series by label and levels by users', () => {
    const date = '2026-12-14T20:00:00Z';
    const unsorted = file('z.json', 'zeta', date, 0);
    unsorted.data.levels = [8, 1, 4].map((users) => ({
      users,
      summary: { total_tok_s: users + 0.55, ttft_p50: 100 },
    }));
    const { series } = summariseBench([unsorted, file('a.json', 'alpha', date, 5)]);

    expect(series.map((s) => s.label)).toEqual(['alpha', 'zeta']);
    expect(series[1].levels.map((l) => l.users)).toEqual([1, 4, 8]);
    expect(series[1].levels[0].totalTokS).toBe(1.6);
  });

  it('matches the virtual module built from ../bench/results', () => {
    const dir = fileURLToPath(new URL('../../../bench/results', import.meta.url));
    expect(virtualSummary).toEqual(summariseBench(readBenchFiles(dir)));
  });
});
