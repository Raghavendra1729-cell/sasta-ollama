import committed from 'virtual:bench-summary';
import { describe, expect, it } from 'vitest';
import type { BenchLevel, BenchSeries, BenchSummary } from './benchSummary';
import { comparisonSentence, formatTtft, measuredAtOrBelow, measuredFor, pickComparison, slowedDownNote } from './measured';

function makeSeries(
  label: string,
  date: string,
  levels: BenchLevel[],
  extra: Partial<BenchSeries> = {}
): BenchSeries {
  return {
    label,
    file: `${label}-${date.slice(0, 10)}.json`,
    date,
    machine: 'Apple M2',
    maxTokens: 128,
    levels,
    ...extra,
  };
}

const FOUR_LEVELS_ON: BenchLevel[] = [
  { users: 1, totalTokS: 30.2, ttftP50Ms: 129 },
  { users: 2, totalTokS: 42.1, ttftP50Ms: 162 },
  { users: 4, totalTokS: 67.9, ttftP50Ms: 244 },
  { users: 8, totalTokS: 93.2, ttftP50Ms: 339 },
];

const FOUR_LEVELS_OFF: BenchLevel[] = [
  { users: 1, totalTokS: 30.3, ttftP50Ms: 121 },
  { users: 2, totalTokS: 30.4, ttftP50Ms: 1126 },
  { users: 4, totalTokS: 31.0, ttftP50Ms: 3228 },
  { users: 8, totalTokS: 22.2, ttftP50Ms: 10055 },
];

const FOUR_LEVELS_REF: BenchLevel[] = [
  { users: 1, totalTokS: 35.8, ttftP50Ms: 69 },
  { users: 2, totalTokS: 51.7, ttftP50Ms: 92 },
  { users: 4, totalTokS: 87.8, ttftP50Ms: 111 },
  { users: 8, totalTokS: 160.7, ttftP50Ms: 119 },
];

describe('pickComparison', () => {
  it('picks the default scenario pair, matches mlx-lm-server, and keeps single-level extra runs in others', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('mlx-lm-server', '2026-12-14T20:45:33+05:30', FOUR_LEVELS_REF),
        makeSeries('sasta-batching-off', '2026-12-14T20:24:21+05:30', FOUR_LEVELS_OFF),
        makeSeries('sasta-batching-off-8-users-extra', '2026-12-14T20:39:36+05:30', [
          { users: 8, totalTokS: 30.0, ttftP50Ms: 29982 },
        ]),
        makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-on-8-users-extra', '2026-12-14T20:42:25+05:30', [
          { users: 8, totalTokS: 157.6, ttftP50Ms: 1495 },
        ]),
      ],
    };

    const result = pickComparison(summary);
    expect(result).not.toBeNull();
    expect(result!.scenario).toBe('');
    expect(result!.on.label).toBe('sasta-batching-on');
    expect(result!.off.label).toBe('sasta-batching-off');
    expect(result!.reference?.label).toBe('mlx-lm-server');
    expect(result!.others.map((s) => s.label)).toEqual([
      'sasta-batching-off-8-users-extra',
      'sasta-batching-on-8-users-extra',
    ]);
  });

  it('picks the newest complete scenario in suffixed label style and matches reference by suffix', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('mlx-lm-server', '2026-12-14T20:45:33+05:30', FOUR_LEVELS_REF),
        makeSeries('mlx-lm-server-distinct', '2026-12-15T10:30:00+05:30', FOUR_LEVELS_REF),
        makeSeries('sasta-batching-off', '2026-12-14T20:24:21+05:30', FOUR_LEVELS_OFF),
        makeSeries('sasta-batching-off-distinct', '2026-12-15T10:15:00+05:30', FOUR_LEVELS_OFF),
        makeSeries('sasta-batching-off-long-burst', '2026-12-15T11:00:00+05:30', FOUR_LEVELS_OFF),
        makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-on-distinct', '2026-12-15T10:20:00+05:30', FOUR_LEVELS_ON),
      ],
    };

    const result = pickComparison(summary);
    expect(result).not.toBeNull();
    expect(result!.scenario).toBe('-distinct');
    expect(result!.on.label).toBe('sasta-batching-on-distinct');
    expect(result!.off.label).toBe('sasta-batching-off-distinct');
    expect(result!.reference?.label).toBe('mlx-lm-server-distinct');
    expect(result!.others.map((s) => s.label)).toEqual([
      'mlx-lm-server',
      'sasta-batching-off',
      'sasta-batching-off-long-burst',
      'sasta-batching-on',
    ]);
  });

  it('returns null reference when no non-sasta series matches the chosen scenario suffix', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('mlx-lm-server', '2026-12-14T20:45:33+05:30', FOUR_LEVELS_REF),
        makeSeries('sasta-batching-off-distinct', '2026-12-15T10:15:00+05:30', FOUR_LEVELS_OFF),
        makeSeries('sasta-batching-on-distinct', '2026-12-15T10:20:00+05:30', FOUR_LEVELS_ON),
      ],
    };

    const result = pickComparison(summary);
    expect(result).not.toBeNull();
    expect(result!.scenario).toBe('-distinct');
    expect(result!.reference).toBeNull();
    expect(result!.others.map((s) => s.label)).toEqual(['mlx-lm-server']);
  });

  it('never shows a load test of another server as mlx_lm.server', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('mlx-lm-server-distinct', '2026-12-15T05:45:00+05:30', FOUR_LEVELS_REF),
        makeSeries('openai-server-distinct', '2026-12-20T10:00:00+05:30', FOUR_LEVELS_REF),
        makeSeries('sasta-batching-on-distinct', '2026-12-15T05:14:00+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-off-distinct', '2026-12-15T05:24:00+05:30', FOUR_LEVELS_OFF),
      ],
    };

    const result = pickComparison(summary)!;
    expect(result.reference?.label).toBe('mlx-lm-server-distinct');
    expect(result.others.map((s) => s.label)).toEqual(['openai-server-distinct']);
  });

  it('does not treat sasta-batching-online as batching on', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('sasta-batching-online', '2026-12-16T10:00:00+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-off', '2026-12-14T20:24:21+05:30', FOUR_LEVELS_OFF),
      ],
    };
    const result = pickComparison(summary)!;
    expect(result.on.label).toBe('sasta-batching-on');
    expect(result.reference).toBeNull();
  });

  it('breaks date ties by file name whatever the order', () => {
    const a = makeSeries('sasta-batching-on', '2026-12-14T20:00:00+05:30', FOUR_LEVELS_ON, { file: 'a.json' });
    const b = makeSeries('sasta-batching-on', '2026-12-14T20:00:00+05:30', [...FOUR_LEVELS_ON].reverse(), { file: 'b.json' });
    const off = makeSeries('sasta-batching-off', '2026-12-14T19:00:00+05:30', FOUR_LEVELS_OFF);
    expect(pickComparison({ series: [a, b, off] })!.on.file).toBe('b.json');
    expect(pickComparison({ series: [b, a, off] })!.on.file).toBe('b.json');
  });

  it('never chooses a single-level pair as the main comparison', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('sasta-batching-off-8-users-extra', '2026-12-15T20:39:36+05:30', [
          { users: 8, totalTokS: 30.0, ttftP50Ms: 29982 },
        ]),
        makeSeries('sasta-batching-on-8-users-extra', '2026-12-15T20:42:25+05:30', [
          { users: 8, totalTokS: 157.6, ttftP50Ms: 1495 },
        ]),
      ],
    };

    expect(pickComparison(summary)).toBeNull();
  });

  it('returns null when only batching-on series exist', () => {
    const summary: BenchSummary = {
      series: [
        makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
        makeSeries('mlx-lm-server', '2026-12-14T20:45:33+05:30', FOUR_LEVELS_REF),
      ],
    };

    expect(pickComparison(summary)).toBeNull();
  });

  it('returns null for an empty summary', () => {
    expect(pickComparison({ series: [] })).toBeNull();
  });
});

describe('measuredFor', () => {
  it('returns totalTokS for matching users and batching mode, or null otherwise', () => {
    const comp = pickComparison({
      series: [
        makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-off', '2026-12-14T20:24:21+05:30', FOUR_LEVELS_OFF),
      ],
    });

    expect(measuredFor(comp, 4, 'on')).toBe(67.9);
    expect(measuredFor(comp, 4, 'off')).toBe(31.0);
    expect(measuredFor(comp, 8, 'on')).toBe(93.2);
    expect(measuredFor(comp, 3, 'on')).toBeNull();
    expect(measuredFor(null, 4, 'on')).toBeNull();
  });
});

describe('measuredAtOrBelow', () => {
  const comp = pickComparison({
    series: [
      makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
      makeSeries('sasta-batching-off', '2026-12-14T20:24:21+05:30', FOUR_LEVELS_OFF),
    ],
  });

  it('uses the largest measured user count that does not exceed busy', () => {
    expect(measuredAtOrBelow(comp, 3, 'on')).toEqual({ users: 2, totalTokS: 42.1 });
    expect(measuredAtOrBelow(comp, 4, 'on')).toEqual({ users: 4, totalTokS: 67.9 });
    expect(measuredAtOrBelow(comp, 20, 'off')).toEqual({ users: 8, totalTokS: 22.2 });
  });

  it('returns null with nothing busy or no comparison', () => {
    expect(measuredAtOrBelow(comp, 0, 'on')).toBeNull();
    expect(measuredAtOrBelow(null, 4, 'on')).toBeNull();
  });
});

describe('formatting helpers', () => {
  it('formats first-token time as ms under 1000 and seconds above', () => {
    expect(formatTtft(999)).toBe('999 ms');
    expect(formatTtft(1000)).toBe('1.0 s');
    expect(formatTtft(10055)).toBe('10.1 s');
  });

  const compare = (off: BenchLevel[]) =>
    pickComparison({
      series: [
        makeSeries('sasta-batching-on', '2026-12-14T20:21:08+05:30', FOUR_LEVELS_ON),
        makeSeries('sasta-batching-off', '2026-12-14T20:24:21+05:30', off),
      ],
    })!;

  it('compares at the largest user count when the speed without batching held', () => {
    const steady = FOUR_LEVELS_OFF.map((l) => ({ ...l, totalTokS: 30 }));
    expect(comparisonSentence(compare(steady))).toBe(
      '8 users: 93.2 tok/s with batching and 30.0 without, first token in 339 ms instead of 10.1 s.'
    );
    expect(slowedDownNote(compare(steady))).toBeNull();
  });

  it('leaves out a level where the Mac had slowed down, and says so', () => {
    expect(comparisonSentence(compare(FOUR_LEVELS_OFF))).toBe(
      '4 users: 67.9 tok/s with batching and 31.0 without, first token in 244 ms instead of 3.2 s.'
    );
    expect(slowedDownNote(compare(FOUR_LEVELS_OFF))).toBe(
      'The Mac had slowed down by the run with 8 users and batching off, so its bar is lower than it should be.'
    );
  });
});

describe('the committed result files', () => {
  it('compare at 4 users, as the README does', () => {
    expect(comparisonSentence(pickComparison(committed)!)).toBe(
      '4 users: 96.5 tok/s with batching and 43.0 without, first token in 635 ms instead of 9.1 s.'
    );
  });
});
