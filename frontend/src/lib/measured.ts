import type { BenchSeries, BenchSummary } from './benchSummary';
import { one } from './format';

const ON = 'sasta-batching-on';
const OFF = 'sasta-batching-off';
const REFERENCE = 'mlx-lm-server';

export interface MeasuredComparison {
  scenario: string;
  on: BenchSeries;
  off: BenchSeries;
  reference: BenchSeries | null;
  others: BenchSeries[];
}

const time = (s: BenchSeries) => Date.parse(s.date) || 0;

// Equal dates fall back to the file name so the pick never depends on file order.
const later = (a: BenchSeries, b: BenchSeries) => (time(a) !== time(b) ? time(a) > time(b) : a.file > b.file);

// "sasta-batching-on" gives "", "sasta-batching-on-long" gives "-long", "sasta-batching-online" gives null.
function scenarioOf(label: string, server: string): string | null {
  if (label === server) return '';
  return label.startsWith(`${server}-`) ? label.slice(server.length) : null;
}

function newestByScenario(series: BenchSeries[], server: string): Map<string, BenchSeries> {
  const newest = new Map<string, BenchSeries>();
  for (const s of series) {
    const scenario = scenarioOf(s.label, server);
    if (scenario === null) continue;
    const known = newest.get(scenario);
    if (!known || later(s, known)) newest.set(scenario, s);
  }
  return newest;
}

/** The newest scenario measured with batching on and off, next to mlx_lm.server in the same scenario. */
export function pickComparison({ series }: BenchSummary): MeasuredComparison | null {
  const offRuns = newestByScenario(series, OFF);
  const pairs = [...newestByScenario(series, ON)].flatMap(([scenario, on]) => {
    const off = offRuns.get(scenario);
    return off && on.levels.length >= 2 && off.levels.length >= 2 ? [{ scenario, on, off }] : [];
  });
  if (pairs.length === 0) return null;

  const age = (p: (typeof pairs)[number]) => Math.max(time(p.on), time(p.off));
  const best = pairs.reduce((a, b) => (age(b) > age(a) || (age(b) === age(a) && b.scenario < a.scenario) ? b : a));
  const reference = newestByScenario(series, REFERENCE).get(best.scenario) ?? null;
  const used = [best.on, best.off, reference];
  return { ...best, reference, others: series.filter((s) => !used.includes(s)) };
}

export function measuredFor(
  comparison: MeasuredComparison | null,
  users: number,
  batching: 'on' | 'off'
): number | null {
  const series = comparison && comparison[batching];
  return series?.levels.find((l) => l.users === users)?.totalTokS ?? null;
}

// The line on the live chart: the largest measured user count that does not exceed the busy slots.
export function measuredAtOrBelow(
  comparison: MeasuredComparison | null,
  busy: number,
  batching: 'on' | 'off'
): { users: number; totalTokS: number } | null {
  const levels = comparison?.[batching].levels.filter((l) => l.users <= busy) ?? [];
  const top = levels.reduce<(typeof levels)[number] | null>((r, l) => (r && r.users > l.users ? r : l), null);
  return top && { users: top.users, totalTokS: top.totalTokS };
}

export function formatTtft(ms: number): string {
  return ms >= 1000 ? `${one(ms / 1000)} s` : `${Math.round(ms)} ms`;
}

/** With and without batching, at the largest number of users that both were measured with. */
export function comparisonSentence({ on, off }: MeasuredComparison): string | null {
  const offAt = (users: number) => off.levels.find((l) => l.users === users);
  const onL = on.levels.filter((l) => offAt(l.users)).pop();
  const offL = onL && offAt(onL.users);
  if (!onL || !offL) return null;
  const users = `${onL.users} ${onL.users === 1 ? 'user' : 'users'}`;
  return `${users}: ${one(onL.totalTokS)} tok/s with batching and ${one(offL.totalTokS)} without, first token in ${formatTtft(onL.ttftP50Ms)} instead of ${formatTtft(offL.ttftP50Ms)}.`;
}
