import type { BenchSeries, BenchSummary } from './benchSummary';
import { one } from './format';

const ON = 'sasta-batching-on';
const OFF = 'sasta-batching-off';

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

function newest(a: BenchSeries | undefined, b: BenchSeries): BenchSeries {
  return a && later(a, b) ? a : b;
}

// "sasta-batching-on" gives "", "sasta-batching-on-long" gives "-long", "sasta-batching-online" gives null.
function scenarioOf(label: string, prefix: string): string | null {
  if (label === prefix) return '';
  return label.startsWith(`${prefix}-`) ? label.slice(prefix.length) : null;
}

export function pickComparison(summary: BenchSummary): MeasuredComparison | null {
  const on = new Map<string, BenchSeries>();
  const off = new Map<string, BenchSeries>();
  const servers: BenchSeries[] = [];
  for (const s of summary.series) {
    const onKey = scenarioOf(s.label, ON);
    const offKey = scenarioOf(s.label, OFF);
    if (onKey !== null) on.set(onKey, newest(on.get(onKey), s));
    else if (offKey !== null) off.set(offKey, newest(off.get(offKey), s));
    else if (!s.label.startsWith('sasta-')) servers.push(s);
  }

  const complete = new Map<string, { on: BenchSeries; off: BenchSeries }>();
  for (const [scenario, a] of on) {
    const b = off.get(scenario);
    if (b && a.levels.length >= 2 && b.levels.length >= 2) complete.set(scenario, { on: a, off: b });
  }

  let best: { scenario: string; on: BenchSeries; off: BenchSeries } | null = null;
  let bestTime = -Infinity;
  for (const [scenario, pair] of complete) {
    const t = Math.max(time(pair.on), time(pair.off));
    if (t > bestTime || (t === bestTime && best && scenario < best.scenario)) {
      best = { scenario, ...pair };
      bestTime = t;
    }
  }
  if (!best) return null;

  const chosen = best.scenario;
  const named = [...complete.keys()].filter((x) => x !== '');
  const isReference = (s: BenchSeries) => (chosen === '' ? !named.some((x) => s.label.endsWith(x)) : s.label.endsWith(chosen));
  const reference = servers.filter(isReference).reduce<BenchSeries | null>((r, s) => (r && later(r, s) ? r : s), null);

  const used = [best.on, best.off, reference];
  return { ...best, reference, others: summary.series.filter((s) => !used.includes(s)) };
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

export function referenceName(label: string): string {
  return /^(mlx-lm|openai)-server/.test(label) ? 'mlx_lm.server' : label;
}

export function formatTtft(ms: number): string {
  return ms >= 1000 ? `${one(ms / 1000)} s` : `${Math.round(ms)} ms`;
}

export function comparisonSentence(c: MeasuredComparison): string | null {
  const shared = c.on.levels.filter((l) => c.off.levels.some((o) => o.users === l.users));
  const onL = shared[shared.length - 1];
  const offL = onL && c.off.levels.find((o) => o.users === onL.users);
  if (!onL || !offL || offL.totalTokS <= 0) return null;
  const users = `${onL.users} ${onL.users === 1 ? 'user' : 'users'}`;
  return `${users}: ${one(onL.totalTokS)} tok/s with batching and ${one(offL.totalTokS)} without, first token in ${formatTtft(onL.ttftP50Ms)} instead of ${formatTtft(offL.ttftP50Ms)}.`;
}
