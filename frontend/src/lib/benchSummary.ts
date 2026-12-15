export interface BenchLevel {
  users: number;
  totalTokS: number;
  ttftP50Ms: number;
}

export interface BenchSeries {
  label: string;
  file: string;
  date: string;
  machine: string | null;
  maxTokens: number | null;
  levels: BenchLevel[];
}

export interface BenchSummary {
  series: BenchSeries[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isNewerDate(candidate: string, current: string): boolean {
  const a = Date.parse(candidate);
  const b = Date.parse(current);
  if (!Number.isNaN(a) && !Number.isNaN(b)) {
    return a > b;
  }
  return candidate > current;
}

function parseSeries(fileName: string, data: unknown): BenchSeries | null {
  if (!isRecord(data)) return null;
  if (typeof data.label !== 'string' || data.label.length === 0) return null;
  if (!isRecord(data.settings)) return null;
  if (typeof data.settings.date !== 'string' || data.settings.date.length === 0) return null;
  if (!Array.isArray(data.levels) || data.levels.length === 0) return null;

  const levels: BenchLevel[] = [];
  for (const entry of data.levels) {
    if (!isRecord(entry) || !isFiniteNumber(entry.users) || !isRecord(entry.summary)) {
      return null;
    }
    const { total_tok_s, ttft_p50 } = entry.summary;
    if (!isFiniteNumber(total_tok_s) || !isFiniteNumber(ttft_p50)) {
      return null;
    }
    levels.push({
      users: entry.users,
      totalTokS: Math.round(total_tok_s * 10) / 10,
      ttftP50Ms: Math.round(ttft_p50),
    });
  }

  levels.sort((a, b) => a.users - b.users);

  const machine =
    isRecord(data.settings.machine) && typeof data.settings.machine.cpu === 'string'
      ? data.settings.machine.cpu
      : null;
  const maxTokens = isFiniteNumber(data.settings.max_tokens) ? data.settings.max_tokens : null;

  return {
    label: data.label,
    file: fileName,
    date: data.settings.date,
    machine,
    maxTokens,
    levels,
  };
}

export function summariseBench(files: Array<{ name: string; data: unknown }>): BenchSummary {
  const byLabel = new Map<string, BenchSeries>();

  for (const { name, data } of files) {
    const parsed = parseSeries(name, data);
    if (!parsed) continue;
    const existing = byLabel.get(parsed.label);
    if (!existing || isNewerDate(parsed.date, existing.date) || parsed.date === existing.date) {
      byLabel.set(parsed.label, parsed);
    }
  }

  const series = [...byLabel.values()].sort((a, b) =>
    a.label < b.label ? -1 : a.label > b.label ? 1 : 0
  );

  return { series };
}
