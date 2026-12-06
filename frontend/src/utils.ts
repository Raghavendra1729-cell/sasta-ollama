const integerFormatter = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const oneDecimalFormatter = new Intl.NumberFormat('en-US', {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const twoDecimalFormatter = new Intl.NumberFormat('en-US', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

export function formatInt(value: number | undefined | null): string {
  if (value === undefined || value === null || !Number.isFinite(value)) return '—';
  return integerFormatter.format(Math.round(value));
}

export function formatOneDecimal(value: number | undefined | null): string {
  if (value === undefined || value === null || !Number.isFinite(value)) return '—';
  return oneDecimalFormatter.format(value);
}

export function formatTwoDecimal(value: number | undefined | null): string {
  if (value === undefined || value === null || !Number.isFinite(value)) return '—';
  return twoDecimalFormatter.format(value);
}

export function visualizeToken(raw: string): string {
  if (raw === '') return '∅';
  return raw
    .replace(/\r/g, '␍')
    .replace(/\n/g, '↵')
    .replace(/\t/g, '⇥')
    .replace(/ /g, '·');
}

export function estimateApproxTokens(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return Math.max(1, Math.ceil(trimmed.length / 4));
}

export function formatModelLabel(model: string | null | undefined): string {
  if (!model) return '';
  const parts = model.split('/');
  return parts[parts.length - 1] || model;
}

export function formatUptime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0s';
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m ${rem}s`;
  if (m > 0) return `${m}m ${rem}s`;
  return `${rem}s`;
}

export function formatMs(ms: number | undefined | null): string {
  if (ms === undefined || ms === null || !Number.isFinite(ms)) return '—';
  if (ms >= 100) return `${formatInt(ms)}\u00A0ms`;
  return `${formatOneDecimal(ms)}\u00A0ms`;
}

export function formatTps(tps: number | undefined | null): string {
  if (tps === undefined || tps === null || !Number.isFinite(tps)) return '—';
  return formatOneDecimal(tps);
}

export function formatPercent(prob: number): string {
  const pct = Math.max(0, Math.min(100, prob * 100));
  return `${formatOneDecimal(pct)}%`;
}
