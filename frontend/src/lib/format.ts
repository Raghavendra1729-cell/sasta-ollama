const nf0 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const missing = (v: number | null | undefined): v is null | undefined =>
  v === null || v === undefined || !Number.isFinite(v);

export const int = (v: number | null | undefined) => (missing(v) ? '-' : nf0.format(v));
export const one = (v: number | null | undefined) => (missing(v) ? '-' : nf1.format(v));
export const two = (v: number | null | undefined) => (missing(v) ? '-' : nf2.format(v));

export function ms(v: number | null | undefined): string {
  if (missing(v)) return '-';
  return v >= 100 ? `${nf0.format(v)} ms` : `${nf1.format(v)} ms`;
}

export const percent = (p: number) => `${nf1.format(Math.min(100, Math.max(0, p * 100)))}%`;

export function showToken(raw: string): string {
  if (raw === '') return '∅';
  return raw
    .replace(/\r/g, '␍')
    .replace(/\n/g, '↵')
    .replace(/\t/g, '⇥')
    .replace(/ /g, '·');
}

export function modelLabel(model: string | null | undefined): string {
  if (!model) return '';
  return model.split('/').pop() || model;
}

// English text has about 4.5 characters per token with this model's tokenizer.
export function approxTokens(text: string): number {
  return Math.ceil(text.trim().length / 4.5);
}

export function percentile(values: number[], p: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.max(1, Math.ceil((p / 100) * sorted.length));
  return sorted[rank - 1];
}

export function clamp(v: number, lo: number, hi: number, fallback: number): number {
  return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback;
}

