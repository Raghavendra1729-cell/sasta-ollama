import { percentile } from './format';

export type RequestSample =
  | { kind: 'ok'; tokens: number; ttftMs: number | null; tokPerSec: number | null }
  | { kind: 'rejected' }
  | { kind: 'error' };

export interface LoadConfig {
  users: number;
  maxTokens: number;
  requestsPerUser: number;
}

export interface LoadSummary extends LoadConfig {
  finishedAt: number;
  batching: string;
  ok: number;
  rejected429: number;
  errors: number;
  ttftP50: number | null;
  tpsP50: number | null;
  totalTps: number | null;
}

export function summariseRun(
  samples: RequestSample[],
  seconds: number,
  cfg: LoadConfig,
  batching: string,
  finishedAt: number
): LoadSummary {
  const done = samples.filter((s) => s.kind === 'ok');
  const ttfts = done.flatMap((s) => (s.ttftMs === null ? [] : [s.ttftMs]));
  const rates = done.flatMap((s) => (s.tokPerSec === null ? [] : [s.tokPerSec]));
  const tokens = done.reduce((sum, s) => sum + s.tokens, 0);
  return {
    ...cfg,
    finishedAt,
    batching,
    ok: done.length,
    rejected429: samples.filter((s) => s.kind === 'rejected').length,
    errors: samples.filter((s) => s.kind === 'error').length,
    ttftP50: percentile(ttfts, 50),
    tpsP50: percentile(rates, 50),
    totalTps: done.length > 0 && seconds > 0 ? tokens / seconds : null,
  };
}
