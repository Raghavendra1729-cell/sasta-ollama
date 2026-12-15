import { describe, expect, it } from 'vitest';
import { summariseRun, type RequestSample } from './summarise';

const ok = (tokens: number, ttftMs: number | null, tokPerSec: number | null): RequestSample => ({ kind: 'ok', tokens, ttftMs, tokPerSec });

const cfg = (users: number) => ({ users, maxTokens: 128, requestsPerUser: 3 });

describe('summariseRun', () => {
  it('takes medians of first token time and per-request rate and divides tokens by wall time', () => {
    const s = summariseRun([ok(100, 300, 20), ok(50, 100, 10), ok(50, 200, 30)], 4, cfg(2), 'on', 7);
    expect(s).toMatchObject({ users: 2, maxTokens: 128, requestsPerUser: 3, finishedAt: 7, batching: 'on', ok: 3, ttftP50: 200, tpsP50: 20, totalTps: 50 });
  });

  it('counts 429s and errors apart from ok requests and keeps their tokens out of the total', () => {
    const s = summariseRun([ok(40, 100, 10), { kind: 'rejected' }, { kind: 'rejected' }, { kind: 'error' }], 2, cfg(4), 'off', 7);
    expect([s.ok, s.rejected429, s.errors, s.totalTps]).toEqual([1, 2, 1, 20]);
  });

  it('reports no numbers when no request succeeded', () => {
    const s = summariseRun([{ kind: 'rejected' }, { kind: 'error' }], 3, cfg(1), 'on', 7);
    expect([s.ttftP50, s.tpsP50, s.totalTps]).toEqual([null, null, null]);
  });

  it('skips requests that never produced a first token when taking medians', () => {
    const s = summariseRun([ok(0, null, null), ok(10, 90, 5)], 1, cfg(1), 'on', 7);
    expect([s.ttftP50, s.tpsP50]).toEqual([90, 5]);
  });
});
