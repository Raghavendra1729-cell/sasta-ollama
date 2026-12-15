import { useCallback, useEffect, useRef, useState } from 'react';
import type { Top5Entry } from '../api/types';

export type CheckStatus = 'idle' | 'running' | 'pass' | 'fail';

export interface Suite {
  ready: boolean;
  busy: boolean;
  resetKey: number;
  claim: () => boolean;
  release: () => void;
  register: (id: string, run: () => Promise<void>) => void;
  report: (id: string, status: CheckStatus) => void;
}

export interface Outcome<R> {
  passed: boolean;
  result: R;
}

export function useLiveCheck<R>(
  suite: Suite,
  id: string,
  execute: (setPhase: (text: string) => void) => Promise<Outcome<R>>
) {
  const [status, setStatus] = useState<CheckStatus>('idle');
  const [result, setResult] = useState<R | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [phase, setPhase] = useState('');

  const runInner = async () => {
    setStatus('running');
    setError(null);
    try {
      const out = await execute(setPhase);
      setResult(out.result);
      setStatus(out.passed ? 'pass' : 'fail');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The test failed unexpectedly');
      setStatus('fail');
    } finally {
      setPhase('');
    }
  };

  // The effects below register once, so they call through this ref to run the newest closure with the current inputs.
  const latest = useRef(runInner);
  latest.current = runInner;
  const { register, report, resetKey, claim, release } = suite;

  useEffect(() => register(id, () => latest.current()), [register, id]);
  useEffect(() => report(id, status), [report, id, status]);
  useEffect(() => {
    setStatus('idle');
    setResult(null);
    setError(null);
  }, [resetKey]);

  const trigger = useCallback(async () => {
    if (!claim()) return;
    try {
      await latest.current();
    } finally {
      release();
    }
  }, [claim, release]);

  return { status, result, error, phase, trigger };
}

export function isValidTop5(entries: Top5Entry[], requireFive: boolean): boolean {
  if (requireFive ? entries.length !== 5 : entries.length === 0 || entries.length > 5) return false;
  let sum = 0;
  for (let i = 0; i < entries.length; i += 1) {
    const p = entries[i].p;
    if (!Number.isFinite(p) || p < 0 || p > 1) return false;
    if (i > 0 && p > entries[i - 1].p + 0.0005) return false;
    sum += p;
  }
  return sum <= 1.01;
}
