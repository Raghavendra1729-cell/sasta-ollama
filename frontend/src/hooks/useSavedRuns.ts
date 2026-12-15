import { useCallback, useState } from 'react';
import type { LoadSummary } from '../lib/summarise';

const KEY = 'sasta.loadRuns';
const KEEP = 4;

const numberOrNull = (v: unknown) => v === null || (typeof v === 'number' && Number.isFinite(v));
const finite = (v: unknown) => typeof v === 'number' && Number.isFinite(v);

function validRun(r: unknown): r is LoadSummary {
  if (typeof r !== 'object' || r === null) return false;
  const o = r as Record<string, unknown>;
  return (
    ['users', 'maxTokens', 'requestsPerUser', 'finishedAt', 'ok', 'rejected429', 'errors'].every((k) => finite(o[k])) &&
    typeof o.batching === 'string' &&
    ['ttftP50', 'tpsP50', 'totalTps'].every((k) => numberOrNull(o[k]))
  );
}

export function parseSavedRuns(raw: string | null): LoadSummary[] {
  try {
    const value = raw ? JSON.parse(raw) : [];
    return Array.isArray(value) ? value.filter(validRun).slice(0, KEEP) : [];
  } catch {
    return [];
  }
}

function read(): LoadSummary[] {
  try {
    return parseSavedRuns(window.localStorage.getItem(KEY));
  } catch {
    return [];
  }
}

export function useSavedRuns() {
  const [runs, setRuns] = useState<LoadSummary[]>(read);
  const add = useCallback((run: LoadSummary) => {
    const next = [run, ...read()].slice(0, KEEP);
    setRuns(next);
    try {
      window.localStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      // storage full or blocked; the table still shows this session's runs
    }
  }, []);
  return { runs, add };
}
