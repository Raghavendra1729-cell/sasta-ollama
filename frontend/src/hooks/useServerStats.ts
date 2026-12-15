import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, fetchHealth, fetchStats } from '../api/client';
import type { Health, ServerStats } from '../api/types';
import { pushSample, type Sample } from '../lib/history';
import { createPoller, type Poller } from '../lib/poller';
import type { LiveSnapshot } from '../lib/timeline';

export type ServerStatus = 'connecting' | 'loading' | 'ready' | 'error' | 'unreachable' | 'needs-secret';

export interface ServerState {
  status: ServerStatus;
  health: Health | null;
  stats: ServerStats | null;
  snapshot: LiveSnapshot | null;
  history: Sample[];
  retry: () => void;
  authFailures: number;
}

const FAST_MS = 250;
const SLOW_MS = 1000;

export const pollMs = (fast: boolean) => (fast && !reducedMotion() ? FAST_MS : SLOW_MS);

const reducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
const visible = () => document.visibilityState === 'visible';

export function useServerStats({ fast }: { fast: boolean }): ServerState {
  const [status, setStatus] = useState<ServerStatus>('connecting');
  const [health, setHealth] = useState<Health | null>(null);
  const [snapshot, setSnapshot] = useState<LiveSnapshot | null>(null);
  const [history, setHistory] = useState<Sample[]>([]);
  const [authFailures, setAuthFailures] = useState(0);
  const poller = useRef<Poller | null>(null);
  const needsSecret = useRef(false);
  const fastRef = useRef(fast);
  fastRef.current = fast;

  useEffect(() => {
    const clear = () => {
      setHealth(null);
      setSnapshot(null);
      setHistory([]);
    };

    const tick = async (signal: AbortSignal) => {
      try {
        const h = await fetchHealth(signal);
        if (signal.aborted) return;
        if (h.status !== 'ok') {
          setHealth(h);
          setStatus(h.status === 'error' ? 'error' : 'loading');
          setSnapshot(null);
          setHistory([]);
          return;
        }
        const stats = await fetchStats(signal);
        if (signal.aborted) return;
        const t = performance.now();
        setHealth(h);
        setSnapshot({ t, stats });
        setStatus('ready');
        setHistory((prev) => pushSample(prev, { t, tps: stats.total_tokens_per_sec, waiting: stats.waiting }));
      } catch (err) {
        if (signal.aborted) return;
        if (err instanceof ApiError && err.status === 401) {
          setAuthFailures((n) => n + 1);
          setStatus('needs-secret');
          needsSecret.current = true;
          p.stop();
        } else if (err instanceof ApiError && err.status === 503) setStatus('loading');
        else setStatus('unreachable');
        clear();
      }
    };

    const interval = () => pollMs(fastRef.current);
    const p = createPoller(tick, interval);
    poller.current = p;
    const sync = () => {
      if (!visible()) p.stop();
      else if (!needsSecret.current) p.restart();
    };
    sync();
    document.addEventListener('visibilitychange', sync);
    return () => {
      document.removeEventListener('visibilitychange', sync);
      p.stop();
      poller.current = null;
    };
  }, []);

  const retry = useCallback(() => {
    needsSecret.current = false;
    if (visible()) poller.current?.restart();
  }, []);
  return { status, health, stats: snapshot?.stats ?? null, snapshot, history, retry, authFailures };
}
