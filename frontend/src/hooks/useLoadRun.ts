import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, isAbort, streamChat } from '../api/client';
import { LOAD_PROMPTS } from '../lib/presets';
import { summariseRun, type LoadConfig, type LoadSummary, type RequestSample } from '../lib/summarise';

export interface LoadProgress {
  running: boolean;
  stopped: boolean;
  done: number;
  planned: number;
  ok: number;
  rejected429: number;
  errors: number;
}

const IDLE: LoadProgress = { running: false, stopped: false, done: 0, planned: 0, ok: 0, rejected429: 0, errors: 0 };

export function useLoadRun(batching: string | undefined, onFinished: (run: LoadSummary) => void) {
  const [progress, setProgress] = useState<LoadProgress>(IDLE);
  const controller = useRef<AbortController | null>(null);
  const batchingRef = useRef(batching);
  batchingRef.current = batching;
  const finishedRef = useRef(onFinished);
  finishedRef.current = onFinished;

  useEffect(() => () => controller.current?.abort(), []);

  const start = useCallback(async (cfg: LoadConfig) => {
    const ctl = new AbortController();
    controller.current = ctl;
    const planned = cfg.users * cfg.requestsPerUser;
    const samples: RequestSample[] = [];
    const t0 = performance.now();
    const batchingAtStart = batchingRef.current ?? 'unknown';

    const publish = (running: boolean) =>
      setProgress({
        running,
        stopped: ctl.signal.aborted,
        done: samples.length,
        planned,
        ok: samples.filter((s) => s.kind === 'ok').length,
        rejected429: samples.filter((s) => s.kind === 'rejected').length,
        errors: samples.filter((s) => s.kind === 'error').length,
      });
    publish(true);

    const oneRequest = async (prompt: string) => {
      const began = performance.now();
      let firstAt: number | null = null;
      try {
        const end = await streamChat(
          { messages: [{ role: 'user', content: prompt }], max_tokens: cfg.maxTokens, temperature: 0 },
          {
            onContent: () => {
              firstAt ??= performance.now();
            },
          },
          ctl.signal
        );
        if (end.streamError) {
          samples.push({ kind: 'error' });
          return;
        }
        const tokens = end.usage?.completion_tokens ?? 0;
        const decodeSeconds = firstAt === null ? 0 : (performance.now() - firstAt) / 1000;
        samples.push({
          kind: 'ok',
          tokens,
          ttftMs: firstAt === null ? null : firstAt - began,
          tokPerSec: tokens > 1 && decodeSeconds > 0 ? (tokens - 1) / decodeSeconds : null,
        });
      } catch (err) {
        if (isAbort(err)) throw err;
        samples.push({ kind: err instanceof ApiError && err.status === 429 ? 'rejected' : 'error' });
      } finally {
        publish(true);
      }
    };

    const client = async (clientIndex: number) => {
      for (let i = 0; i < cfg.requestsPerUser; i += 1) {
        if (ctl.signal.aborted) return;
        await oneRequest(LOAD_PROMPTS[(clientIndex + i * cfg.users) % LOAD_PROMPTS.length]);
      }
    };

    await Promise.allSettled(Array.from({ length: cfg.users }, (_, i) => client(i)));

    publish(false);
    controller.current = null;
    if (ctl.signal.aborted) return;
    finishedRef.current(summariseRun(samples, (performance.now() - t0) / 1000, cfg, batchingAtStart, Date.now()));
  }, []);

  const stop = useCallback(() => controller.current?.abort(), []);

  return { progress, start, stop };
}
