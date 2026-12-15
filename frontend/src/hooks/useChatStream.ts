import { useCallback, useRef, useState } from 'react';
import { ApiError, isAbort, streamChat } from '../api/client';
import type { ChatBody, FinishReason, RequestStats } from '../api/types';

export interface Step {
  index: number;
  text: string;
  itlMs: number;
  batchSize: number | null;
  top5: Array<{ token: string; p: number }>;
}

export interface RunError {
  title: string;
  detail: string;
  status?: number;
  retryAfter?: string | null;
}

export type Finish = FinishReason | 'stopped' | 'error';

export interface ChatRun {
  running: boolean;
  steps: Step[];
  stats: RequestStats | null;
  finish: Finish | null;
  error: RunError | null;
}

const EMPTY: ChatRun = { running: false, steps: [], stats: null, finish: null, error: null };

function describe(err: ApiError): RunError {
  const titles: Record<number, string> = {
    400: 'Request rejected',
    401: 'Not authorised',
    429: 'Server busy',
    503: 'Model is loading',
  };
  return {
    title: titles[err.status] ?? 'Request failed',
    detail: err.status === 429 ? 'The queue is full.' : err.message,
    status: err.status,
    retryAfter: err.retryAfter,
  };
}

export function useChatStream() {
  const [run, setRun] = useState<ChatRun>(EMPTY);
  const controller = useRef<AbortController | null>(null);

  const start = useCallback(async (body: ChatBody) => {
    const ctl = new AbortController();
    controller.current = ctl;
    setRun({ ...EMPTY, running: true });
    let index = 0;

    try {
      const end = await streamChat(
        body,
        {
          onContent: (text, info) => {
            const step: Step = {
              index: index++,
              text,
              itlMs: info?.itl_ms ?? 0,
              batchSize: info?.batch_size ?? null,
              top5: info?.top5 ?? [],
            };
            setRun((prev) => ({ ...prev, steps: [...prev.steps, step] }));
          },
        },
        ctl.signal
      );
      setRun((prev) => ({
        ...prev,
        running: false,
        stats: end.stats ?? null,
        finish: end.streamError ? 'error' : end.reason,
        error: end.streamError ? { title: 'Stream failed', detail: end.streamError } : null,
      }));
    } catch (err) {
      if (isAbort(err)) {
        setRun((prev) => ({ ...prev, running: false, finish: 'stopped' }));
      } else if (err instanceof ApiError) {
        setRun((prev) => ({ ...prev, running: false, finish: 'error', error: describe(err) }));
      } else {
        setRun((prev) => ({
          ...prev,
          running: false,
          finish: 'error',
          error: { title: 'Server unreachable', detail: 'The request did not reach the server.' },
        }));
      }
    } finally {
      controller.current = null;
    }
  }, []);

  const stop = useCallback(() => controller.current?.abort(), []);
  const clear = useCallback(() => setRun(EMPTY), []);

  return { run, start, stop, clear };
}
