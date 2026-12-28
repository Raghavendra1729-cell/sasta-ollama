import type { RecordedAnswer } from './answer';
import type { Recording, RecordedRequest } from './recording';

const request = (user: number, first_token: number, done: number): RecordedRequest => ({ user, sent: 0, first_token, done, tokens: 100 });

const REQUESTS = {
  on: [request(0, 200, 4000), request(1, 300, 4000), request(2, 400, 4000)],
  off: [request(0, 200, 4000), request(1, 4200, 8000), request(2, 8200, 12000)],
};

// Three users with one question each. With batching all three run at once, without it one after another.
export function fakeRun(batching: 'on' | 'off'): Recording {
  const requests = REQUESTS[batching];
  const startOf = (i: number) => (batching === 'on' ? 0 : i * 4000);
  const end = Math.max(...requests.map((r) => r.done));
  const frames = Array.from({ length: end / 250 + 1 }, (_, n) => {
    const t = n * 250;
    const running = requests.map((r, i) => ({ r, i })).filter(({ r, i }) => startOf(i) <= t && t < r.done);
    return {
      t,
      stats: {
        waiting: requests.filter((_r, i) => startOf(i) > t).length,
        max_batch: batching === 'on' ? 8 : 1,
        max_queue: 8,
        batching,
        rows: running.map(({ r, i }) => ({
          id: `req_${i}`,
          generated: Math.max(0, Math.round(((t - r.first_token) / (r.done - r.first_token)) * r.tokens)),
          ...(t < r.first_token ? { state: 'prefill' as const } : {}),
        })),
        totals: { rejected_429: 0 },
      },
    };
  });
  return {
    format: 2,
    batching,
    recorded_at: '2026-12-29T23:10:00+05:30',
    machine: { name: 'MacBook Air', cpu: 'Apple M2', memory_gb: 16 },
    model: 'mlx-community/Qwen2.5-3B-Instruct-4bit',
    load: { users: 3, requests_per_user: 1, max_tokens: 128 },
    interval_ms: 250,
    requests,
    frames,
  };
}

export function fakeAnswer(): RecordedAnswer {
  return {
    format: 1,
    recorded_at: '2026-12-29T23:12:00+05:30',
    machine: { name: 'MacBook Air', cpu: 'Apple M2', memory_gb: 16 },
    model: 'mlx-community/Qwen2.5-3B-Instruct-4bit',
    prompt: 'Say it',
    steps: [
      { text: 'Soft', itl_ms: 0, batch_size: 1, top5: [{ token: 'Soft', p: 0.8 }, { token: 'Hard', p: 0.1 }] },
      { text: ' rain', itl_ms: 20, batch_size: 1, top5: [{ token: ' wind', p: 0.6 }, { token: ' rain', p: 0.3 }] },
      { text: ' falls', itl_ms: 20, batch_size: 1, top5: [{ token: ' falls', p: 0.9 }, { token: ' stops', p: 0.05 }] },
    ],
    stats: {
      ttft_ms: 200,
      queue_wait_ms: 1,
      tpot_ms: 20,
      p95_itl_ms: 20,
      total_ms: 240,
      prompt_tokens: 12,
      cached_prefix_tokens: 0,
      prefix_cache_hit: false,
      decode_tokens: 3,
      decode_tps: 50,
      peak_memory_gb: 1.9,
    },
    finish: 'stop',
  };
}
