import type { Recording } from '../src/lib/recording.ts';

export interface Server {
  url: string;
  headers: Record<string, string>;
}

export function serverFromEnv(env: Record<string, string | undefined>): Server {
  const headers: Record<string, string> = {};
  if (env.SHARED_SECRET) headers['X-Shared-Secret'] = env.SHARED_SECRET;
  return { url: (env.SASTA_URL || 'http://127.0.0.1:8000').replace(/\/+$/, ''), headers };
}

export function parseRecordArgs(argv: string[]): { label: string; seconds: number } | string {
  const get = (flag: string) => {
    const i = argv.indexOf(flag);
    return i >= 0 ? argv[i + 1] : undefined;
  };
  const label = get('--label')?.trim();
  const seconds = Number(get('--seconds') ?? 40);
  if (!label) return 'Missing --label, for example --label "batching off, 8 users".';
  if (!Number.isFinite(seconds) || seconds <= 0 || seconds > 600) return '--seconds must be a number from 1 to 600.';
  return { label, seconds };
}

export function slug(label: string): string {
  return label.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'run';
}

const two = (n: number) => String(n).padStart(2, '0');

export function recordingName(label: string, d: Date): string {
  const day = `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}`;
  return `${slug(label)}-${day}-${two(d.getHours())}${two(d.getMinutes())}${two(d.getSeconds())}.json`;
}

export function isoWithOffset(d: Date): string {
  const off = -d.getTimezoneOffset();
  const sign = off < 0 ? '-' : '+';
  const date = `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`;
  const time = `${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
  return `${date}T${time}${sign}${two(Math.floor(Math.abs(off) / 60))}:${two(Math.abs(off) % 60)}`;
}

export interface RequestResult {
  client: number;
  status: number | 'error';
  tokens: number;
  firstTokenMs: number | null;
}

export function requestLine(r: RequestResult): string {
  const first = r.firstTokenMs === null ? '-' : `${Math.round(r.firstTokenMs)} ms`;
  return `client ${r.client}  status ${r.status}  ${r.tokens} tokens  first token ${first}`;
}

export function totalsLine(results: RequestResult[], seconds: number): string {
  const ok = results.filter((r) => r.status === 200);
  const tokens = ok.reduce((n, r) => n + r.tokens, 0);
  const rejected = results.filter((r) => r.status === 429).length;
  const errors = results.length - ok.length - rejected;
  return `${ok.length} ok, ${rejected} rejected with 429, ${errors} errors, ${tokens} tokens in ${seconds.toFixed(1)} s, ${(tokens / seconds).toFixed(1)} tok/s`;
}

export function finishRequest(
  client: number,
  status: number,
  end: { streamError?: string; usage?: { completion_tokens?: number } },
  firstTokenMs: number | null
): RequestResult {
  if (status === 200 && end.streamError) return { client, status: 'error', tokens: 0, firstTokenMs: null };
  return { client, status, tokens: status === 200 ? (end.usage?.completion_tokens ?? 0) : 0, firstTokenMs };
}

type Frames = Recording['frames'];

// Drops failed polls at both ends and restarts t at the first kept frame.
export function trimFrames(frames: Frames): Frames {
  const first = frames.findIndex((f) => f.stats !== null);
  if (first < 0) return [];
  let last = frames.length - 1;
  while (frames[last].stats === null) last -= 1;
  const t0 = frames[first].t;
  return frames.slice(first, last + 1).map((f) => ({ ...f, t: f.t - t0 }));
}

export const hasLoad = (frames: Frames) => frames.some((f) => f.stats && (f.stats.active > 0 || f.stats.waiting > 0));
