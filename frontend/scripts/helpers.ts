export interface Server {
  url: string;
  headers: Record<string, string>;
}

export function serverFromEnv(env: Record<string, string | undefined>): Server {
  const headers: Record<string, string> = {};
  if (env.SHARED_SECRET) headers['X-Shared-Secret'] = env.SHARED_SECRET;
  return { url: (env.SASTA_URL || 'http://127.0.0.1:8000').replace(/\/+$/, ''), headers };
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
