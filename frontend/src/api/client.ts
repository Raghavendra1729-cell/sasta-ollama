import type {
  ChatBody,
  CompletionResponse,
  Health,
  ServerStats,
} from './types';
import { createSseParser, type StreamEnd, type StreamHandlers } from './sse';


export class ApiError extends Error {
  status: number;
  type: string;
  retryAfter: string | null;

  constructor(status: number, message: string, type = 'error', retryAfter: string | null = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.type = type;
    this.retryAfter = retryAfter;
  }
}

const SECRET_KEY = 'sasta.secret';

// Storage throws when the browser blocks site data; then the secret is kept only while the page is open.
function storage<T>(use: () => T, fallback: T): T {
  try {
    return use();
  } catch {
    return fallback;
  }
}

let unsaved: string | null = null;

export const getSecret = () => storage(() => localStorage.getItem(SECRET_KEY), null) ?? unsaved;
export const saveSecret = (value: string) => {
  unsaved = storage(() => (localStorage.setItem(SECRET_KEY, value), null), value);
};
export const forgetSecret = () => {
  unsaved = null;
  storage(() => localStorage.removeItem(SECRET_KEY), undefined);
};

function withSecret(headers: Record<string, string> = {}): Record<string, string> {
  const secret = getSecret();
  return secret ? { ...headers, 'X-Shared-Secret': secret } : headers;
}

export function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

async function toApiError(res: Response): Promise<ApiError> {
  let message = res.statusText || `HTTP ${res.status}`;
  let type = 'error';
  try {
    const body = await res.json();
    if (body?.error?.message) {
      message = String(body.error.message);
      type = String(body.error.type ?? type);
    }
  } catch {
    // body was not JSON; keep the status text
  }
  return new ApiError(res.status, message, type, res.headers.get('Retry-After'));
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal, headers: withSecret() });
  if (!res.ok) throw await toApiError(res);
  return res.json();
}

export const fetchHealth = (signal?: AbortSignal) => getJson<Health>('/health', signal);
export const fetchStats = (signal?: AbortSignal) => getJson<ServerStats>('/v1/stats', signal);

export async function clearPrefixCache(): Promise<void> {
  const res = await fetch('/v1/cache/clear', { method: 'POST', headers: withSecret() });
  if (!res.ok) throw await toApiError(res);
}

function postChat(body: unknown, signal?: AbortSignal): Promise<Response> {
  return fetch('/v1/chat/completions', {
    method: 'POST',
    headers: withSecret({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
    signal,
  });
}

export async function chatOnce(body: ChatBody, signal?: AbortSignal): Promise<CompletionResponse> {
  const res = await postChat({ ...body, stream: false }, signal);
  if (!res.ok) throw await toApiError(res);
  return res.json();
}

export interface RawResult {
  status: number;
  retryAfter: string | null;
  message: string;
}

export async function chatRaw(payload: unknown, signal?: AbortSignal): Promise<RawResult> {
  const res = await postChat(payload, signal);
  if (res.ok) {
    await res.text();
    return { status: res.status, retryAfter: null, message: 'accepted' };
  }
  const err = await toApiError(res);
  return { status: err.status, retryAfter: err.retryAfter, message: err.message };
}

// Reads the SSE body line by line. A mid-stream error event ends the stream and is returned, not thrown.
export async function streamChat(
  body: ChatBody,
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<StreamEnd> {
  const res = await postChat(
    { ...body, stream: true, stream_options: { include_usage: true } },
    signal
  );
  if (!res.ok) throw await toApiError(res);
  if (!res.body) throw new ApiError(500, 'The response had no body');

  const parser = createSseParser(handlers);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        parser.feed(decoder.decode());
        break;
      }
      if (parser.feed(decoder.decode(value, { stream: true }))) {
        await reader.cancel();
        return parser.end;
      }
    }
    parser.finish();
  } finally {
    reader.releaseLock();
  }
  return parser.end;
}
