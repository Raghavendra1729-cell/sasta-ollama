import {
  ApiChatMessage,
  CompletionStats,
  HealthResponse,
  MetricsResponse,
  NonStreamCompletionResponse,
  SamplingConfig,
  StreamChunk,
  TokenCandidate,
} from './types';

export class ApiError extends Error {
  status: number;
  detail: string;
  retryAfter: string | null;

  constructor(status: number, detail: string, retryAfter: string | null = null) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.retryAfter = retryAfter;
  }
}

export async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const text = await response.text();
    if (!text) return response.statusText || `HTTP ${response.status}`;
    const parsed = JSON.parse(text);
    if (typeof parsed.detail === 'string') return parsed.detail;
    if (Array.isArray(parsed.detail)) {
      return parsed.detail
        .map((item: { loc?: Array<string | number>; msg?: string }) => {
          const loc = Array.isArray(item.loc) ? item.loc.join('.') : '';
          return loc ? `${loc}: ${item.msg ?? 'invalid'}` : (item.msg ?? 'Validation error');
        })
        .join('; ');
    }
    if (typeof parsed.error === 'string') return parsed.error;
    return text;
  } catch {
    return response.statusText || `HTTP ${response.status}`;
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch('/health', { signal });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res), res.headers.get('Retry-After'));
  }
  return res.json();
}

export async function fetchMetrics(signal?: AbortSignal): Promise<MetricsResponse> {
  const res = await fetch('/metrics', { signal });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res), res.headers.get('Retry-After'));
  }
  return res.json();
}

export async function clearPrefixCache(): Promise<{ status: string }> {
  const res = await fetch('/cache/clear', { method: 'POST' });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res), res.headers.get('Retry-After'));
  }
  return res.json();
}

export interface StreamHandlers {
  onToken: (text: string, topCandidates: TokenCandidate[], itlMs: number) => void;
  onFinal: (
    finishReason: 'stop' | 'length' | 'cancelled' | null,
    stats?: CompletionStats
  ) => void;
  onStreamError: (errorMessage: string) => void;
}

export async function streamChatCompletion(
  messages: ApiChatMessage[],
  config: SamplingConfig,
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages,
      max_tokens: config.max_tokens,
      temperature: config.temperature,
      top_k: config.top_k,
      top_p: config.top_p,
      stream: true,
      use_prefix_cache: config.use_prefix_cache,
    }),
    signal,
  });

  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res), res.headers.get('Retry-After'));
  }

  if (!res.body) {
    throw new ApiError(500, 'Response body stream is unavailable');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let receivedFinal = false;

  const processLine = (rawLine: string): boolean => {
    const line = rawLine.trim();
    if (!line || line.startsWith(':') || !line.startsWith('data:')) return false;

    const payload = line.slice(5).trim();
    if (!payload) return false;
    if (payload === '[DONE]') return true;

    let chunk: StreamChunk;
    try {
      chunk = JSON.parse(payload);
    } catch {
      return false;
    }

    if (chunk.error) {
      handlers.onStreamError(chunk.error);
      receivedFinal = true;
      return true;
    }

    const choice = chunk.choices?.[0];
    const deltaText = choice?.delta?.content;
    if (typeof deltaText === 'string' && deltaText.length > 0) {
      const itlMs =
        typeof chunk.itl_ms === 'number' && Number.isFinite(chunk.itl_ms) ? chunk.itl_ms : 0;
      handlers.onToken(deltaText, chunk.top_candidates ?? [], itlMs);
    }

    if (choice?.finish_reason !== undefined && choice.finish_reason !== null) {
      handlers.onFinal(choice.finish_reason, chunk.stats);
      receivedFinal = true;
    } else if (chunk.stats) {
      handlers.onFinal(choice?.finish_reason ?? 'stop', chunk.stats);
      receivedFinal = true;
    }

    return false;
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? '';

      for (const line of lines) {
        if (processLine(line)) return;
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const line of buffer.split(/\r?\n/)) {
        processLine(line);
      }
    }

    if (!receivedFinal) {
      handlers.onFinal('stop', undefined);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function sendChatCompletion(
  messages: ApiChatMessage[],
  config: SamplingConfig,
  signal?: AbortSignal
): Promise<NonStreamCompletionResponse> {
  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages,
      max_tokens: config.max_tokens,
      temperature: config.temperature,
      top_k: config.top_k,
      top_p: config.top_p,
      stream: false,
      use_prefix_cache: config.use_prefix_cache,
    }),
    signal,
  });

  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res), res.headers.get('Retry-After'));
  }

  return res.json();
}

export async function runBurstRequest(
  slot: number,
  maxTokens: number,
  signal?: AbortSignal
): Promise<{ status: number; latencyMs: number; retryAfter: string | null; detail?: string }> {
  const start = performance.now();
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: [
          {
            role: 'user',
            content: `Burst probe #${slot}: write 2 concise sentences about local LLM serving.`,
          },
        ],
        max_tokens: maxTokens,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        stream: false,
        use_prefix_cache: false,
      }),
      signal,
    });
    const latencyMs = Math.round(performance.now() - start);
    const retryAfter = res.headers.get('Retry-After');
    if (!res.ok) {
      const detail = await parseErrorDetail(res);
      return { status: res.status, latencyMs, retryAfter, detail };
    }
    await res.json().catch(() => undefined);
    return { status: res.status, latencyMs, retryAfter };
  } catch (err) {
    const latencyMs = Math.round(performance.now() - start);
    const detail = err instanceof Error ? err.message : 'Network error';
    return { status: 0, latencyMs, retryAfter: null, detail };
  }
}

export async function postRawChatPayload(
  payload: unknown,
  signal?: AbortSignal
): Promise<{ status: number; latencyMs: number; detail: string }> {
  const start = performance.now();
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    const latencyMs = Math.round((performance.now() - start) * 10) / 10;
    const detail = res.ok ? 'Accepted (unexpected 200)' : await parseErrorDetail(res);
    return { status: res.status, latencyMs, detail };
  } catch (err) {
    const latencyMs = Math.round((performance.now() - start) * 10) / 10;
    return {
      status: 0,
      latencyMs,
      detail: err instanceof Error ? err.message : 'Network error',
    };
  }
}
