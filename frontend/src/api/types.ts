export type Role = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  role: Role;
  content: string;
}

export interface Sampling {
  temperature: number;
  top_k: number;
  top_p: number;
  max_tokens: number;
  use_prefix_cache: boolean;
}

export interface ChatBody extends Partial<Sampling> {
  messages: ChatMessage[];
  stream?: boolean;
  stream_options?: { include_usage: boolean };
  debug?: boolean;
}

export interface Top5Entry {
  token: string;
  p: number;
}

export interface StepInfo {
  step: number;
  itl_ms: number;
  batch_size: number;
  top5: Top5Entry[];
}

export interface RequestStats {
  ttft_ms: number;
  queue_wait_ms: number;
  tpot_ms: number;
  p95_itl_ms: number;
  total_ms: number;
  prompt_tokens: number;
  cached_prefix_tokens: number;
  prefix_cache_hit: boolean;
  decode_tokens: number;
  decode_tps: number;
  peak_memory_gb: number;
}

export type FinishReason = 'stop' | 'length';

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface StreamChunk {
  choices: Array<{
    delta?: { role?: string; content?: string };
    finish_reason?: FinishReason | null;
  }>;
  usage?: Usage;
  sasta?: Partial<StepInfo> & { stats?: RequestStats };
  error?: { message: string; type?: string };
}

export interface CompletionResponse {
  choices: Array<{
    message: { role: 'assistant'; content: string };
    finish_reason: FinishReason | null;
  }>;
  usage?: Usage;
  sasta?: RequestStats;
}

export interface Health {
  status: 'ok' | 'loading' | 'error';
  model_loaded: boolean;
  model: string | null;
  active: number;
  waiting: number;
  error?: string;
}

export interface StatsRow {
  id: string;
  generated: number;
  max_tokens: number;
  state?: 'prefill';
}

export interface PrefixCacheStats {
  entries: number;
  max_entries: number;
  memory_mb: number;
  max_memory_mb: number;
  hits: number;
  misses: number;
  evictions: number;
  hit_rate: number;
}

export interface TtftHistogram {
  le: number[];
  cumulative_counts: number[];
  count: number;
  sum_s: number;
}

export interface ServerStats {
  active: number;
  waiting: number;
  prefilling: boolean;
  max_batch: number;
  max_queue: number;
  rows: StatsRow[];
  total_tokens_per_sec: number;
  memory_gb: number;
  memory_bytes: number;
  totals: {
    requests: number;
    completed: number;
    rejected_429: number;
    cancelled: number;
    errors: number;
    tokens_generated: number;
  };
  ttft_histogram: TtftHistogram;
  avg_ttft_ms: number;
  avg_decode_tps: number;
  batching: 'on' | 'off';
  prefix_cache: PrefixCacheStats;
}
