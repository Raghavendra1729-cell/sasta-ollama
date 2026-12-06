export type ViewId = 'playground' | 'tests';

export type MessageRole = 'system' | 'user' | 'assistant';

export interface ApiChatMessage {
  role: MessageRole;
  content: string;
}

export interface TokenCandidate {
  token: string;
  prob: number;
}

export interface DecodeStep {
  index: number;
  text: string;
  topCandidates: TokenCandidate[];
  itlMs: number;
}

export interface CompletionStats {
  ttft_ms: number;
  tpot_ms?: number;
  p95_itl_ms?: number;
  total_ms: number;
  prompt_tokens: number;
  cached_prefix_tokens: number;
  prefix_cache_hit: boolean;
  decode_tokens: number;
  decode_tps: number;
  peak_memory_gb: number;
}

export type FinishReason = 'stop' | 'length' | 'cancelled' | 'error' | null;

export interface RunError {
  code?: number;
  title: string;
  detail: string;
  retryAfter?: string | null;
}

export interface SamplingConfig {
  temperature: number;
  top_k: number;
  top_p: number;
  max_tokens: number;
  use_prefix_cache: boolean;
}

export interface HealthResponse {
  status: string;
  service: string;
  model: string;
  load_time_s: number | null;
  queue_depth: number;
}

export interface PrefixCacheMetrics {
  entries: number;
  max_entries: number;
  memory_mb: number;
  max_memory_mb: number;
  hits: number;
  misses: number;
  evictions: number;
  hit_rate: number;
}

export interface SchedulerMetrics {
  in_flight: number;
  queue_depth: number;
  max_queue_size: number;
  rejected_429: number;
  cancelled: number;
}

export interface MetricsResponse {
  model: string;
  uptime_s: number;
  total_requests: number;
  total_tokens_generated: number;
  avg_ttft_ms: number;
  avg_decode_tps: number;
  process_ram_gb: number;
  prefix_cache: PrefixCacheMetrics;
  scheduler: SchedulerMetrics;
}

export interface StreamChunk {
  id?: string;
  object?: string;
  created?: number;
  model?: string;
  choices?: Array<{
    index: number;
    delta?: { content?: string };
    finish_reason: 'stop' | 'length' | 'cancelled' | null;
  }>;
  itl_ms?: number;
  top_candidates?: TokenCandidate[];
  stats?: CompletionStats;
  error?: string;
}

export interface NonStreamCompletionResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: {
      role: 'assistant';
      content: string;
    };
    finish_reason: 'stop' | 'length' | 'cancelled' | null;
  }>;
  stats?: CompletionStats;
}

export type TestStatus = 'ready' | 'running' | 'pass' | 'fail';
