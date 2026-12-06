export type SystemPromptPresetId = 'none' | 'short' | 'long450';

export interface SystemPromptPreset {
  id: SystemPromptPresetId;
  label: string;
  content: string;
}

export const SHORT_SYSTEM_PROMPT =
  'You are a concise, technically accurate assistant running locally on Apple Silicon.';

export const LONG_450_SYSTEM_PROMPT = `You are Sasta Ollama, an expert systems engineer and local LLM inference specialist running natively on Apple Silicon via Apple MLX.

Architecture Reference (long system prompt to demonstrate Prefix KV-Cache reuse):
1. Unified Memory Architecture: Apple Silicon shares a single high-bandwidth memory pool between CPU and GPU cores, eliminating PCIe host-to-device copies during transformer forward passes.
2. Two-Phase Autoregressive Inference:
   - Prefill Phase (compute-bound): Processes the prompt sequence in 512-token chunks to build initial Key (K) and Value (V) tensors across all transformer layers and attention heads. Time to First Token (TTFT) grows with uncached prompt length.
   - Decode Phase (memory-bandwidth-bound): Generates one token per forward pass, reading quantized model weights and accumulated KV-cache tensors from unified memory. Throughput is measured in tokens per second.
3. Prefix KV-Cache:
   - When consecutive requests share an identical leading system prompt token prefix, the engine clones precomputed K/V snapshots instead of recomputing them during prefill.
   - On a cache MISS, the engine runs chunked prefill over the system prompt and stores the snapshot in a thread-safe bounded LRU + TTL cache (8 entries, 512 MB cap, 300 s TTL).
   - On a cache HIT, cached prefix tokens are skipped completely, cutting TTFT while preserving identical mathematical outputs.
4. Custom Sampling Pipeline:
   - Raw logits in float32 pass through temperature scaling (T = 0 triggers deterministic greedy argmax), Top-K partitioning, and Top-P nucleus probability filtering before categorical sampling.
   - Inspecting the Top-5 softmax probabilities exposes model confidence at every generated token.
5. Backpressure and Cooperative Cancellation:
   - A single GPU worker thread with a bounded FIFO queue (4 waiting slots) protects unified memory from unbounded concurrency spikes, shedding overflow with HTTP 429 and Retry-After headers.
   - Disconnecting an SSE stream sets a cooperative threading.Event so in-flight prefill or decode loops stop cleanly.

Response guidelines: Be direct, concise, and technically precise.`;

const EXTENDED_SYSTEM_APPENDIX = `

Extended Systems Engineering Reference (additional context for 900-token and 1,300-token prefix benchmarks):
6. Quantization and Memory Bandwidth Math:
   - A 3B-parameter transformer quantized to 4-bit group quantization occupies roughly 1.8 GB of weights in unified memory.
   - At 100 GB/s to 200 GB/s memory bandwidth, the theoretical decode ceiling is set by weight reads plus active KV-cache reads per generated token, making memory footprint and cache reuse first-order performance levers.
   - Grouped-Query Attention (GQA) shrinks the K/V projection heads relative to query heads, reducing per-token KV-cache bytes while maintaining attention quality across multi-turn chats.
7. Chunked Prefill Scheduling and Latency Stability:
   - Processing prompts in 512-token slices bounds transient peak activation memory and creates cooperative cancellation checkpoints between chunks.
   - Without chunking, long prompts allocate oversized attention intermediates in a single graph evaluation, spiking peak unified memory and delaying abort detection until the full prompt finishes.
8. Snapshot Isolation and Immutability:
   - Because MLX prompt caches mutate in place as suffix and decode tokens append to each layer's K/V buffers, returning a cached entry directly would corrupt subsequent requests sharing the same prefix.
   - Cloning each layer container and copying its key and value arrays ensures strict request isolation while still avoiding O(L^2) self-attention recomputation over the shared prefix.
9. HTTP and Reverse Proxy Streaming Semantics:
   - Server-Sent Events require Content-Type: text/event-stream, Cache-Control: no-cache, and X-Accel-Buffering: no on the backend response, paired with proxy_buffering off in Nginx so tokens flush immediately rather than waiting for upstream completion.
   - Client disconnects are detected via FastAPI's request.is_disconnected() polling loop and generator cancellation hooks, bridging asyncio tasks to the synchronous GPU worker thread through a thread-safe threading.Event.
10. Production Scaling Path:
   - Single-node Apple Silicon serving serializes GPU execution to avoid Metal command-buffer contention. Scaling horizontally pairs continuous batching (iteration-level scheduling), PagedAttention block tables for non-contiguous KV memory, and prefix-aware consistent-hash routing across replicas.`;

const EXTRA_BENCHMARK_SECTION = `

Operational Runbook and Telemetry Calibration:
11. Observability Signals:
   - Time to First Token (TTFT) isolates queue wait plus prompt prefill latency; comparing cold MISS against warm HIT on identical system prompts directly measures KV-cache effectiveness.
   - Decode throughput (tok/s) isolates token-by-token generation speed after the first token is sampled, allowing engineers to separate prompt-length effects from weight-bandwidth limits.
   - Peak GPU memory reported via mx.get_peak_memory() after mx.reset_peak_memory() attributes worst-case allocation directly to each request.
   - Process RSS via psutil tracks resident host and unified memory across cache fills, evictions, and clears.
12. Admission Control and Validation Boundaries:
   - FastAPI and Pydantic validate schema boundaries (message roles, non-blank content, temperature, top_k, top_p, max_tokens) before a request touches the scheduler lock, returning HTTP 422 in sub-millisecond time.
   - Bounded FIFO admission sheds excess load immediately with HTTP 429 and Retry-After: 2 instead of queueing unbounded work that causes tail-latency collapse and out-of-memory kills.
13. Determinism and Evaluation Hygiene:
   - Setting temperature to 0.0 bypasses stochastic sampling and executes deterministic argmax over float32 logits, enabling reproducible regression tests across code changes and cache hits.
   - Stochastic decoding exposes Top-5 post-softmax probabilities per step so engineers can inspect token entropy, verify Top-K and Top-P shaping, and debug unexpected phrasing without external instrumentation.`;

export const LONG_900_SYSTEM_PROMPT = `${LONG_450_SYSTEM_PROMPT}${EXTENDED_SYSTEM_APPENDIX}`;
export const LONG_1300_SYSTEM_PROMPT = `${LONG_450_SYSTEM_PROMPT}${EXTENDED_SYSTEM_APPENDIX}${EXTRA_BENCHMARK_SECTION}`;

export const PLAYGROUND_SYSTEM_PRESETS: SystemPromptPreset[] = [
  { id: 'none', label: 'None', content: '' },
  { id: 'short', label: 'Short', content: SHORT_SYSTEM_PROMPT },
  { id: 'long450', label: 'Long (~450 tok)', content: LONG_450_SYSTEM_PROMPT },
];

export const QUICK_PROMPTS: string[] = [
  'Explain KV-cache in 2 sentences',
  'Compare prefill vs decode',
  'Count 1 to 10 in JSON',
];

export const CACHE_BENCHMARK_PROMPTS: Record<'450' | '900' | '1300', { label: string; content: string }> = {
  '450': { label: '~450 tok', content: LONG_450_SYSTEM_PROMPT },
  '900': { label: '~900 tok', content: LONG_900_SYSTEM_PROMPT },
  '1300': { label: '~1,300 tok', content: LONG_1300_SYSTEM_PROMPT },
};
