# API

Base URL `http://127.0.0.1:8000`. The chat endpoint follows the OpenAI chat completions format, so the official `openai` client works with `base_url="http://127.0.0.1:8000/v1"` and any `api_key`. The key is only checked when `SHARED_SECRET` is set; then pass the secret as `api_key`.

The curl request from the README, sent with the official client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="mlx-community/Qwen2.5-3B-Instruct-4bit",
    messages=[{"role": "user", "content": "In one sentence, what is a KV cache?"}],
    max_tokens=60,
    temperature=0,
)
print(reply.choices[0].message.content)
```

Headers, all optional:

| Header | Meaning |
|---|---|
| `X-Request-Id` | Used as the request id (1 to 64 of `A-Z a-z 0-9 _ . -`); otherwise one is generated. Echoed back on every response and written on every log line. |
| `X-Shared-Secret` or `Authorization: Bearer <secret>` | Required on `/v1/*` and `/metrics` only when `SHARED_SECRET` is set. |

## POST /v1/chat/completions

```json
{
  "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
  "messages": [
    {"role": "system", "content": "You are brief."},
    {"role": "user", "content": "What is a KV cache?"}
  ],
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.9,
  "stop": ["\n\n"],
  "stream": true,
  "stream_options": {"include_usage": true},
  "debug": false,
  "use_prefix_cache": true
}
```

| Field | Notes |
|---|---|
| `model` | Optional. If given it must be the loaded model id, otherwise 404. |
| `messages` | Roles `system`, `user`, `assistant`, and `developer` (treated as `system`). `content` is a string, or OpenAI's list of `{"type": "text", "text": ...}` parts (joined with newlines). Any other part type, such as `image_url`, is refused with 400; `tool` messages and assistant `tool_calls` return 400 (`unsupported_parameter`). At most `MAX_MESSAGES` messages of at most `MAX_MESSAGE_CHARS` characters. |
| `max_tokens`, `max_completion_tokens` | At least 1, default 256. `max_completion_tokens` wins if both are set. Lowered to fit `MAX_CONTEXT_TOKENS`. |
| `temperature` | 0 to 2, default 0.7. 0 means greedy; anything below 0.00001 is treated as 0. |
| `top_p`, `top_k` | Default 0.9 and 0 (off). `top_k` is not in the OpenAI spec; the Playground sends 40. |
| `null` values | An explicit `null` for `temperature`, `top_p`, `top_k`, `stream`, `n`, `stop` or `stream_options` means the default. |
| `stop` | A string or up to 4 strings. Matched on the decoded text, so a stop string split across tokens still stops; the stop text itself is never sent. |
| `n` | Only 1. |
| `debug` | Mine. Adds top-5 candidates and timing per token (used by the Playground). |
| `use_prefix_cache` | Mine. Default true. |
| anything else | Output-changing fields I do not implement are rejected with 400 (`unsupported_parameter`): `response_format` (other than `{"type": "text"}`), non-empty `tools`, `functions`, or `logit_bias`, `tool_choice` or `function_call` (other than `"none"`), `logprobs: true`, any non-null `top_logprobs` or `seed`, and non-zero `presence_penalty` or `frequency_penalty`. Harmless fields such as `user`, `metadata`, `store`, `service_tier`, and `parallel_tool_calls` are still ignored. |

Defaults that differ from OpenAI: I use `temperature: 0.7` and `top_p: 0.9` (OpenAI defaults to `1` and `1`), and `max_tokens: 256` (OpenAI defaults to up to the context window). If `max_tokens` does not fit in `MAX_CONTEXT_TOKENS`, I lower it silently to the remaining room instead of returning 400 like OpenAI. There is no legacy `/v1/completions` endpoint.

Non-streaming response:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1766000000,
  "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 24, "completion_tokens": 57, "total_tokens": 81}
}
```

`finish_reason` is `stop` (end of answer or a stop string) or `length` (hit the token cap). With `debug: true` the body also has `"sasta": {...}` with per-request stats: `ttft_ms`, `queue_wait_ms`, `tpot_ms`, `p95_itl_ms`, `total_ms`, `prompt_tokens`, `cached_prefix_tokens`, `prefix_cache_hit`, `decode_tokens`, `decode_tps`, `peak_memory_gb`.

Streaming response (`text/event-stream`):

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
data: {..."choices":[{"index":0,"delta":{"content":"A"},"finish_reason":null}]}
...
data: {..."choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: {..."choices":[],"usage":{"prompt_tokens":24,"completion_tokens":57,"total_tokens":81}}
data: [DONE]
```

The usage chunk is sent only with `stream_options.include_usage`. With `debug: true` each content chunk has `"sasta": {"step": 12, "itl_ms": 30.7, "batch_size": 4, "top5": [{"token": " system", "p": 0.327}, ...]}` and the finish chunk has `"sasta": {"stats": {...}}`. An error after the stream has started is sent as `data: {"error": {"message": "inference failed; see server log", "type": "server_error", "param": null, "code": "inference_failed"}}` followed by `data: [DONE]`; the code is `shutting_down` when the server stops during the request. Closing the connection cancels the request; its row leaves the batch at the next step.

## Errors

Every error body has the OpenAI shape:

```json
{"error": {"message": "unknown model 'gpt-4'", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
```

| Status | When |
|---|---|
| 400 | bad body (invalid JSON, empty or blank messages, text with half of an emoji, non-text content parts, values out of range, too many or too long messages), unsupported fields or tool messages (`unsupported_parameter`), `n` other than 1, prompt of `MAX_CONTEXT_TOKENS` tokens or more, a prompt under 2 tokens, malformed `Content-Length` |
| 401 | `SHARED_SECRET` is set and the secret is missing or wrong |
| 404 | unknown model in `POST /v1/chat/completions` or `GET /v1/models/{id}` (`model_not_found`) |
| 413 | body larger than `MAX_BODY_BYTES`, by header or by the bytes actually sent |
| 429 | queue full; `Retry-After: 2` |
| 503 | model still loading or failed to load (`Retry-After: 5`), or the server is shutting down |

## GET /health

Never waits for the GPU. No secret needed.

```json
{"status": "ok", "model_loaded": true, "model": "mlx-community/Qwen2.5-3B-Instruct-4bit", "active": 3, "waiting": 0}
```

`status` is `loading` while the model loads and `error` if loading failed. The `error` field then says only "model failed to load; see server log"; the detail is in the log, not in responses.

## GET /v1/models

```json
{"object": "list", "data": [{"id": "mlx-community/Qwen2.5-3B-Instruct-4bit", "object": "model", "created": 1766000000, "owned_by": "sasta-ollama"}]}
```

`GET /v1/models/{id}` returns that one object, or 404 for any other id. The id may contain `/`.

## GET /v1/stats

For the UI and the load test. Main fields: `active`, `waiting`, `prefilling`, `max_batch`, `max_queue`, `batching`, `rows` (one per active or prefilling request: `id`, `generated`, `max_tokens`, `admitted_at` and `first_token_at` as Unix seconds or null; prefilling rows also have `"state": "prefill"`, and requests prefilled together show up as several such rows), `total_tokens_per_sec` (tokens emitted in the last 2 s), `memory_gb` (MLX active memory now), `cache_memory_gb` (MLX buffer cache now), `totals` (`requests`, `completed`, `rejected_429`, `cancelled`, `errors`, `tokens_generated`), `avg_ttft_ms`, `avg_decode_tps`, `prefix_cache` (`entries`, `memory_mb`, `hits`, `misses`, `hit_rate`, ...). The `peak_memory_gb` in a request's debug stats is MLX's process-wide peak since the batch was last empty, not that request's own use.

## POST /v1/cache/clear

Empties the prefix cache. Used by the UI's cache test.

## GET /metrics

Needs the secret when `SHARED_SECRET` is set (Prometheus can send it as a bearer token). It answers 200 even while the model is loading or failed to load; then it holds only `sasta_build_info` and `sasta_model_loaded 0`. Once loaded it also has `sasta_requests_total{status=...}`, `sasta_rejected_requests_total{reason="queue_full"}`, `sasta_tokens_generated_total`, `sasta_active_requests`, `sasta_waiting_requests`, `sasta_max_batch`, `sasta_queue_limit`, `sasta_ttft_seconds` and `sasta_inter_token_seconds` (histograms), `sasta_prompt_tokens_prefilled_total`, `sasta_prompt_tokens_cached_total`, `sasta_prefix_cache_hits_total`, `sasta_prefix_cache_misses_total`, `sasta_prefix_cache_entries`, `sasta_prefix_cache_bytes` and `sasta_memory_bytes`. The table with types and meaning is in [OPERATIONS.md](OPERATIONS.md).
