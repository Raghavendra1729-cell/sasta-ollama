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
| `messages` | Required. At most `MAX_MESSAGES` messages of at most `MAX_MESSAGE_CHARS` characters, see [Messages](#messages). |
| `max_tokens`, `max_completion_tokens` | At least 1, default 256. `max_completion_tokens` wins if both are set. Lowered to fit `MAX_CONTEXT_TOKENS`. |
| `temperature` | 0 to 2, default 0.7. 0 means greedy; anything below 0.00001 is treated as 0. |
| `top_p`, `top_k` | `top_p` is above 0 and at most 1, default 0.9. `top_k` is 0 to 200, default 0 (off). `top_k` is not in the OpenAI spec; the Playground sends 40. |
| `stop` | A string or up to 4 strings. Matched on the decoded text, so a stop string split across tokens still stops; the stop text itself is never sent. |
| `n` | Only 1. |
| `debug` | Mine. Adds top-5 candidates and timing per token (used by the Playground). |
| `use_prefix_cache` | Mine. Default true. |
| anything else | Refused or ignored, see [Other fields](#other-fields). |

### Messages

- Roles are `system`, `user`, `assistant`, and `developer` (treated as `system`).
- `content` is a string, or OpenAI's list of `{"type": "text", "text": ...}` parts (joined with newlines).
- Any other part type, such as `image_url`, is refused with 400.
- `tool` messages and assistant `tool_calls` get 400 (`unsupported_parameter`).

### Other fields

An explicit `null` for `temperature`, `top_p`, `top_k`, `stream`, `n`, `stop` or `stream_options` means the default.

These OpenAI fields would change the output and I do not implement them, so they get 400 (`unsupported_parameter`):

- `response_format`, other than `{"type": "text"}`
- `tools`, `functions` or `logit_bias`, when not empty
- `tool_choice` or `function_call`, other than `"none"`
- `logprobs: true`, and any `top_logprobs` or `seed` that is not null
- `presence_penalty` or `frequency_penalty`, when not zero

Every other field is ignored, for example `user`, `metadata` and `store`, but also a misspelled one.

### Differences from OpenAI

| Field | Here | OpenAI |
|---|---|---|
| `temperature` | 0.7 | 1 |
| `top_p` | 0.9 | 1 |
| `max_tokens` | 256 | up to the context window |
| `max_tokens` that does not fit | lowered silently to the remaining room | 400 |

There is no legacy `/v1/completions` endpoint.

### Response

Without `stream`:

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

`finish_reason` is `stop` (end of answer or a stop string) or `length` (hit the token cap).

With `debug: true` the body also has `"sasta": {...}` with these stats for the request: `ttft_ms`, `queue_wait_ms`, `tpot_ms`, `p95_itl_ms`, `total_ms`, `prompt_tokens`, `cached_prefix_tokens`, `prefix_cache_hit`, `decode_tokens`, `decode_tps`, `peak_memory_gb`. `peak_memory_gb` is MLX's process-wide peak since the batch was last empty, not that request's own use.

With `stream: true` (`text/event-stream`):

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
data: {..."choices":[{"index":0,"delta":{"content":"A"},"finish_reason":null}]}
...
data: {..."choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: {..."choices":[],"usage":{"prompt_tokens":24,"completion_tokens":57,"total_tokens":81}}
data: [DONE]
```

- **Usage.** The usage chunk is sent only with `stream_options.include_usage`.
- **Debug.** With `debug: true` each content chunk has `"sasta": {"step": 12, "itl_ms": 30.7, "batch_size": 4, "top5": [{"token": " system", "p": 0.327}, ...]}`, and the finish chunk has `"sasta": {"stats": {...}}`.
- **Leaving.** Closing the connection cancels the request; its row leaves the batch at the next step.

An error after the stream has started is sent as this frame, followed by `data: [DONE]`:

```
data: {"error": {"message": "inference failed; see server log", "type": "server_error", "param": null, "code": "inference_failed"}}
```

The code is `shutting_down` when the server stops during the request.

## Errors

Every error body has the OpenAI shape:

```json
{"error": {"message": "unknown model 'gpt-4'", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
```

| Status | When |
|---|---|
| 400 | something in the request is wrong or not supported, see below |
| 401 | `SHARED_SECRET` is set and the secret is missing or wrong |
| 404 | unknown model in `POST /v1/chat/completions` or `GET /v1/models/{id}` (`model_not_found`) |
| 413 | body larger than `MAX_BODY_BYTES`, by header or by the bytes actually sent |
| 429 | queue full; `Retry-After: 2` |
| 500 | the model run failed for this request (`inference_failed`), or an unexpected error; the detail is in the server log |
| 503 | model still loading or failed to load (`Retry-After: 5`), or the server is shutting down |

These get 400:

- invalid JSON, or values out of range
- empty or blank messages, too many or too long messages, text with half of an emoji, content parts that are not text
- unsupported fields or tool messages (`unsupported_parameter`), and `n` other than 1
- a prompt of `MAX_CONTEXT_TOKENS` tokens or more, or under 2 tokens
- a malformed `Content-Length`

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

For the UI and the load test. The main fields:

| Field | Meaning |
|---|---|
| `active`, `waiting` | requests in the batch, requests in the queue |
| `prefilling` | true while a prompt is being read |
| `max_batch`, `max_queue`, `batching` | the settings in use |
| `rows` | one entry per active or prefilling request, see below |
| `total_tokens_per_sec` | tokens per second, averaged over the last 2 s |
| `memory_gb` | MLX active memory now |
| `buffer_pool_gb` | freed arrays that MLX keeps for reuse |
| `totals` | `requests`, `completed`, `rejected_429`, `cancelled`, `errors`, `tokens_generated` |
| `avg_ttft_ms`, `avg_decode_tps` | averages over the last 50 completed requests |
| `prefix_cache` | `entries`, `memory_mb`, `hits`, `misses`, `hit_rate`, ... |

Each entry in `rows` has `id`, `generated`, `max_tokens`, and `admitted_at` and `first_token_at` as Unix seconds or null. A prefilling row also has `"state": "prefill"`, and requests prefilled together show up as several such rows.

## POST /v1/cache/clear

Empties the prefix cache and sets its hit, miss and eviction counts back to 0. The Checks page and `make prefix-check` use it.

## GET /metrics

Needs the secret when `SHARED_SECRET` is set (Prometheus can send it as a bearer token). It answers 200 even while the model is loading or failed to load; then it holds only `sasta_build_info` and `sasta_model_loaded 0`. Once loaded it has every metric listed in [OPERATIONS.md](OPERATIONS.md#metrics).
