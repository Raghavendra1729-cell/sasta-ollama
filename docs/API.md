# API

The chat endpoint follows the OpenAI chat completions format, so the official `openai` client works with another `base_url`. This is the curl request from the README:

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

Any `api_key` works, unless `SHARED_SECRET` is set. Then pass the secret as `api_key`.

| Header | Meaning |
|---|---|
| `X-Request-Id` | Optional, 1 to 64 of `A-Z a-z 0-9 _ . -`. Without it the server makes one. It comes back on the response and is on every log line of the request. |
| `X-Shared-Secret` or `Authorization: Bearer <secret>` | Needed on `/v1/*` and `/metrics`, only when `SHARED_SECRET` is set. |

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
| `temperature` | 0 to 2, default 0.7. 0 always takes the most likely token. |
| `top_p` | Above 0 and at most 1, default 0.9. |
| `top_k` | Mine. 0 to 200, default 0 (off). The Playground sends 40. |
| `stop` | A string or up to 4 strings. Matched on the text, so a stop string that is split across tokens still stops. The stop text itself is never sent. |
| `n` | Only 1. |
| `debug` | Mine. Adds the five most likely tokens and the timing of each step, for the Playground. |
| `use_prefix_cache` | Mine. Default true. |
| anything else | Refused or ignored, see [Other fields](#other-fields). |

### Messages

- Roles are `system`, `user`, `assistant`, and `developer` (treated as `system`). `tool` messages and assistant `tool_calls` get 400 (`unsupported_parameter`).
- `content` is a string, or OpenAI's list of `{"type": "text", "text": ...}` parts (joined with newlines). Any other part type, such as `image_url`, gets 400.

### Other fields

These OpenAI fields would change the output and I do not implement them, so they get 400 (`unsupported_parameter`):

- `response_format`, other than `{"type": "text"}`
- `tools`, `functions` or `logit_bias`, when not empty
- `tool_choice` or `function_call`, other than `"none"`
- `logprobs: true`, and any `top_logprobs` or `seed` that is not null
- `presence_penalty` or `frequency_penalty`, when not zero

Every other field is ignored, for example `user`, `metadata` and `store`, but also a misspelled one. A `null` for an optional OpenAI field means its default.

### Differences from OpenAI

- OpenAI's defaults are 1 for `temperature` and `top_p`, and the rest of the context window for `max_tokens`.
- A `max_tokens` that does not fit is lowered silently here. OpenAI answers 400.
- There is no legacy `/v1/completions` endpoint.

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

`finish_reason` is `stop` (end of answer or a stop string) or `length` (`max_tokens` reached).

With `debug: true` the body also has `"sasta": {...}` with the stats of the request: `ttft_ms`, `queue_wait_ms`, `tpot_ms`, `p95_itl_ms`, `total_ms`, `prompt_tokens`, `cached_prefix_tokens`, `prefix_cache_hit`, `decode_tokens`, `decode_tps`, `peak_memory_gb`. The last one is the peak of the whole server since the batch was last empty.

With `stream: true` (`text/event-stream`):

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
data: {..."choices":[{"index":0,"delta":{"content":"A"},"finish_reason":null}]}
...
data: {..."choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: {..."choices":[],"usage":{"prompt_tokens":24,"completion_tokens":57,"total_tokens":81}}
data: [DONE]
```

- The usage chunk is sent only with `stream_options.include_usage`.
- With `debug: true` each content chunk has `"sasta": {"step": 12, "itl_ms": 30.7, "batch_size": 4, "top5": [{"token": " system", "p": 0.327}, ...]}`, and the finish chunk has `"sasta": {"stats": {...}}`.
- Closing the connection cancels the request, and its row leaves the batch at the next step.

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
| 413 | body larger than `MAX_BODY_BYTES`, by the `Content-Length` header or by the bytes that arrive |
| 429 | queue full; `Retry-After: 2` |
| 500 | the model run failed for this request (`inference_failed`), or an unexpected error; the details are only in the server log |
| 503 | model still loading or failed to load (`Retry-After: 5`), or the server is shutting down |

These get 400:

- invalid JSON, or values out of range
- empty or blank messages, too many or too long messages, text with half of an emoji, content parts that are not text
- unsupported fields or tool messages (`unsupported_parameter`), and `n` other than 1
- a prompt of `MAX_CONTEXT_TOKENS` tokens or more, or under 2 tokens
- a malformed `Content-Length`

## GET /health

Never waits for the GPU and needs no secret. It always answers 200, also while the model loads.

```json
{"status": "ok", "model_loaded": true, "model": "mlx-community/Qwen2.5-3B-Instruct-4bit", "active": 3, "waiting": 0}
```

`status` is `loading` while the model loads and `error` if loading failed. The reason is in the server log.

## GET /v1/models

The one loaded model, in OpenAI's list format. `GET /v1/models/{id}` returns that one object, or 404 for any other id.

## GET /v1/stats

For the UI and the load test. The main fields:

- `active` and `waiting`: requests in the batch and in the queue. `max_batch`, `max_queue` and `batching` are the settings in use.
- `rows`: one entry per request that is in the batch or in prefill (`"state": "prefill"`), with its id, its tokens so far and its times.
- `total_tokens_per_sec` over the last 2 s, and `avg_ttft_ms` and `avg_decode_tps` over the last 50 completed requests.
- `memory_gb` is MLX's active memory, and `buffer_pool_gb` the freed arrays that it keeps for reuse.
- `totals` counts requests and tokens since the start, and `prefix_cache` has its entries, memory, hits and misses.

## POST /v1/cache/clear

Empties the prefix cache and sets its counts back to 0. The Checks page and `make prefix-check` use it.

## GET /metrics

Prometheus text. [OPERATIONS.md](OPERATIONS.md#metrics) lists every metric.
