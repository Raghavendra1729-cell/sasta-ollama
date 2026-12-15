import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from mlx_lm.tokenizer_utils import load as load_tokenizer

MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
THREADS = 8
ROUNDS = 30


def chat(i):
    return [
        {"role": "system", "content": f"You are assistant number {i % 5}. Be brief."},
        {"role": "user", "content": f"Question {i}: explain item {i * 7} in {i % 9 + 1} lines."},
    ]


def main():
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    path = next((hub / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots").iterdir())
    tokenizer = load_tokenizer(path)
    prompts = [chat(i) for i in range(64)]

    def encode(messages):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(text)

    expected = [encode(m) for m in prompts]

    def work(seed):
        detok = tokenizer.detokenizer
        errors = mismatches = 0
        for r in range(ROUNDS):
            for i, messages in enumerate(prompts):
                try:
                    ids = encode(messages)
                    detok.reset()
                    for token in ids[: 16 + (seed + r) % 16]:
                        detok.add_token(token)
                    detok.finalize()
                    mismatches += ids != expected[i]
                except Exception:
                    errors += 1
        return errors, mismatches

    with ThreadPoolExecutor(THREADS) as pool:
        results = list(pool.map(work, range(THREADS)))
    result = {
        "label": "tokenizer-thread-check",
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "threads": THREADS,
        "prompts": len(prompts),
        "rounds": ROUNDS,
        "encodes": THREADS * ROUNDS * len(prompts),
        "errors": sum(e for e, _ in results),
        "mismatches": sum(m for _, m in results),
    }
    out = Path(__file__).resolve().parents[1] / "bench" / "results" / "tokenizer-thread-check.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    sys.exit(1 if result["errors"] or result["mismatches"] else 0)


if __name__ == "__main__":
    main()
