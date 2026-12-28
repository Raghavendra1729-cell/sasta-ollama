"""Does batching change the answers? Asks the same questions with batching off, one at a time, and
with batching on, 8 at a time, and compares the answers token by token."""

import asyncio
import json
import statistics
from datetime import datetime
from itertools import zip_longest

import httpx
from loadtest import file_hash, load_questions, load_tokenizer, machine_info
from record_demo import read_answer
from servers import MODEL, ROOT, asker, running, sasta

QUESTIONS = ROOT / "bench" / "questions.txt"
OUT = ROOT / "bench" / "results"
COUNT = 48
USERS = 8
SAMPLING = {"temperature": 0, "max_tokens": 128}
END = "<|im_end|>"  # the token that ends an answer


def first_difference(alone, batched):
    """Where two answers part, and how likely the model found the two tokens there."""
    for number, steps in enumerate(zip_longest(alone, batched), 1):
        tokens = [step["text"] if step else END for step in steps]
        if tokens[0] == tokens[1]:
            continue
        candidates = next(step["top5"] for step in steps if step)
        p = {c["token"]: c["p"] for c in candidates}
        return {
            "token": number,
            "alone": tokens[0],
            "batched": tokens[1],
            "p": [p.get(token) for token in tokens],
        }
    return None


async def answers(batching, users, questions, tokenizer):
    """Every user takes the next question until none is left."""
    server = sasta(batching)
    todo = iter(enumerate(questions))
    found = [None] * len(questions)
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10)) as client:

        async def user():
            for number, question in todo:
                found[number], _, _ = await read_answer(client, server.url, question, SAMPLING)

        async with running(server, asker(client, server, tokenizer)):
            await asyncio.gather(*(user() for _ in range(users)))
    return found


def main():
    questions = load_questions(QUESTIONS)[:COUNT]
    tokenizer = load_tokenizer(MODEL)
    alone = asyncio.run(answers("off", 1, questions, tokenizer))
    batched = asyncio.run(answers("on", USERS, questions, tokenizer))
    differences = [
        {"question": question, **difference}
        for question, a, b in zip(questions, alone, batched, strict=True)
        if (difference := first_difference(a, b))
    ]
    result = {
        "label": "same-answers",
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": MODEL,
        "machine": machine_info(),
        "questions_sha256": file_hash(QUESTIONS),
        "questions": len(questions),
        "users": USERS,
        "sampling": SAMPLING,
        "tokens": sum(len(steps) for steps in alone),
        "median_batch_size": statistics.median(s["batch_size"] for steps in batched for s in steps),
        "same": len(questions) - len(differences),
        "differences": differences,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"same-answers-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"{result['same']} of {len(questions)} answers are the same, token for token")
    for d in differences:
        print(f"  they part at token {d['token']}: {d['alone']!r} or {d['batched']!r}, p {d['p']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
