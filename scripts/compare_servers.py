"""The load test of the README on three servers in turns: each of them runs first once, second
once and last once. In December mlx_lm.server ran last, on a Mac that was probably warm."""

import asyncio
import time

import httpx
from loadtest import (
    Allocator,
    level_result,
    load_questions,
    load_tokenizer,
    parse_args,
    run_level,
    write_result,
)
from quiet_mac import heat_level, require_quiet_mac, wait_until_cool
from readme_numbers import table
from servers import MODEL, ROOT, asker, mlx_lm, running, sasta

SERVERS = (sasta("on"), sasta("off"), mlx_lm())
USERS = (1, 2, 4, 8)
OUT = ROOT / "bench" / "results" / "in-turns"
LIMIT_S = 45 * 60


def order(round_no):
    return SERVERS[round_no:] + SERVERS[:round_no]


def settings(server):
    """The settings of `make loadtest`, for this server."""
    return parse_args(["--url", server.url, "--out", str(OUT)])


async def one_turn(client, server, tokenizer, allocator):
    """One run for every number of users. Each starts when the Mac is cool."""
    args = settings(server)
    runs = {}
    async with running(server, asker(client, server, tokenizer)):
        for users in USERS:
            messages = [allocator.take(args.requests_per_user) for _ in range(users)]
            await wait_until_cool()
            run = await run_level(client, args, MODEL, tokenizer, messages)
            runs[users] = {**run, "heat_level_after": heat_level()}
            print(f"  {server.label}, {users} users: {run['summary']['total_tok_s']:.1f} tok/s")
    return runs


async def measure(rounds):
    """Appends every finished round to `rounds`, so a later failure does not lose them."""
    questions = load_questions(ROOT / "bench" / "questions.txt")
    tokenizer = load_tokenizer(MODEL)
    allocators = {server.label: Allocator(questions, "distinct", None, 0) for server in SERVERS}
    started = round_started = time.monotonic()
    longest = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10)) as client:
        for round_no in range(len(SERVERS)):
            if round_started - started + longest > LIMIT_S:
                print(f"Another round would take more than {LIMIT_S // 60} minutes in total.")
                return
            print(f"round {round_no + 1} of {len(SERVERS)}")
            rounds.append(
                {
                    server.label: await one_turn(
                        client, server, tokenizer, allocators[server.label]
                    )
                    for server in order(round_no)
                }
            )
            longest = max(longest, time.monotonic() - round_started)
            round_started = time.monotonic()


def save(rounds):
    results = []
    for server in SERVERS:
        levels = [
            level_result(users, [turn[server.label][users] for turn in rounds]) for users in USERS
        ]
        args = settings(server)
        args.runs = len(rounds)
        write_result(args, MODEL, f"{server.label}-distinct", MODEL, levels)
        results.append({level["users"]: level["summary"] for level in levels})
    print("\n" + "\n".join(table(results)))


def main():
    require_quiet_mac()
    rounds = []
    try:
        asyncio.run(measure(rounds))
    finally:
        if rounds:
            save(rounds)


if __name__ == "__main__":
    main()
