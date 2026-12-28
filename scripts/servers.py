"""Starts and stops the servers that are measured, and waits until the Mac has cooled down."""

import asyncio
import contextlib
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from loadtest import WARMUP_PROMPT, send_request

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"

START_LIMIT_S = 120
STOP_LIMIT_S = 20
RETRY_S = 0.5

CHECK_PROMPT = "Explain in about 100 words what a hash map is."
CHECK_TOKENS = 96
NORMAL = 0.95  # of the speed on a cool Mac
RECHECK_S = 30
LONGEST_REST_S = 300


@dataclass(frozen=True)
class Server:
    label: str
    port: int
    command: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"


def sasta(batching):
    """This project's server with its default settings, whatever .env or the shell say."""
    env = {
        "PYTHONPATH": str(ROOT / "backend"),
        "SASTA_SKIP_DOTENV": "1",
        "MODEL_ID": MODEL,
        "HOST": "127.0.0.1",
        "PORT": "8000",
        "BATCHING": batching,
    }
    return Server(f"sasta-batching-{batching}", 8000, (sys.executable, "-m", "app.main"), env)


def mlx_lm():
    options = ("--model", MODEL, "--host", "127.0.0.1", "--port", "8080")
    return Server("mlx-lm-server", 8080, (sys.executable, "-m", "mlx_lm", "server", *options))


def asker(client, server, tokenizer):
    async def ask(prompt, max_tokens):
        messages = [{"role": "user", "content": prompt}]
        return await send_request(client, server.url, MODEL, messages, max_tokens, 0, tokenizer)

    return ask


def answered(record):
    return record["status"] == 200 and record["error"] is None


def clean_env():
    """What a server needs to find Python and the model. A HOST or MAX_QUEUE that happens to be
    set in the shell must not change what is measured, or open the server to the network."""
    return {k: v for k, v in os.environ.items() if k in ("HOME", "PATH") or k.startswith("HF_")}


def port_in_use(port):
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


async def wait_until_ready(server, process, ask, log):
    """The first answer means that the model is loaded and warm, for any server."""
    deadline = time.monotonic() + START_LIMIT_S
    while process.poll() is None and time.monotonic() < deadline:
        if answered(await ask(WARMUP_PROMPT, 8)):
            return
        await asyncio.sleep(RETRY_S)
    log.seek(0)
    raise SystemExit(f"{server.label} did not start. Its last output:\n{log.read()[-2000:]}")


@contextlib.asynccontextmanager
async def running(server, ask):
    if port_in_use(server.port):
        raise SystemExit(f"something already runs on port {server.port}, stop it first")
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen(
            server.command, cwd=ROOT, env=clean_env() | server.env, stdout=log, stderr=log
        )
        try:
            await wait_until_ready(server, process, ask, log)
            yield process
        finally:
            process.terminate()
            try:
                process.wait(STOP_LIMIT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


async def single_user_speed(ask):
    """Tokens per second of one answer while nothing else runs."""
    record = await ask(CHECK_PROMPT, CHECK_TOKENS)
    if not answered(record):
        raise SystemExit(f"the speed check failed: {record['error'] or record['status']}")
    return record["decode_tok_s"]


async def cool_down(ask, normal, rest_s):
    """This laptop has no fan and gets slower when it is hot. Rests, then waits until one single
    request is as fast again as on the cool Mac. The note goes into the result file."""
    rested = rest_s
    await asyncio.sleep(rest_s)
    speed = await single_user_speed(ask)
    while speed < NORMAL * normal and rested + RECHECK_S <= LONGEST_REST_S:
        await asyncio.sleep(RECHECK_S)
        rested += RECHECK_S
        speed = await single_user_speed(ask)
    return {
        "rested_s": round(rested),
        "check_tok_s": round(speed, 1),
        "normal_tok_s": round(normal, 1),
    }
