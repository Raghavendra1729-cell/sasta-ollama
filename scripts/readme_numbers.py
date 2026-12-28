"""The table and the chart of the README, both made from the result files named here."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
IMAGES = ROOT / "docs" / "images"

# Batching on, batching off, mlx_lm.server. The files are named and not searched for, so a newer
# one never changes the README by accident.
IN_TURNS = (
    "sasta-batching-on-distinct-20261229-041510.json",
    "sasta-batching-off-distinct-20261229-041510.json",
    "mlx-lm-server-distinct-20261229-041510.json",
)
ONE_AFTER_THE_OTHER = (
    "sasta-batching-on-distinct-20261215-051416.json",
    "sasta-batching-off-distinct-20261215-052446.json",
    "mlx-lm-server-distinct-20261215-054519.json",
)
SERVERS = ("My server, batching on", "My server, batching off", "`mlx_lm.server`, same model file")

COLORS = {
    "chart.svg": {
        "text": "#59636e",
        "title": "#1f2328",
        "grid": "#d1d9e0",
        "background": "#ffffff",
        "on": "#2b4acb",
        "off": "#59636e",
        "other": "#818b98",
    },
    "chart-dark.svg": {
        "text": "#9198a1",
        "title": "#f0f6fc",
        "grid": "#2f363e",
        "background": "#0d1117",
        "on": "#8ea4ff",
        "off": "#9198a1",
        "other": "#6e7681",
    },
}
FONT = (
    '400 15px -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, '
    "sans-serif"
)
LEFT, STEP, BOTTOM, TOP, HIGHEST = 60, 180, 300, 40, 160


def read(names):
    """For each file, the median run at every number of users."""
    files = [json.loads((RESULTS / name).read_text()) for name in names]
    return [{level["users"]: level["summary"] for level in f["levels"]} for f in files]


def duration(ms):
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def table(results):
    """Total tokens per second, with the median time to first token in brackets."""
    lines = [f"| Users | {' | '.join(SERVERS)} |", "|---|---|---|---|"]
    for users in results[0]:
        level = [result[users] for result in results]
        cells = [f"{s['total_tok_s']:.1f} ({duration(s['ttft_p50'])})" for s in level]
        lines.append(f"| {users} | {' | '.join(cells)} |")
    return lines


def height(tok_s):
    return round(BOTTOM - tok_s / HIGHEST * (BOTTOM - TOP), 1)


def line(name, label, speeds):
    """One server: a line, a dot for each number of users, and its name at the right end."""
    points = [(LEFT + i * STEP, height(speed)) for i, speed in enumerate(speeds)]
    x, y = points[-1]
    parts = [f'<path class="{name}" d="M{" L".join(f"{px} {py}" for px, py in points)}"/>']
    parts += [f'<circle class="{name}" cx="{px}" cy="{py}" r="5"/>' for px, py in points]
    parts.append(f'<text class="title" x="{x + 18}" y="{y + 3}">{speeds[-1]:.1f}</text>')
    parts.append(f'<text x="{x + 18}" y="{y + 23}">{label}</text>')
    return "\n  ".join(parts)


def chart(results, color):
    users = list(results[0])
    on, off, other = ([r[u]["total_tok_s"] for u in users] for r in results)
    right = LEFT + STEP * (len(users) - 1)
    grid = "\n  ".join(
        f'<path class="grid" d="M{LEFT - 16} {height(v)}H{right}"/>'
        f'<text class="scale" x="{LEFT - 26}" y="{height(v) + 5}">{v}</text>'
        for v in range(0, HIGHEST + 1, 40)
    )
    names = "\n  ".join(
        f'<text class="users" x="{LEFT + i * STEP}" y="{BOTTOM + 26}">'
        f"{count} {'user' if count == 1 else 'users'}</text>"
        for i, count in enumerate(users)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 830 334"
  width="830" height="334" role="img" aria-labelledby="title">
  <title id="title">Tokens per second by number of users, for three servers</title>
  <style>
    text {{ fill: {color["text"]}; font: {FONT} }}
    .title {{ fill: {color["title"]}; font-size: 20px; font-weight: 600 }}
    .scale {{ text-anchor: end }}
    .users {{ text-anchor: middle }}
    path {{ fill: none; stroke-width: 2.5; stroke-linejoin: round }}
    circle {{ stroke: {color["background"]}; stroke-width: 2 }}
    .grid {{ stroke: {color["grid"]}; stroke-width: 1 }}
    path.on {{ stroke: {color["on"]} }}
    circle.on {{ fill: {color["on"]} }}
    path.off {{ stroke: {color["off"]} }}
    circle.off {{ fill: {color["off"]} }}
    path.other {{ stroke: {color["other"]} }}
    circle.other {{ fill: {color["other"]} }}
  </style>
  <text x="0" y="16">Tokens per second, all users together</text>
  {grid}
  {names}
  {line("other", "mlx_lm.server", other)}
  {line("off", "my server, batching off", off)}
  {line("on", "my server, batching on", on)}
</svg>
"""


def main():
    results = read(IN_TURNS)
    for name, color in COLORS.items():
        (IMAGES / name).write_text(chart(results, color))
        print(f"wrote {(IMAGES / name).relative_to(ROOT)}")
    print("\n".join(table(results)))


if __name__ == "__main__":
    main()
