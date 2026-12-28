# UI

React + TypeScript + Vite, no libraries beyond React and the Geist fonts. `make ui-build` builds it into `dist/`, and the server serves that on http://127.0.0.1:8000. For hot reload, `make dev` runs the server and Vite on :5173 together.

```sh
npm test            # unit and component tests (vitest, jsdom)
npx tsc             # type check
npm run demo-load   # 8 users, 3 requests each, against the running server
npm run record -- --label "batching off, 8 users"   # save /v1/stats frames for replay
```

## Pages

- **Playground.** Send one prompt and read the answer word by word. The sampling settings and the system prompt are folded under the prompt. Click a word to see the five tokens the model considered at that step. "Show alternatives" turns on `debug`, which puts the request on a slower path on the server, so I leave it off when I care about speed.
- **Load.** One lane per batch slot over the last 20 seconds. Amber is the server reading a prompt, blue is the server writing tokens. Requests joining a running batch show up as new segments starting while others are mid-bar. The page polls `/v1/stats` four times a second while it is open (once a second with reduced motion, and not at all while the browser tab is hidden), and builds the lanes from those snapshots, so start and end times are only as exact as the poll. Next to it, "Load test results" shows the numbers from `bench/results/`, and the list of files is folded under them.
- **Checks.** Small live checks that call the real server (bounds, sampling, prefix cache, latency, multi-turn, resilience).

## Where the numbers come from

The live numbers come from `/v1/stats`. The measured numbers are read from every `bench/results/*.json` file that has load test levels, at build time, by a small Vite plugin (`vite.config.ts`, `src/lib/benchSummary.ts`). Nothing is typed in by hand, so after a new load test I rebuild the UI and the panel follows. It pairs batching on and off from the newest scenario that has both (today `distinct`), puts `mlx_lm.server` from the same scenario next to them, and lists the files under "Result files".

## Recorded runs

Restarting the server with `BATCHING=off` takes a model load, which is too slow in the middle of a demo, so the Load page can replay a recorded run through the same lanes, always labelled "Recorded ... Not live". To make one:

1. Start the server with `BATCHING=off`.
2. In `frontend/`, run `npm run record -- --label "batching off, 8 users" --seconds 40`.
3. Within those 40 seconds, run `npm run demo-load` in a second terminal. Start it right away, or the recording is mostly idle.
4. Rebuild the UI. The file lands in `src/data/recordings/` and is bundled.

One recording is committed, `src/data/recordings/batching-off-8-users-20261215-052534.json` (batching off, 8 users, 160 frames), and the Load page lists it. The record script (`make record-stats LABEL="..."`) refuses to write a file if the server was idle or unreachable the whole time.
