# UI

React + TypeScript + Vite, no libraries beyond React and the Geist fonts. `make ui-build` builds it into `dist/`, and the server serves that on http://127.0.0.1:8000. For hot reload, `make dev` runs the server and Vite on :5173 together.

```sh
npm test            # unit and component tests (vitest, jsdom)
npx tsc             # type check
npm run demo-load   # 8 users, 3 requests each, against the running server
npm run demo        # build the recorded demo into dist-demo/ and serve it on :4173
```

## Pages

- **Playground.** Send one prompt and read the answer word by word. The sampling settings and the system prompt are folded under the prompt. Click a word to see the five tokens the model considered at that step. "Show alternatives" turns on `debug`, which gives every step extra work for all running requests, so I leave it off when I care about speed.
- **Load.** One lane per batch slot over the last 20 seconds. Amber is the server reading a prompt, blue is the server writing tokens. Requests joining a running batch show up as new segments starting while others are mid-bar. The page polls `/v1/stats` four times a second while it is open (once a second with reduced motion, and not at all while the browser tab is hidden), and builds the lanes from those snapshots, so start and end times are only as exact as the poll. Below that are the load test results and a recording of the same 8 users with batching on and off, side by side.
- **Checks.** Small live checks that call the real server (bounds, sampling, prefix cache, latency, multi-turn, resilience).

## Recorded demo

The model needs the Apple GPU, so nobody can try the server without a Mac. `make demo` builds a page that needs no server: it plays a recording through the same components, and leaves out everything that would need a server. The result is a folder of static files with relative paths, `dist-demo/`.

`make record-demo` makes the recording. It starts the server itself, lets 8 users ask 3 questions each with batching on, does the same with batching off, and records one Playground answer with its candidates. It writes three files to `src/data/recordings/`:

- Each run has the time of every request (sent, first token, done) and what `/v1/stats` said four times a second. The lanes are drawn from the snapshots, and the numbers under them are computed from the request times.
- The answer has the text, the five most likely tokens of every step, and the server's own timing.

The script does not start on battery or on a busy or warm Mac, because the recording would show a slow server.

## Where the numbers come from

The live numbers come from `/v1/stats`. The load test results are read from `bench/results/` at build time by a small Vite plugin (`vite.config.ts`, `src/lib/benchSummary.ts`), which takes the newest file of each label. After a new load test I rebuild the UI and the panel follows.

The sentence under the chart compares batching on and off at the largest number of users where batching off still ran at its normal speed. Today that is 4, because the Mac had slowed down at 8.
