import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { ServerStats } from '../src/api/types.ts';
import { trimStats, type Recording } from '../src/lib/recording.ts';
import { hasLoad, isoWithOffset, parseRecordArgs, recordingName, serverFromEnv, trimFrames } from './helpers.ts';

const INTERVAL_MS = 250;
const POLL_TIMEOUT_MS = 1000;
const args = parseRecordArgs(process.argv.slice(2));
if (typeof args === 'string') {
  console.error(args);
  process.exit(1);
}
const { url, headers } = serverFromEnv(process.env);
const source = `${url}/v1/stats`;

async function poll(): Promise<ServerStats | null> {
  try {
    const res = await fetch(source, { headers, signal: AbortSignal.timeout(POLL_TIMEOUT_MS) });
    return res.ok ? ((await res.json()) as ServerStats) : null;
  } catch {
    return null;
  }
}

let interrupted = false;
process.on('SIGINT', () => {
  interrupted = true;
});

const startedAt = new Date();
const polled: Recording['frames'] = [];
const t0 = performance.now();
let slot = 0;
while (slot * INTERVAL_MS < args.seconds * 1000 && !interrupted) {
  const wait = t0 + slot * INTERVAL_MS - performance.now();
  if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  const tick = performance.now();
  const stats = await poll();
  polled.push({ t: Math.round(tick - t0), stats: stats && trimStats(stats) });
  slot = Math.max(slot + 1, Math.ceil((performance.now() - t0) / INTERVAL_MS));
}

const frames = trimFrames(polled);
if (frames.length === 0) {
  console.error(`Every poll of ${source} failed, so nothing was written. Start the server and try again.`);
  process.exit(1);
}
if (!hasLoad(frames)) {
  console.error('The server was idle the whole time, so nothing was written. Start npm run demo-load before recording.');
  process.exit(1);
}
const recording: Recording = { format: 1, label: args.label, recorded_at: isoWithOffset(startedAt), source, interval_ms: INTERVAL_MS, frames };
const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src/data/recordings');
fs.mkdirSync(dir, { recursive: true });
const file = path.join(dir, recordingName(args.label, startedAt));
fs.writeFileSync(file, JSON.stringify(recording));
console.log(`${file}\n${frames.length} frames`);
