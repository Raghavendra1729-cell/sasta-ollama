export const HISTORY_SLOTS = 60;

const SAMPLE_GAP_MS = 950;
const HISTORY_MS = HISTORY_SLOTS * 1000;

export interface Sample {
  t: number;
  tps: number;
  waiting: number;
}

// Roughly one sample per second over the last minute, whatever the polling rate. The gap is a little under 1 s so timer jitter does not skip a sample.
export function pushSample(history: Sample[], sample: Sample): Sample[] {
  const last = history[history.length - 1];
  if (last && sample.t - last.t < SAMPLE_GAP_MS) return history;
  return [...history, sample].filter((s) => s.t > sample.t - HISTORY_MS);
}
