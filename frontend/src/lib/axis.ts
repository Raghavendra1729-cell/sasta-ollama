export interface Tick {
  t: number;
  text: string;
}

const STEPS_S = [1, 2, 5, 10, 15, 20, 30, 60, 300];
const MOST = 6;

// Round seconds, few enough that the labels also fit on a phone.
export function secondTicks(durationMs: number): Tick[] {
  const seconds = durationMs / 1000;
  const count = (step: number) => Math.floor(seconds / step) + 1;
  const step = STEPS_S.find((s) => count(s) <= MOST) ?? STEPS_S[STEPS_S.length - 1];
  return Array.from({ length: count(step) }, (_, i) => ({ t: i * step * 1000, text: `${i * step} s` }));
}
