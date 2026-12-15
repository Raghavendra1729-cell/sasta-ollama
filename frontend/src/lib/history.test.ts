import { describe, expect, it } from 'vitest';
import { pushSample, type Sample } from './history';

const at = (t: number): Sample => ({ t, tps: 1, waiting: 0 });

describe('pushSample', () => {
  it('keeps at most one sample per second', () => {
    let h: Sample[] = [];
    for (let t = 0; t <= 2000; t += 250) h = pushSample(h, at(t));
    expect(h.map((s) => s.t)).toEqual([0, 1000, 2000]);
  });

  it('keeps a sample that arrives a few ms early', () => {
    expect(pushSample([at(0)], at(980)).map((s) => s.t)).toEqual([0, 980]);
  });

  it('drops samples older than 60 s', () => {
    let h: Sample[] = [];
    for (let t = 0; t <= 70_000; t += 1000) h = pushSample(h, at(t));
    expect(h[0].t).toBe(11_000);
    expect(h).toHaveLength(60);
  });
});
