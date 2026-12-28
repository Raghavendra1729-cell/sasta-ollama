import { describe, expect, it } from 'vitest';
import { secondTicks } from './axis';

describe('secondTicks', () => {
  it('uses round steps and never more than six labels', () => {
    expect(secondTicks(4000).map((t) => t.text)).toEqual(['0 s', '1 s', '2 s', '3 s', '4 s']);
    expect(secondTicks(12_000).map((t) => t.text)).toEqual(['0 s', '5 s', '10 s']);
    expect(secondTicks(71_900).map((t) => t.t)).toEqual([0, 15_000, 30_000, 45_000, 60_000]);
    expect(secondTicks(102_500).map((t) => t.text)).toEqual(['0 s', '20 s', '40 s', '60 s', '80 s', '100 s']);
  });

  it('still gives a label for a very long run', () => {
    expect(secondTicks(3_600_000).length).toBeGreaterThan(0);
  });
});
