import { describe, expect, it } from 'vitest';
import { isValidTop5 } from './useLiveCheck';

const list = (...p: number[]) => p.map((v, i) => ({ token: `t${i}`, p: v }));

describe('isValidTop5', () => {
  it('accepts a descending list that sums to at most 1', () => {
    expect(isValidTop5(list(0.5, 0.2, 0.1, 0.05, 0.01), true)).toBe(true);
  });
  it('requires exactly five when asked', () => {
    expect(isValidTop5(list(0.5, 0.2), true)).toBe(false);
    expect(isValidTop5(list(0.5, 0.2), false)).toBe(true);
  });
  it('rejects empty and over-long lists', () => {
    expect(isValidTop5([], false)).toBe(false);
    expect(isValidTop5(list(0.1, 0.1, 0.1, 0.1, 0.1, 0.1), false)).toBe(false);
  });
  it('rejects out-of-range and non-finite probabilities', () => {
    expect(isValidTop5(list(1.2), false)).toBe(false);
    expect(isValidTop5(list(-0.1), false)).toBe(false);
    expect(isValidTop5(list(NaN), false)).toBe(false);
  });
  it('rejects ascending order and sums above 1', () => {
    expect(isValidTop5(list(0.1, 0.3), false)).toBe(false);
    expect(isValidTop5(list(0.6, 0.5), false)).toBe(false);
  });
});
