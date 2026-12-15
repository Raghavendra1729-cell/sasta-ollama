import { describe, expect, it } from 'vitest';
import type { TtftHistogram } from '../api/types';
import { recentTtft, ttftLabel } from './ttft';

const LE = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];
const hist = (cumulative: number[], count = cumulative[cumulative.length - 1], le = LE): TtftHistogram => ({
  le,
  cumulative_counts: cumulative,
  count,
  sum_s: count,
});

describe('recentTtft', () => {
  it('returns the bucket holding the median of the new requests', () => {
    const older = hist([0, 0, 1, 1, 1, 1, 1, 1]);
    const newer = hist([0, 0, 1, 3, 6, 7, 7, 7]);
    expect(recentTtft(older, newer)).toEqual({ count: 6, medianLe: 1.0 });
  });

  it('picks the right bucket for an odd count', () => {
    const zero = hist([0, 0, 0, 0, 0, 0, 0, 0]);
    expect(recentTtft(zero, hist([0, 0, 1, 1, 1, 1, 1, 1]))).toEqual({ count: 1, medianLe: 0.25 });
    expect(recentTtft(zero, hist([0, 1, 2, 5, 5, 5, 5, 5]))).toEqual({ count: 5, medianLe: 0.5 });
  });

  it('returns null when nothing completed or older is missing', () => {
    const h = hist([0, 0, 1, 1, 1, 1, 1, 1]);
    expect(recentTtft(h, h)).toBeNull();
    expect(recentTtft(null, h)).toBeNull();
  });

  it('returns null when the total went down', () => {
    expect(recentTtft(hist([0, 0, 5, 5, 5, 5, 5, 5]), hist([0, 1, 1, 1, 1, 1, 1, 1]))).toBeNull();
  });

  it('returns null after a restart even when the new total is higher', () => {
    expect(recentTtft(hist([0, 0, 5, 5, 5, 5, 5, 5]), hist([6, 6, 6, 6, 6, 6, 6, 6]))).toBeNull();
  });

  it('returns null when the bucket bounds differ', () => {
    const other = hist([0, 0, 1, 1, 1, 1, 1, 1], 1, [...LE.slice(0, 7), 20]);
    expect(recentTtft(hist([0, 0, 0, 0, 0, 0, 0, 0]), other)).toBeNull();
  });

  it('uses Infinity for requests above the last bucket', () => {
    const older = hist([0, 0, 0, 0, 0, 0, 0, 0], 0);
    const newer = hist([0, 0, 0, 0, 0, 0, 0, 1], 4);
    expect(recentTtft(older, newer)).toEqual({ count: 4, medianLe: Infinity });
  });
});

describe('ttftLabel', () => {
  it('writes the bucket bound as text', () => {
    expect(ttftLabel(0.25, LE)).toBe('under 0.25 s');
    expect(ttftLabel(1, LE)).toBe('under 1 s');
    expect(ttftLabel(Infinity, LE)).toBe('over 10 s');
    expect(ttftLabel(Infinity, [0.5, 30])).toBe('over 30 s');
    expect(ttftLabel(Infinity, [])).toBe('above the slowest bucket');
  });
});
