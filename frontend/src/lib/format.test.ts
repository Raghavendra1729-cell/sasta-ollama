import { describe, expect, it } from 'vitest';
import { clamp, ms, percentile, showToken } from './format';

describe('percentile', () => {
  it('returns null for an empty list', () => {
    expect(percentile([], 50)).toBeNull();
  });
  it('returns the only value for any p', () => {
    expect(percentile([7], 5)).toBe(7);
    expect(percentile([7], 95)).toBe(7);
  });
  it('uses nearest rank on a small list', () => {
    const v = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    expect(percentile(v, 50)).toBe(50);
    expect(percentile(v, 95)).toBe(100);
  });
  it('sorts unsorted input and leaves it unchanged', () => {
    const v = [30, 10, 20];
    expect(percentile(v, 50)).toBe(20);
    expect(v).toEqual([30, 10, 20]);
  });
});

describe('showToken', () => {
  it('makes whitespace visible', () => {
    expect(showToken(' ')).toBe('·');
    expect(showToken('\n')).toBe('↵');
    expect(showToken('\t')).toBe('⇥');
  });
  it('shows an empty token as a null sign', () => {
    expect(showToken('')).toBe('∅');
  });
  it('leaves ordinary text alone', () => {
    expect(showToken('the')).toBe('the');
  });
});

describe('clamp', () => {
  it('keeps values inside the range', () => {
    expect(clamp(5, 0, 10, 1)).toBe(5);
  });
  it('pulls values back to the bounds', () => {
    expect(clamp(-3, 0, 10, 1)).toBe(0);
    expect(clamp(99, 0, 10, 1)).toBe(10);
  });
  it('uses the fallback for NaN and infinity', () => {
    expect(clamp(NaN, 0, 10, 4)).toBe(4);
    expect(clamp(Infinity, 0, 10, 4)).toBe(4);
  });
});

describe('ms', () => {
  it('shows one decimal under 100 and none above', () => {
    expect(ms(12.34)).toBe('12.3 ms');
    expect(ms(123.4)).toBe('123 ms');
  });
  it('shows a dash for missing values', () => {
    expect(ms(null)).toBe('-');
    expect(ms(undefined)).toBe('-');
    expect(ms(NaN)).toBe('-');
  });
});
