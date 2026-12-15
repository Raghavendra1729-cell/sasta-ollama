// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { parseSavedRuns, useSavedRuns } from './useSavedRuns';
import { act, renderHook } from '@testing-library/react';

const run = (users: number, over: object = {}) => ({
  users, maxTokens: 128, requestsPerUser: 3, finishedAt: users, batching: 'on', ok: 1, rejected429: 0, errors: 0,
  ttftP50: 1, tpsP50: null, totalTps: 1, ...over,
});

afterEach(() => vi.restoreAllMocks());

describe('parseSavedRuns', () => {
  it('returns an empty list for missing, broken or wrongly shaped storage', () => {
    expect(parseSavedRuns(null)).toEqual([]);
    expect(parseSavedRuns('{nope')).toEqual([]);
    expect(parseSavedRuns('{"users":2}')).toEqual([]);
    expect(parseSavedRuns('[null, 3, {"x":1}]')).toEqual([]);
  });

  it('drops a row when any rendered field is missing or the wrong type', () => {
    expect(parseSavedRuns('[{"users":2}]')).toEqual([]);
    const raw = JSON.stringify([run(1), run(2, { ok: 'many' }), run(4, { totalTps: undefined }), run(8, { batching: 3 }), run(1, { ttftP50: '5' })]);
    expect(parseSavedRuns(raw).map((r) => r.users)).toEqual([1]);
  });

  it('keeps the first four runs in order', () => {
    const raw = JSON.stringify([1, 2, 4, 1, 2].map((u) => run(u)));
    expect(parseSavedRuns(raw).map((r) => r.users)).toEqual([1, 2, 4, 1]);
  });
});

describe('useSavedRuns with blocked storage', () => {
  it('still reads and adds runs when localStorage throws', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked');
    });
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked');
    });
    const { result } = renderHook(() => useSavedRuns());
    expect(result.current.runs).toEqual([]);
    act(() => result.current.add(run(2)));
    expect(result.current.runs.map((r) => r.users)).toEqual([2]);
  });
});
