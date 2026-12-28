// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { useLoadRun } from './useLoadRun';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// Each stream stays open until aborted; the n-th one fails n * 20 ms after the abort, as real fetches do not all settle together.
function hangingFetch() {
  let opened = 0;
  return vi.fn(async (_url: string, init: RequestInit) => {
    const delay = opened++ * 20;
    const body = new ReadableStream({
      start(c) {
        init.signal?.addEventListener('abort', () =>
          setTimeout(() => c.error(new DOMException('aborted', 'AbortError')), delay)
        );
      },
    });
    return new Response(body, { status: 200 });
  });
}

describe('useLoadRun', () => {
  it('is stopped, not finished, after Stop while several requests are in flight', async () => {
    const fetchMock = hangingFetch();
    vi.stubGlobal('fetch', fetchMock);
    const onFinished = vi.fn();
    const { result } = renderHook(() => useLoadRun('on', onFinished));
    let run: Promise<void> | undefined;
    act(() => {
      run = result.current.start({ users: 3, requestsPerUser: 2, maxTokens: 8 });
    });
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
    expect(result.current.progress.running).toBe(true);
    await act(async () => {
      result.current.stop();
      await run;
      await new Promise((r) => setTimeout(r, 100));
    });
    expect(result.current.progress).toMatchObject({ running: false, stopped: true });
    expect(onFinished).not.toHaveBeenCalled();
  });
});
