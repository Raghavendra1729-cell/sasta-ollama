// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { useServerStats } from './useServerStats';

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const health = { status: 'ok', model_loaded: true, model: 'm', active: 0, waiting: 0 };
const stats = { total_tokens_per_sec: 3, waiting: 0, rows: [] };

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('useServerStats', () => {
  it('drops stats and history when the server stops answering', async () => {
    let up = true;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (!up) throw new TypeError('connection refused');
        return json(String(url).includes('health') ? health : stats);
      })
    );
    const { result } = renderHook(() => useServerStats({ fast: true }));
    expect(result.current.status).toBe('connecting');
    await vi.waitFor(() => expect(result.current.status).toBe('ready'));
    expect(result.current.stats).not.toBeNull();
    expect(result.current.history).toHaveLength(1);

    up = false;
    act(() => result.current.retry());
    await vi.waitFor(() => expect(result.current.status).toBe('unreachable'));
    expect(result.current.stats).toBeNull();
    expect(result.current.snapshot).toBeNull();
    expect(result.current.history).toEqual([]);
    expect(result.current.health).toBeNull();
  });

  it('stops polling after a 401 until retry is called', async () => {
    const fetchMock = vi.fn(async (url: string) =>
      String(url).includes('health') ? json(health) : json({ error: { message: 'no' } }, 401)
    );
    vi.stubGlobal('fetch', fetchMock);
    const { result } = renderHook(() => useServerStats({ fast: true }));
    await vi.waitFor(() => expect(result.current.status).toBe('needs-secret'));
    const calls = fetchMock.mock.calls.length;
    await new Promise((r) => setTimeout(r, 700));
    expect(fetchMock.mock.calls.length).toBe(calls);

    act(() => result.current.retry());
    await vi.waitFor(() => expect(result.current.authFailures).toBe(2));
  });
});
