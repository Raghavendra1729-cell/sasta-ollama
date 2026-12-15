// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchHealth, forgetSecret, getSecret, saveSecret } from './client';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('shared secret storage', () => {
  it('still reaches the server when the browser blocks storage', async () => {
    const blocked = () => {
      throw new DOMException('storage is blocked', 'SecurityError');
    };
    vi.stubGlobal('localStorage', { getItem: blocked, setItem: blocked, removeItem: blocked });
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ status: 'ok' })));
    vi.stubGlobal('fetch', fetchMock);
    expect(getSecret()).toBeNull();
    expect(() => saveSecret('s')).not.toThrow();
    expect(() => forgetSecret()).not.toThrow();
    await expect(fetchHealth()).resolves.toEqual({ status: 'ok' });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('sends a secret saved while storage is blocked until it is forgotten', async () => {
    const blocked = () => {
      throw new DOMException('storage is blocked', 'SecurityError');
    };
    vi.stubGlobal('localStorage', { getItem: blocked, setItem: blocked, removeItem: blocked });
    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response(JSON.stringify({ status: 'ok' })));
    vi.stubGlobal('fetch', fetchMock);
    saveSecret('s3cret');
    await fetchHealth();
    expect(JSON.stringify(fetchMock.mock.calls[0][1].headers)).toContain('s3cret');
    forgetSecret();
    expect(getSecret()).toBeNull();
  });
});
