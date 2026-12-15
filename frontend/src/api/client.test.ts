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
});
