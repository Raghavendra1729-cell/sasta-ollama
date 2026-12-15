// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('App', () => {
  it('says to restart after a failed model load and offers no Retry', async () => {
    const health = { status: 'error', model_loaded: false, model: null, active: 0, waiting: 0, error: 'out of memory' };
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(health))));
    render(<App />);
    expect(await screen.findByText(/The model failed to load: out of memory/)).toBeTruthy();
    expect(screen.getByText(/restart the server/)).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
  });
});
