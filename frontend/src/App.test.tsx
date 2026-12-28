// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const serve = (health: object) => vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(health))));

describe('App', () => {
  it('says once that the model failed to load, how to go on, and offers no Retry', async () => {
    const error = 'model failed to load; see server log';
    serve({ status: 'error', model_loaded: false, model: null, active: 0, waiting: 0, error });
    render(<App />);
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toBe('The model failed to load. Read the server log, then restart the server.');
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
  });

  it('says nothing about the model before the first answer from the server', async () => {
    vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
    render(<App />);
    expect(screen.queryByText(/not ready/)).toBeNull();
  });

  it('has one main heading', () => {
    vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
    render(<App />);
    expect(screen.getAllByRole('heading', { level: 1 }).map((h) => h.textContent)).toEqual(['Sasta Ollama']);
  });
});
