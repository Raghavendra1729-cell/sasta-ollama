// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { LoadingBanner } from './Banner';
import { SecretBanner } from './SecretBanner';

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.useRealTimers();
});

describe('LoadingBanner', () => {
  it('keeps the live text still and counts outside it', () => {
    vi.useFakeTimers();
    render(<LoadingBanner />);
    const said = 'Loading the model. The first start also downloads it, which takes a few minutes.';
    expect(screen.getByRole('status').textContent).toBe(said);
    expect(screen.getByText('0 s')).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(screen.getByText('1 s')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe(said);
  });
});

describe('SecretBanner', () => {
  it('reports a secret that was already saved when the banner appeared, and forgets it', () => {
    localStorage.setItem('sasta.secret', 'old');
    const onSaved = vi.fn();
    render(<SecretBanner rejections={1} onSaved={onSaved} />);
    expect(screen.getByText('That secret was rejected.')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Forget saved secret' }));
    expect(localStorage.getItem('sasta.secret')).toBeNull();
    expect(screen.getByText('This server needs a shared secret.')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Forget saved secret' })).toBeNull();
    expect(onSaved).toHaveBeenCalled();
  });

  it('shows nothing about rejection after Save until the next 401', () => {
    const { rerender } = render(<SecretBanner rejections={1} onSaved={() => {}} />);
    fireEvent.change(screen.getByLabelText('Shared secret'), { target: { value: 'new' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(screen.queryByText('That secret was rejected.')).toBeNull();
    expect(screen.getByText('Checking the secret.')).toBeTruthy();
    rerender(<SecretBanner rejections={2} onSaved={() => {}} />);
    expect(screen.getByText('That secret was rejected.')).toBeTruthy();
  });
});
