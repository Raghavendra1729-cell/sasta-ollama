// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CopyButton } from './CopyButton';

afterEach(cleanup);

describe('CopyButton', () => {
  it('does nothing when the page has no clipboard access', () => {
    expect(navigator.clipboard).toBeUndefined();
    const errors = vi.fn();
    window.addEventListener('error', errors);
    try {
      render(<CopyButton text="hi" />);
      fireEvent.click(screen.getByRole('button', { name: 'Copy' }));
    } finally {
      window.removeEventListener('error', errors);
    }
    expect(errors).not.toHaveBeenCalled();
    expect(screen.getByRole('button').textContent).toBe('Copy');
  });
});
