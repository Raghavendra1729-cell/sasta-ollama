// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { TokenProse } from './TokenProse';

afterEach(cleanup);

const steps = [' fetch', 'ed', '.', ' This', '\n', 'works'].map((text, index) => ({
  index,
  text,
  itlMs: 20,
  batchSize: 1,
  top5: [{ token: text, p: text === ' This' ? 0.3 : 0.9 }],
}));

function prose() {
  const onSelect = vi.fn();
  const { container } = render(<TokenProse steps={steps} selected={null} onSelect={onSelect} follow={false} />);
  return { container, onSelect, word: (name: string) => screen.getByRole('button', { name }) };
}

describe('TokenProse', () => {
  it('shows the answer as it was written, with one button for every word piece', () => {
    const { container } = prose();
    expect(container.textContent).toBe(' fetched. This\nworks');
    expect(screen.getAllByRole('button').map((b) => b.textContent)).toEqual(['fetch', 'ed', '.', 'This', 'works']);
  });

  it('marks a word that had less than 50%', () => {
    const { word } = prose();
    expect(word('This').className).toContain('is-low');
    expect(word('fetch').className).not.toContain('is-low');
  });

  it('picks a word with a click, Enter or the space bar', () => {
    const { onSelect, word } = prose();
    fireEvent.click(word('fetch'));
    fireEvent.keyDown(word('This'), { key: 'Enter' });
    fireEvent.keyDown(word('works'), { key: ' ' });
    expect(onSelect.mock.calls).toEqual([[0], [3], [5]]);
  });
});
