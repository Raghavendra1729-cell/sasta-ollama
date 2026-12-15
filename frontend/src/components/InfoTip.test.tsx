// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { InfoTip } from './InfoTip';

afterEach(cleanup);

const setup = () => {
  render(<InfoTip label="Top-P" text="Limits candidate tokens by cumulative probability." />);
  return screen.getByRole('button', { name: 'About Top-P' });
};

const shown = () => screen.queryByRole('tooltip') !== null;

describe('InfoTip', () => {
  it('names the button and describes it with the tooltip text', () => {
    const button = setup();
    expect(screen.getByRole('button', { description: 'Limits candidate tokens by cumulative probability.' })).toBe(button);
    expect(shown()).toBe(false);
  });

  it('stays open while focused even after the pointer leaves', () => {
    const button = setup();
    fireEvent.mouseEnter(button);
    fireEvent.focus(button);
    fireEvent.click(button);
    fireEvent.mouseLeave(button);
    expect(shown()).toBe(true);
    fireEvent.blur(button);
    expect(shown()).toBe(false);
  });

  it('closes on Escape from anywhere and reopens on the next click', () => {
    const button = setup();
    fireEvent.mouseEnter(button);
    expect(shown()).toBe(true);
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(shown()).toBe(false);
    fireEvent.click(button);
    expect(shown()).toBe(true);
  });
});
