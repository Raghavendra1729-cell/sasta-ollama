// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fakeAnswer, fakeRun } from '../lib/recording.fixture';
import { DemoPage } from './DemoPage';

const recorded = () => ({ runs: { on: fakeRun('on'), off: fakeRun('off') }, answer: fakeAnswer() });
const reduceMotion = (matches: boolean) => vi.stubGlobal('matchMedia', () => ({ matches }));

beforeEach(() => reduceMotion(false));
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('DemoPage', () => {
  it('says what it is, the main result, and that nothing runs here', () => {
    render(<DemoPage {...recorded()} />);
    expect(screen.getByRole('heading', { level: 1 }).textContent).toContain('answers 3 people at once');
    screen.getByText(/That way, 3 users were all served after 4\.0 s\. One at a time, the same users took 12\.0 s, 3\.0 times as long\./);
    screen.getByText(/Recorded on 29 December 2026 on a MacBook Air with an Apple M2 and 16 GB\. No model is running here\./);
  });

  it('says that it is one run and links to the benchmark', () => {
    render(<DemoPage {...recorded()} />);
    const link = screen.getByRole('link', { name: 'benchmark in the README' });
    expect(link.closest('p')?.textContent).toContain('This is one recorded run');
    expect(link.getAttribute('href')).toMatch(/sasta-ollama#what-i-measured$/);
  });

  it('never asks a server for anything', () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    render(<DemoPage {...recorded()} />);
    expect(fetchMock).not.toHaveBeenCalled();
    for (const name of ['Generate', 'Start', 'Run all 6']) expect(screen.queryByRole('button', { name })).toBeNull();
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('plays the two runs by itself', () => {
    render(<DemoPage {...recorded()} />);
    within(screen.getByRole('region', { name: 'The same users on the same clock' })).getByRole('button', { name: 'Pause' });
  });

  it('shows the finished runs and explains the slider when less motion is asked for', () => {
    reduceMotion(true);
    render(<DemoPage {...recorded()} />);
    expect(screen.queryByRole('button', { name: 'Pause' })).toBeNull();
    screen.getByText(/Move the slider to walk through them/);
    expect(screen.getAllByText('All 3 answered')).toHaveLength(2);
  });

  it('shows the least certain word first, then the word that is clicked', () => {
    render(<DemoPage {...recorded()} />);
    const weighed = screen.getByRole('group', { name: 'Tokens the model weighed' });
    expect(within(weighed).getByText('60.0%').closest('.cand')?.textContent).toContain('wind');
    expect(within(weighed).getByText('30.0%').closest('.cand')?.className).toContain('is-chosen');
    fireEvent.click(screen.getByRole('button', { name: 'falls' }));
    expect(screen.getByRole('button', { name: 'falls' }).getAttribute('aria-pressed')).toBe('true');
    expect(within(weighed).getByText('90.0%').closest('.cand')?.className).toContain('is-chosen');
    expect(within(weighed).queryByText('60.0%')).toBeNull();
  });

  it('says how to make the recordings when the build has none', () => {
    render(<DemoPage runs={null} answer={null} />);
    screen.getByText('make record-demo');
  });
});
