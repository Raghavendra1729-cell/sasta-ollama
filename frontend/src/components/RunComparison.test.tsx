// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fakeRun } from '../lib/recording.fixture';
import { RunComparison } from './RunComparison';

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const show = (autoplay = false) => render(<RunComparison on={fakeRun('on')} off={fakeRun('off')} autoplay={autoplay} />);
const run = (name: string) => within(screen.getByRole('group', { name }));
const lanes = (name: string) => run(name).getByRole('img');
const slider = () => screen.getByRole('slider', { name: 'Time in the recording' }) as HTMLInputElement;
const goTo = (ms: number) => fireEvent.change(slider(), { target: { value: String(ms) } });
const wait = (ms: number) => act(() => void vi.advanceTimersByTime(ms));

describe('RunComparison', () => {
  it('computes the three numbers of each run from its recording', () => {
    show();
    const numbers = (name: string) => run(name).getAllByRole('definition').map((d) => d.textContent);
    expect(numbers('Batching on')).toEqual(['4.0 s', '75.0', '300 ms']);
    expect(numbers('Batching off')).toEqual(['12.0 s', '25.0', '4.2 s']);
  });

  it('says how many requests each server takes at a time', () => {
    show();
    run('Batching on').getByText('up to 8 requests in one batch');
    run('Batching off').getByText('one request at a time');
  });

  it('draws both runs on the time axis of the slower one', () => {
    show();
    const right = (name: string) =>
      Math.max(...[...lanes(name).querySelectorAll('rect[data-phase]')].map((r) => Number(r.getAttribute('x')) + Number(r.getAttribute('width'))));
    // jsdom has no layout, so the chart is 1000 wide and the plot runs from 56 to 1000.
    expect(right('Batching on')).toBeCloseTo(56 + (3750 / 12_000) * 944);
    expect(right('Batching off')).toBeCloseTo(56 + (11_750 / 12_000) * 944);
  });

  it('shows one run finished while the other still has people waiting', () => {
    show();
    goTo(5000);
    run('Batching on').getByText('All 3 answered');
    run('Batching off').getByText('1 of 3 answered');
    run('Batching on').getByText('0 waiting');
    run('Batching off').getByText('1 waiting');
    expect(lanes('Batching off').querySelectorAll('g[data-live="true"]')).toHaveLength(1);
  });

  it('opens on the finished picture and plays on request', () => {
    show();
    run('Batching off').getByText('All 3 answered');
    fireEvent.click(screen.getByRole('button', { name: 'Play' }));
    run('Batching off').getByText('0 of 3 answered');
    wait(1100);
    run('Batching on').getByText('All 3 answered');
    wait(5000);
    run('Batching off').getByText('All 3 answered');
    screen.getByRole('button', { name: 'Play' });
  });

  it('starts by itself when asked to, and can be paused and restarted', () => {
    show(true);
    wait(500);
    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    const paused = slider().value;
    expect(Number(paused)).toBeGreaterThan(0);
    wait(2000);
    expect(slider().value).toBe(paused);
    fireEvent.click(screen.getByRole('button', { name: 'Restart' }));
    expect(slider().value).toBe('0');
  });

  it('says in words where the slider is', () => {
    show();
    goTo(5000);
    expect(slider().getAttribute('aria-valuetext')).toBe('5.0 seconds');
  });
});
