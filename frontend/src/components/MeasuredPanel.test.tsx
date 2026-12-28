// @vitest-environment jsdom
import { cleanup, render, screen, within } from '@testing-library/react';
import summary from 'virtual:bench-summary';
import { afterEach, describe, expect, it } from 'vitest';
import type { BenchSeries, BenchSummary } from '../lib/benchSummary';
import { pickComparison } from '../lib/measured';
import { MeasuredPanel } from './MeasuredPanel';

afterEach(cleanup);

const series = (label: string, tok: number[], ttft: number[]): BenchSeries => ({
  label,
  file: `${label}-x.json`,
  date: '2026-12-14T20:00:00+05:30',
  machine: 'Apple M2',
  maxTokens: 128,
  levels: [1, 8].map((users, i) => ({ users, totalTokS: tok[i], ttftP50Ms: ttft[i] })),
});

const fixture: BenchSummary = {
  series: [
    series('sasta-batching-on', [30.2, 90], [120, 340]),
    series('sasta-batching-off', [30.3, 30], [121, 10055]),
    series('mlx-lm-server', [35.8, 160.7], [69, 119]),
  ],
};

describe('MeasuredPanel', () => {
  it('shows a bar value per series, the sentence and the legend', () => {
    render(<MeasuredPanel comparison={pickComparison(fixture)} />);
    const group = (name: string) => within(screen.getByRole('group', { name }));
    expect(group('8 users').getByText('90.0').closest('li')?.textContent).toContain('Batching on');
    expect(group('8 users').getByText('30.0').closest('li')?.textContent).toContain('Batching off');
    expect(group('8 users').getByText('160.7').closest('li')?.textContent).toContain('mlx_lm.server');
    expect(group('1 user').getByText('30.2').closest('li')?.textContent).toContain('Batching on');
    expect(group('1 user').getByText('35.8').closest('li')?.textContent).toContain('mlx_lm.server');
    expect(screen.getAllByText('mlx_lm.server').length).toBeGreaterThan(1);
    screen.getByText('8 users: 90.0 tok/s with batching and 30.0 without, first token in 340 ms instead of 10.1 s.');
  });

  it('says that the Mac had slowed down next to the bars it concerns', () => {
    const slow: BenchSummary = {
      series: [fixture.series[0], series('sasta-batching-off', [30.3, 20], [121, 15000])],
    };
    render(<MeasuredPanel comparison={pickComparison(slow)} />);
    screen.getByText(/^1 user: 30.2 tok\/s with batching and 30.3 without/);
    screen.getByText(/^The Mac had slowed down by the run with 8 users and batching off/);
  });

  it('shows the empty state', () => {
    render(<MeasuredPanel comparison={null} />);
    screen.getByText(/No load test results yet/);
  });

  it('names the files in the footnote', () => {
    render(<MeasuredPanel comparison={pickComparison(fixture)} />);
    for (const f of ['sasta-batching-on-x.json', 'sasta-batching-off-x.json', 'mlx-lm-server-x.json']) screen.getByText(f);
  });

  it('shows only numbers that exist in the real bench data', () => {
    const { container } = render(<MeasuredPanel comparison={pickComparison(summary)} />);
    const text = container.textContent ?? '';
    expect(text).toMatch(/\d/);
    const known = new Set<string>();
    for (const s of summary.series)
      for (const l of s.levels) {
        known.add(l.totalTokS.toFixed(1));
        known.add(String(Math.round(l.ttftP50Ms)));
        known.add((l.ttftP50Ms / 1000).toFixed(1));
        known.add(String(l.users));
      }
    const bars = [...container.querySelectorAll('.measured-value')].map((e) => e.textContent);
    const times = [...container.querySelectorAll('.measured-ttft td')].map((e) => e.textContent!.split(' ')[0]);
    for (const v of [...bars, ...times]) expect(known.has(v!)).toBe(true);
  });

  it('lists the other measured series with their files', () => {
    const extra: BenchSummary = {
      series: [...fixture.series, { ...series('sasta-batching-on-8-users-extra', [157.6], [1495]), levels: [{ users: 8, totalTokS: 157.6, ttftP50Ms: 1495 }] }],
    };
    render(<MeasuredPanel comparison={pickComparison(extra)} />);
    screen.getByText('sasta-batching-on-8-users-extra-x.json');
    screen.getByText('8 users: 157.6 tok/s');
  });

  it('omits max tokens unless on and off agree, and never draws NaN widths', () => {
    const odd: BenchSummary = { series: [fixture.series[0], { ...fixture.series[1], maxTokens: 64 }] };
    const { container } = render(<MeasuredPanel comparison={pickComparison(odd)} />);
    expect(container.textContent).not.toContain('max tokens');
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('shows max tokens when on and off agree', () => {
    const { container } = render(<MeasuredPanel comparison={pickComparison(fixture)} />);
    expect(container.textContent).toContain('128 max tokens per request');
  });
});
