// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { Sparkline } from './Sparkline';

afterEach(cleanup);

const spark = (props: Partial<Parameters<typeof Sparkline>[0]> = {}) => (
  <Sparkline label="Tokens per second" unit="tok/s" values={[10, 42.5, 30]} slots={60} minTop={10} {...props} />
);

describe('Sparkline', () => {
  it('reports the peak of the live values, not the scale top', () => {
    render(spark({ measured: { value: 90, caption: 'dashed: measured, 4 users, batching on' } }));
    screen.getByText(/peak 43 tok\/s/);
    expect(screen.getByRole('img').getAttribute('aria-label')).toContain('peak 43 tok/s');
  });

  it('draws and captions the measured line, and draws none when null', () => {
    const { container, rerender } = render(spark({ measured: { value: 90, caption: 'dashed: measured, 4 users, batching on' } }));
    screen.getByText(/dashed: measured, 4 users, batching on/);
    expect(container.querySelectorAll('.spark-measured')).toHaveLength(1);
    rerender(spark());
    expect(container.querySelectorAll('.spark-measured')).toHaveLength(0);
    expect(screen.queryByText(/dashed/)).toBeNull();
  });

  it('copes with no values and with a single slot', () => {
    const { container } = render(spark({ values: [], slots: 1 }));
    screen.getByText(/peak 0\.0 tok\/s/);
    expect(container.innerHTML).not.toContain('NaN');
    render(spark({ values: [1, 2, 3], slots: 1 }));
    expect(document.body.innerHTML).not.toContain('NaN');
  });
});
