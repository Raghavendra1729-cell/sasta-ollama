// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import type { RequestStats } from '../api/types';
import { RequestFacts } from './RequestFacts';

afterEach(cleanup);

const stats: RequestStats = {
  ttft_ms: 120, queue_wait_ms: 1, tpot_ms: 23, p95_itl_ms: 25, total_ms: 900, prompt_tokens: 420,
  cached_prefix_tokens: 0, prefix_cache_hit: false, decode_tokens: 30, decode_tps: 43, peak_memory_gb: 1.9,
};

describe('RequestFacts', () => {
  it('names the tokens that came from the prefix cache', () => {
    render(<RequestFacts stats={{ ...stats, prefix_cache_hit: true, cached_prefix_tokens: 400 }} finish="stop" running={false} />);
    screen.getByText(/prefix cache hit, 400 tokens/);
  });

  it('does not mention the cache when it gave nothing', () => {
    const { container } = render(<RequestFacts stats={stats} finish="stop" running={false} />);
    expect(container.textContent).toContain('30 tokens, model finished');
    expect(container.textContent).not.toContain('cache');
  });
});
