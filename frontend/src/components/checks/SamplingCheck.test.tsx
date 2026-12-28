// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, it, vi } from 'vitest';
import type { ChatBody } from '../../api/types';
import type { Suite } from '../../hooks/useLiveCheck';
import { SamplingCheck } from './SamplingCheck';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const suite: Suite = {
  ready: true, busy: false, resetKey: 0, claim: () => true, release: () => {}, register: () => {}, report: () => {},
};

// A server that always answers "Think"; `topProbability` is what it reports for that token.
function answerWith(topProbability: (body: ChatBody) => number) {
  vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => {
    const body: ChatBody = JSON.parse(String(init.body));
    if (!body.stream) return new Response(JSON.stringify({ choices: [{ message: { content: 'Think' } }] }));
    const top5 = [{ token: 'Think', p: topProbability(body) }, { token: 'A', p: 0.1 }];
    const frame = { choices: [{ delta: { content: 'Think' }, finish_reason: null }], sasta: { top5 } };
    return new Response(`data: ${JSON.stringify(frame)}\n\ndata: [DONE]\n\n`);
  }));
  render(<SamplingCheck suite={suite} />);
  fireEvent.click(screen.getByRole('button', { name: 'Run' }));
}

describe('SamplingCheck', () => {
  it('passes when a higher temperature lowers the top probability', async () => {
    answerWith((body) => (body.temperature === 0 ? 0.6 : 0.45));
    await screen.findByText('Pass');
  });

  it('fails on a server that ignores the temperature', async () => {
    answerWith(() => 0.6);
    await screen.findByText('Fail');
    screen.getByText('60.0% greedy, 60.0% hot');
  });
});
