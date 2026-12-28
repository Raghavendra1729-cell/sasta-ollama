import { Fragment } from 'react';
import type { Finish } from '../hooks/useChatStream';
import type { RequestStats } from '../api/types';
import { int, ms, one, two } from '../lib/format';
import { InfoTip } from './InfoTip';

const FINISH_TEXT: Record<Exclude<Finish, 'error'>, { alone: string; inline: string }> = {
  stop: { alone: 'Model finished', inline: 'model finished' },
  length: { alone: 'Hit max tokens', inline: 'hit max tokens' },
  stopped: { alone: 'Stopped by you', inline: 'stopped by you' },
};

interface RequestFactsProps {
  stats: RequestStats | null;
  finish: Finish | null;
  running: boolean;
}

export function RequestFacts({ stats, finish, running }: RequestFactsProps) {
  if (running) return <p className="facts">Streaming</p>;
  if (finish === 'error') return null; // the message above the output says what happened
  if (!stats) return finish ? <p className="facts">{FINISH_TEXT[finish].alone}</p> : null;

  const facts = [
    <>
      First token {ms(stats.ttft_ms)}
      <InfoTip label="First token" text="The wait before the first word appears, including any time in the queue." />
    </>,
    <>{one(stats.decode_tps)} tok/s</>,
    <>
      p95 gap {ms(stats.p95_itl_ms)}
    </>,
    ...(stats.prefix_cache_hit ? [<>prefix cache hit, {int(stats.cached_prefix_tokens)} tokens</>] : []),
    <>
      {int(stats.decode_tokens)} tokens{finish ? `, ${FINISH_TEXT[finish].inline}` : ''}
    </>,
  ];

  return (
    <div className="facts-block">
      <p className="facts">
        {facts.map((f, i) => (
          <Fragment key={i}>
            {i > 0 && ' · '}
            {f}
          </Fragment>
        ))}
      </p>
      <details className="facts-more">
        <summary>More</summary>
        <p className="facts">
          Queue wait {ms(stats.queue_wait_ms)}, peak memory {two(stats.peak_memory_gb)} GB
        </p>
      </details>
    </div>
  );
}
