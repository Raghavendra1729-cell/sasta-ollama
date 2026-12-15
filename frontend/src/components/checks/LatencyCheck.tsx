import { useState } from 'react';
import { streamChat } from '../../api/client';
import type { RequestStats } from '../../api/types';
import { clamp, int, ms, one, percentile } from '../../lib/format';
import { CheckCard, type Check } from './CheckCard';
import { NumberField } from '../NumberField';
import { isValidTop5, useLiveCheck, type Suite } from '../../hooks/useLiveCheck';

interface Result {
  ttft: number;
  tpot: number;
  p50: number;
  p95: number;
  max: number;
  slo: number;
  tps: number;
  samples: number[];
  validProbs: number;
  probSteps: number;
  checks: Check[];
}

export function LatencyCheck({ suite }: { suite: Suite }) {
  const [tokens, setTokens] = useState(48);
  const [slo, setSlo] = useState(65);
  const [temp, setTemp] = useState(0.2);

  const check = useLiveCheck<Result>(suite, 'latency', async () => {
    const limit = clamp(slo, 40, 150, 65);
    const samples: number[] = [];
    let probSteps = 0;
    let validProbs = 0;

    const end = await streamChat(
      {
        messages: [{ role: 'user', content: 'Explain how transformer KV-caching turns quadratic autoregressive decoding into linear work per token, covering memory bandwidth and cache eviction tradeoffs.' }],
        max_tokens: Math.round(clamp(tokens, 24, 96, 48)),
        temperature: clamp(temp, 0, 1, 0.2),
        top_k: 40, top_p: 0.9, use_prefix_cache: false, debug: true,
      },
      {
        onContent: (_text, info) => {
          if (!info?.top5?.length) return;
          probSteps += 1;
          if (isValidTop5(info.top5, true)) validProbs += 1;
          if ((info.step ?? 0) > 0 && info.itl_ms !== undefined) samples.push(info.itl_ms);
        },
      }
    );
    if (end.streamError) throw new Error(end.streamError);

    const stats: RequestStats | undefined = end.stats;
    const sorted = [...samples].sort((a, b) => a - b);
    const p95 = stats?.p95_itl_ms || percentile(samples, 95) || 0;
    const tps = stats?.decode_tps ?? 0;
    const checks = [
      { label: 'Enough steps were timed', ok: samples.length >= 2, detail: `${samples.length} gaps` },
      { label: `p95 gap between tokens is under ${limit} ms`, ok: p95 <= limit, detail: ms(p95) },
      { label: 'Decode speed was reported', ok: tps > 0, detail: `${one(tps)} tok/s` },
      { label: 'Every step has five valid probabilities', ok: probSteps > 0 && validProbs === probSteps, detail: `${validProbs} of ${probSteps}` },
    ];
    return {
      passed: checks.every((c) => c.ok),
      result: {
        ttft: stats?.ttft_ms ?? 0, tpot: stats?.tpot_ms ?? 0, p50: percentile(samples, 50) ?? 0, p95,
        max: sorted.length ? sorted[sorted.length - 1] : 0, slo: limit, tps, samples, validProbs, probSteps, checks,
      },
    };
  });

  const r = check.result;
  const top = r ? Math.max(r.max * 1.15, r.slo * 1.2, 10) : 100;
  return (
    <CheckCard
      suite={suite} id="latency" title="Steady decode speed" status={check.status} error={check.error}
      summary="Streams one answer and times the gap between tokens."
      tip="Passes when 95% of token gaps stay under the limit and every step reports five valid probabilities."
      onRun={() => void check.trigger()} phase="Streaming and timing tokens" checks={r?.checks}
      params={
        <>
          <NumberField id="lt-tok" label="Tokens" value={tokens} min={24} max={96} step={8} disabled={suite.busy} onChange={setTokens} />
          <NumberField id="lt-slo" label="p95 limit (ms)" value={slo} min={40} max={150} step={5} disabled={suite.busy} onChange={setSlo} />
          <NumberField id="lt-temp" label="Temperature" value={temp} min={0} max={1} step={0.1} disabled={suite.busy} onChange={setTemp} />
        </>
      }
    >
      {r && (
        <>
          <p className="num facts">
            TTFT {ms(r.ttft)}, TPOT {ms(r.tpot)}, p50 gap {ms(r.p50)}, p95 gap {ms(r.p95)}, slowest {ms(r.max)}, {int(r.tps)} tok/s.
          </p>
          <svg className="itl" viewBox="0 0 300 60" preserveAspectRatio="none" role="img" aria-label="Gap between tokens, one bar per step, with the limit drawn as a line">
            {r.samples.map((v, i) => {
              const w = 300 / r.samples.length;
              const h = (v / top) * 58;
              return <rect key={i} x={i * w + 0.5} y={60 - h} width={Math.max(0.5, w - 1)} height={h} className={v > r.slo ? 'itl-over' : 'itl-bar'} />;
            })}
            <line x1="0" x2="300" y1={60 - (r.slo / top) * 58} y2={60 - (r.slo / top) * 58} className="itl-limit" />
          </svg>
        </>
      )}
    </CheckCard>
  );
}
