import { useState } from 'react';
import { chatOnce, streamChat } from '../../api/client';
import type { ChatBody } from '../../api/types';
import { clamp, int, percent } from '../../lib/format';
import { Quote, CheckCard, type Check } from './CheckCard';
import { NumberField } from '../NumberField';
import { isValidTop5, useLiveCheck, type Suite } from '../../hooks/useLiveCheck';

interface Result {
  greedyText: string;
  hotText: string;
  checks: Check[];
}

// A token this likely stays at about 100% at any temperature.
const CERTAIN = 0.995;

interface Trace {
  text: string;
  steps: number;
  rank1: number;
  firstTop: number;
  valid: boolean;
}

async function trace(body: ChatBody): Promise<Trace> {
  const t: Trace = { text: '', steps: 0, rank1: 0, firstTop: 0, valid: true };
  const end = await streamChat(body, {
    onContent: (text, info) => {
      t.text += text;
      if (!info?.top5?.length) return;
      if (t.steps === 0) t.firstTop = info.top5[0].p;
      t.steps += 1;
      if (!isValidTop5(info.top5, false)) t.valid = false;
      if (info.top5[0].token === text) t.rank1 += 1;
    },
  });
  if (end.streamError) throw new Error(end.streamError);
  return t;
}

export function SamplingCheck({ suite }: { suite: Suite }) {
  const [tokens, setTokens] = useState(24);
  const [hotTemp, setHotTemp] = useState(1.2);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.95);

  const check = useLiveCheck<Result>(suite, 'sampling', async () => {
    const heat = clamp(hotTemp, 1.1, 1.6, 1.2);
    const messages = [{ role: 'user' as const, content: 'Write a vivid, creative metaphor explaining how a KV-cache speeds up a language model.' }];
    const max_tokens = Math.round(clamp(tokens, 16, 48, 24));
    const greedy: ChatBody = { messages, max_tokens, temperature: 0, top_k: 40, top_p: 0.9, use_prefix_cache: false, debug: true };

    const first = await trace(greedy);
    const second = await chatOnce(greedy);
    const hot = await trace({
      ...greedy, temperature: heat, top_k: Math.round(clamp(topK, 5, 100, 40)), top_p: clamp(topP, 0.5, 1, 0.95),
    });

    const rate = first.steps > 0 ? first.rank1 / first.steps : 0;
    const checks = [
      { label: 'Two greedy runs give the same text', ok: first.text.length > 0 && first.text === (second.choices[0]?.message.content ?? '') },
      { label: 'Greedy always takes the most likely token', ok: first.steps > 0 && rate >= 0.95, detail: `${int(first.rank1)} of ${int(first.steps)}` },
      { label: 'The hot run produced tokens', ok: hot.steps > 0, detail: `${int(hot.steps - hot.rank1)} off the top choice` },
      { label: 'All probability lists are valid', ok: first.valid && hot.valid },
      { label: 'Heat flattens the first step', ok: hot.firstTop < first.firstTop || first.firstTop >= CERTAIN, detail: `${percent(first.firstTop)} greedy, ${percent(hot.firstTop)} hot` },
    ];
    return { passed: checks.every((c) => c.ok), result: { greedyText: first.text, hotText: hot.text, checks } };
  });

  const r = check.result;
  return (
    <CheckCard
      suite={suite} id="sampling" title="Greedy versus hot sampling" status={check.status} error={check.error}
      summary="Temperature 0 must repeat itself and pick the top token every time. A high temperature must make the top token less likely."
      tip="Compares the text of two runs at temperature 0, then the probabilities of the first step with those of a run at a high temperature."
      onRun={() => void check.trigger()} phase="Running greedy twice, then a hot run" checks={r?.checks}
      params={
        <>
          <NumberField id="sm-tok" label="Tokens" value={tokens} min={16} max={48} step={8} disabled={suite.busy} onChange={setTokens} />
          <NumberField id="sm-temp" label="Hot temperature" value={hotTemp} min={1.1} max={1.6} step={0.1} disabled={suite.busy} onChange={setHotTemp} />
          <NumberField id="sm-k" label="Top-K" value={topK} min={5} max={100} step={5} disabled={suite.busy} onChange={setTopK} />
          <NumberField id="sm-p" label="Top-P" value={topP} min={0.5} max={1} step={0.05} disabled={suite.busy} onChange={setTopP} />
        </>
      }
    >
      {r && (
        <div className="quotes">
          <Quote title="Greedy" text={r.greedyText} />
          <Quote title="Hot" text={r.hotText} />
        </div>
      )}
    </CheckCard>
  );
}
