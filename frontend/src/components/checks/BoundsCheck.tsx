import { useState } from 'react';
import { chatOnce } from '../../api/client';
import { clamp } from '../../lib/format';
import { Quote, CheckCard, type Check } from './CheckCard';
import { NumberField } from '../NumberField';
import { useLiveCheck, type Suite } from '../../hooks/useLiveCheck';

interface Result {
  capText: string;
  stopText: string;
  checks: Check[];
}

export function BoundsCheck({ suite }: { suite: Suite }) {
  const [cap, setCap] = useState(12);

  const check = useLiveCheck<Result>(suite, 'bounds', async () => {
    const limit = Math.round(clamp(cap, 4, 32, 12));
    const base = { temperature: 0, top_k: 40, top_p: 0.9, use_prefix_cache: false, debug: true };
    const long = await chatOnce({ ...base, max_tokens: limit, messages: [{ role: 'user', content: 'Count from 1 to 100 separated by commas.' }] });
    const short = await chatOnce({ ...base, max_tokens: 64, messages: [{ role: 'user', content: 'Reply with only the single word YES.' }] });

    const longTokens = long.sasta?.decode_tokens ?? long.usage?.completion_tokens ?? 0;
    const shortTokens = short.sasta?.decode_tokens ?? short.usage?.completion_tokens ?? 0;
    const checks = [
      { label: 'A long answer stops at the limit', ok: long.choices[0]?.finish_reason === 'length' && longTokens === limit, detail: `${long.choices[0]?.finish_reason}, ${longTokens} of ${limit} tokens` },
      { label: 'A short answer ends on its own', ok: short.choices[0]?.finish_reason === 'stop' && shortTokens < 64, detail: `${short.choices[0]?.finish_reason}, ${shortTokens} tokens` },
    ];
    return {
      passed: checks.every((c) => c.ok),
      result: { capText: long.choices[0]?.message.content ?? '', stopText: short.choices[0]?.message.content ?? '', checks },
    };
  });

  const r = check.result;
  return (
    <CheckCard
      suite={suite} id="bounds" title="Max tokens and end of text" status={check.status} error={check.error}
      summary="One request must be cut at the limit. Another must stop by itself."
      tip="Checks finish_reason: length when the limit is hit and stop when the model ends."
      onRun={() => void check.trigger()} phase="Running two requests" checks={r?.checks}
      params={
        <NumberField id="bd-cap" label="Token limit" value={cap} min={4} max={32} disabled={suite.busy} onChange={setCap} />
      }
    >
      {r && (
        <div className="quotes">
          <Quote title="Cut at the limit" text={r.capText} />
          <Quote title="Ended by itself" text={r.stopText} />
        </div>
      )}
    </CheckCard>
  );
}
