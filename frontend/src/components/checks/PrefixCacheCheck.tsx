import { useState } from 'react';
import { chatOnce, clearPrefixCache, fetchStats } from '../../api/client';
import { CACHE_BENCHMARK_PROMPTS } from '../../lib/presets';
import { clamp, int, ms, one } from '../../lib/format';
import { Field, Quote, CheckCard, type Check } from './CheckCard';
import { NumberField } from '../NumberField';
import { useLiveCheck, type Suite } from '../../hooks/useLiveCheck';

type Size = '450' | '900' | '1300';

interface Result {
  coldMs: number;
  warmMs: number;
  followMs: number;
  speedup: number;
  cachedTokens: number;
  promptTokens: number;
  cacheMb: number;
  checks: Check[];
  coldText: string;
  warmText: string;
}

export function PrefixCacheCheck({ suite }: { suite: Suite }) {
  const [size, setSize] = useState<Size>('450');
  const [maxTokens, setMaxTokens] = useState(32);
  const [minSpeedup, setMinSpeedup] = useState(3);

  const check = useLiveCheck<Result>(suite, 'prefix', async () => {
    const system = CACHE_BENCHMARK_PROMPTS[size].content;
    const need = clamp(minSpeedup, 2, 10, 3);
    const base = { max_tokens: Math.round(clamp(maxTokens, 16, 64, 32)), temperature: 0, top_k: 40, top_p: 0.9, use_prefix_cache: true, debug: true };
    const ask = (q: string) =>
      chatOnce({ ...base, messages: [{ role: 'system', content: system }, { role: 'user', content: q }] });
    const q1 = 'In one concise sentence, explain why prefill is compute-bound.';
    const q2 = 'In one concise sentence, explain why decode is memory-bandwidth-bound.';

    await clearPrefixCache();
    const cold = await ask(q1);
    const warm = await ask(q1);
    const follow = await ask(q2);
    const live = await fetchStats();

    const coldMs = cold.sasta?.ttft_ms ?? 0;
    const warmMs = warm.sasta?.ttft_ms ?? 0;
    const speedup = warmMs > 0 ? coldMs / warmMs : 0;
    const coldText = cold.choices[0]?.message.content ?? '';
    const warmText = warm.choices[0]?.message.content ?? '';
    const followText = follow.choices[0]?.message.content ?? '';
    const cached = warm.sasta?.cached_prefix_tokens ?? 0;

    const checks = [
      { label: 'First request misses the cache', ok: !cold.sasta?.prefix_cache_hit },
      { label: 'Repeat request hits the cache', ok: Boolean(warm.sasta?.prefix_cache_hit), detail: `${int(cached)} tokens reused` },
      { label: 'Repeat reply is identical to the first', ok: coldText.length > 0 && coldText === warmText },
      { label: 'A new question with the same system prompt still hits', ok: Boolean(follow.sasta?.prefix_cache_hit) && followText.length > 0 },
      { label: `First token is at least ${need}x faster`, ok: speedup >= need, detail: `${one(speedup)}x` },
    ];
    return {
      passed: checks.every((c) => c.ok),
      result: {
        coldMs, warmMs, followMs: follow.sasta?.ttft_ms ?? 0, speedup, cachedTokens: cached,
        promptTokens: warm.sasta?.prompt_tokens ?? 0, cacheMb: live.prefix_cache.memory_mb,
        checks, coldText, warmText,
      },
    };
  });

  const r = check.result;
  return (
    <CheckCard
      suite={suite} id="prefix" title="Prefix cache speeds up repeats" status={check.status} error={check.error}
      summary="The same long system prompt is sent cold, then warm, then with a new question."
      tip="Passes when the warm reply is identical to the cold one, arrives faster, and a new question still reuses the cached prompt start."
      onRun={() => void check.trigger()} phase="Running cold, warm, then follow-up requests" checks={r?.checks}
      params={
        <>
          <Field id="pc-size" label="System prompt size">
            <select id="pc-size" className="input" value={size} disabled={suite.busy} onChange={(e) => setSize(e.target.value as Size)}>
              <option value="450">about 450 tokens</option>
              <option value="900">about 900 tokens</option>
              <option value="1300">about 1,300 tokens</option>
            </select>
          </Field>
          <NumberField id="pc-max" label="Max tokens" value={maxTokens} min={16} max={64} step={8} disabled={suite.busy} onChange={setMaxTokens} />
          <NumberField id="pc-min" label="Minimum speedup" value={minSpeedup} min={2} max={10} step={0.5} disabled={suite.busy} onChange={setMinSpeedup} />
        </>
      }
    >
      {r && (
        <>
          <p className="num facts">
            Cold {ms(r.coldMs)}, warm {ms(r.warmMs)}, follow-up {ms(r.followMs)}. Prompt {int(r.promptTokens)} tokens, cache holds {one(r.cacheMb)} MB.
          </p>
          <div className="quotes">
            <Quote title="Cold reply" text={r.coldText} />
            <Quote title="Warm reply" text={r.warmText} />
          </div>
        </>
      )}
    </CheckCard>
  );
}
