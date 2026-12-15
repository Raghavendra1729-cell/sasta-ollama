import { useState } from 'react';
import { chatOnce, clearPrefixCache } from '../../api/client';
import { CACHE_BENCHMARK_PROMPTS } from '../../lib/presets';
import { clamp, int, ms } from '../../lib/format';
import { Field, Quote, CheckCard, type Check } from './CheckCard';
import { NumberField } from '../NumberField';
import { useLiveCheck, type Suite } from '../../hooks/useLiveCheck';

interface Result {
  reply: string;
  line: string;
  checks: Check[];
}

export function MultiTurnCheck({ suite }: { suite: Suite }) {
  const [codeWord, setCodeWord] = useState('BLUE-42');
  const [size, setSize] = useState<'450' | '900'>('450');
  const [maxTokens, setMaxTokens] = useState(32);

  const check = useLiveCheck<Result>(suite, 'multiturn', async () => {
    const code = codeWord.trim() || 'BLUE-42';
    const base = { max_tokens: Math.round(clamp(maxTokens, 16, 64, 32)), temperature: 0, top_k: 40, top_p: 0.9, use_prefix_cache: true, debug: true };
    const system = { role: 'system' as const, content: CACHE_BENCHMARK_PROMPTS[size].content };
    const user1 = { role: 'user' as const, content: `Remember this exact verification code: ${code}. Reply with just OK.` };
    const user2 = { role: 'user' as const, content: 'What exact verification code did I just give you? Reply with only the code.' };

    await clearPrefixCache();
    const turn1 = await chatOnce({ ...base, messages: [system, user1] });
    const answer1 = turn1.choices[0]?.message.content.trim() || 'OK';
    const turn2 = await chatOnce({ ...base, messages: [system, user1, { role: 'assistant', content: answer1 }, user2] });
    const reply = turn2.choices[0]?.message.content ?? '';

    const hit = Boolean(turn2.sasta?.prefix_cache_hit);
    const checks = [
      { label: 'Second turn reuses the cached system prompt', ok: hit, detail: `${int(turn2.sasta?.cached_prefix_tokens)} of ${int(turn2.sasta?.prompt_tokens)} tokens` },
      { label: `The model recalls ${code}`, ok: reply.toUpperCase().includes(code.toUpperCase()) },
    ];
    return {
      passed: checks.every((c) => c.ok),
      result: { reply, checks, line: `Turn 1 first token ${ms(turn1.sasta?.ttft_ms)}, turn 2 ${ms(turn2.sasta?.ttft_ms)}.` },
    };
  });

  const r = check.result;
  return (
    <CheckCard
      suite={suite} id="multiturn" title="Memory across turns with a cached prefix" status={check.status} error={check.error}
      summary="A code word is given in turn 1 and asked for in turn 2, with the cache on."
      tip="Reusing cached prompt memory must not lose or mix up the conversation."
      onRun={() => void check.trigger()} phase="Running two turns" checks={r?.checks}
      params={
        <>
          <Field id="mt-code" label="Code word">
            <input id="mt-code" className="input num" value={codeWord} disabled={suite.busy} onChange={(e) => setCodeWord(e.target.value)} />
          </Field>
          <Field id="mt-size" label="System prompt size">
            <select id="mt-size" className="input" value={size} disabled={suite.busy} onChange={(e) => setSize(e.target.value as '450' | '900')}>
              <option value="450">about 450 tokens</option>
              <option value="900">about 900 tokens</option>
            </select>
          </Field>
          <NumberField id="mt-max" label="Max tokens" value={maxTokens} min={16} max={64} step={8} disabled={suite.busy} onChange={setMaxTokens} />
        </>
      }
    >
      {r && (
        <>
          <p className="num facts">{r.line}</p>
          <Quote title="Turn 2 reply" text={r.reply} />
        </>
      )}
    </CheckCard>
  );
}
