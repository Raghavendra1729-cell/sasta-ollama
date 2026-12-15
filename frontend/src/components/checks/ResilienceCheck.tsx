import { useState } from 'react';
import { chatRaw, fetchStats, isAbort, streamChat } from '../../api/client';
import { clamp } from '../../lib/format';
import { CheckCard, type Check } from './CheckCard';
import { NumberField } from '../NumberField';
import { useLiveCheck, type Suite } from '../../hooks/useLiveCheck';

interface Result {
  cancelledBefore: number;
  cancelledAfter: number;
  abortedAt: number;
  probes: Array<{ label: string; status: number; message: string }>;
  checks: Check[];
}

const wait = (delay: number) => new Promise((resolve) => window.setTimeout(resolve, delay));

export function ResilienceCheck({ suite }: { suite: Suite }) {
  const [abortAt, setAbortAt] = useState(8);

  const check = useLiveCheck<Result>(suite, 'resilience', async (setPhase) => {
    const stopAfter = Math.round(clamp(abortAt, 4, 20, 8));
    const target = 200;

    setPhase(`Cancel: streaming ${target} tokens, aborting after ${stopAfter}`);
    const before = (await fetchStats()).totals.cancelled;
    const ctl = new AbortController();
    let seen = 0;
    try {
      await streamChat(
        { messages: [{ role: 'user', content: 'Write a detailed numbered list of 20 best practices for running local LLMs on Apple Silicon.' }], max_tokens: target, temperature: 0.4, use_prefix_cache: false },
        { onContent: () => { seen += 1; if (seen >= stopAfter) ctl.abort(); } },
        ctl.signal
      );
    } catch (err) {
      if (!isAbort(err)) throw err;
    }
    let after = before;
    for (const delay of [450, 350, 400, 600]) {
      await wait(delay);
      after = (await fetchStats()).totals.cancelled;
      if (after > before) break;
    }

    setPhase('Guard: sending 3 malformed requests');
    const specs = [
      { label: 'Blank prompt', payload: { messages: [{ role: 'user', content: '   ' }], max_tokens: 16 } },
      { label: 'Unknown role', payload: { messages: [{ role: 'admin', content: 'hello' }], max_tokens: 16 } },
      { label: 'Temperature above 2', payload: { messages: [{ role: 'user', content: 'hello' }], temperature: 2.5, max_tokens: 16 } },
    ];
    const responses = await Promise.all(specs.map((s) => chatRaw(s.payload)));
    const probes = specs.map((s, i) => ({ label: s.label, status: responses[i].status, message: responses[i].message }));

    const checks = [
      { label: 'Aborting a stream cancels the request on the server', ok: seen >= stopAfter && seen < target && after > before, detail: `cancelled ${before} to ${after}` },
      { label: 'Malformed requests are refused with 400', ok: probes.every((p) => p.status === 400) },
    ];
    return { passed: checks.every((c) => c.ok), result: { cancelledBefore: before, cancelledAfter: after, abortedAt: seen, probes, checks } };
  });

  const r = check.result;
  return (
    <CheckCard
      suite={suite} id="resilience" title="Cancel and bad input" status={check.status} error={check.error}
      summary="A stream cut halfway must be cancelled on the server, and three invalid bodies must be refused."
      tip="Queue overflow (429) is not checked here: a browser holds about 6 connections, fewer than the batch plus the queue. The backend tests and make loadtest cover it."
      onRun={() => void check.trigger()} phase={check.phase} checks={r?.checks}
      params={
        <>
          <NumberField id="rs-abort" label="Abort after tokens" value={abortAt} min={4} max={20} disabled={suite.busy} onChange={setAbortAt} />
        </>
      }
    >
      {r && (
        <>
          <ul className="chips" aria-label="Guard results">
            {r.probes.map((p) => (
              <li key={p.label} className={`chip ${p.status === 400 ? 'chip-ok' : 'chip-bad'}`} title={p.message}>
                {p.label}: {p.status}
              </li>
            ))}
          </ul>
        </>
      )}
    </CheckCard>
  );
}
