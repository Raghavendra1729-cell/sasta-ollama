import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { promptPlaceholder } from '../lib/keyboard';
import type { ChatMessage, Sampling } from '../api/types';
import { InfoTip } from '../components/InfoTip';
import { NotReady } from '../components/NotReady';
import { NumberField } from '../components/NumberField';
import { RequestFacts } from '../components/RequestFacts';
import { StepList } from '../components/StepList';
import { TokenProse } from '../components/TokenProse';
import { useCountdown } from '../hooks/useCountdown';
import { useChatStream } from '../hooks/useChatStream';
import type { ServerStatus } from '../hooks/useServerStats';
import { approxTokens, int } from '../lib/format';
import { prefersReducedMotion } from '../lib/motion';
import { PLAYGROUND_SYSTEM_PRESETS, QUICK_PROMPTS } from '../lib/presets';

const INITIAL: Sampling = {
  temperature: 0.7,
  top_k: 40,
  top_p: 0.9,
  max_tokens: 256,
  use_prefix_cache: true,
};

export const PlaygroundPage = memo(function PlaygroundPage({ status }: { status: ServerStatus }) {
  const ready = status === 'ready';
  const { run, start, stop, clear } = useChatStream();
  const [system, setSystem] = useState('');
  const [prompt, setPrompt] = useState('');
  const [config, setConfig] = useState<Sampling>(INITIAL);
  const [showSystem, setShowSystem] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [follow, setFollow] = useState(true);
  const [copied, setCopied] = useState(false);
  const [alternatives, setAlternatives] = useState(true);
  const [runHadAlternatives, setRunHadAlternatives] = useState(true);
  const copyTimer = useRef<number | undefined>(undefined);
  const promptRef = useRef<HTMLTextAreaElement>(null);

  const output = useMemo(() => run.steps.map((s) => s.text).join(''), [run.steps]);
  const presetId = PLAYGROUND_SYSTEM_PRESETS.find((p) => p.content === system)?.id ?? 'custom';
  const retryIn = useCountdown(run.error?.status === 429 ? Number(run.error.retryAfter) || 2 : 0, run.error);
  const [placeholder] = useState(promptPlaceholder);
  const fresh = run.steps.length === 0 && !run.running;
  const canClear = !run.running && (run.steps.length > 0 || run.error !== null);

  const generate = () => {
    const text = prompt.trim();
    if (!text || run.running || !ready) return;
    const messages: ChatMessage[] = [];
    if (system.trim()) messages.push({ role: 'system', content: system });
    messages.push({ role: 'user', content: text });
    setSelected(null);
    setFollow(true);
    setRunHadAlternatives(alternatives);
    void start({ messages, ...config, ...(alternatives ? { debug: true } : {}) });
  };

  const pick = useCallback((index: number) => {
    setSelected(index);
    setFollow(false);
    const behavior = prefersReducedMotion() ? 'auto' : 'smooth';
    requestAnimationFrame(() => {
      document.getElementById(`step-${index}`)?.scrollIntoView({ block: 'nearest', behavior });
      document.getElementById(`token-${index}`)?.scrollIntoView({ block: 'nearest', behavior });
    });
  }, []);

  useEffect(() => () => window.clearTimeout(copyTimer.current), []);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(output);
      setCopied(true);
      window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard blocked; nothing to report
    }
  };

  const field = (key: 'temperature' | 'top_k' | 'top_p' | 'max_tokens') => ({
    value: config[key],
    disabled: run.running,
    onChange: (v: number) => setConfig({ ...config, [key]: v }),
  });

  return (
    <div className="split">
      <section className="split-main" aria-label="Prompt and output">
        <div className="composer">
          <label htmlFor="pg-prompt" className="label">
            Prompt
          </label>
          <textarea
            ref={promptRef}
            id="pg-prompt"
            className="input area"
            rows={3}
            value={prompt}
            disabled={run.running}
            placeholder={placeholder}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                e.preventDefault();
                generate();
              }
            }}
          />

          <div className="actions">
            <button type="button" className="btn btn-primary" onClick={generate} disabled={!ready || run.running || !prompt.trim() || retryIn > 0}>
              {retryIn > 0 ? `Retry in ${retryIn}` : run.running ? 'Generating' : 'Generate'}
            </button>
            {run.running && (
              <button type="button" className="btn btn-danger" onClick={stop}>
                Stop
              </button>
            )}
            <button type="button" className="btn" onClick={() => { clear(); setSelected(null); }} disabled={!canClear}>
              Clear
            </button>
            <NotReady status={status}>The model is not ready.</NotReady>
          </div>

          <details className="settings">
            <summary>
              Settings{' '}
              <span className="muted num">
                temperature {config.temperature}, up to {int(config.max_tokens)} tokens, {system.trim() ? 'with' : 'no'} system prompt
              </span>
            </summary>
            <div className="fields" aria-label="Sampling settings">
              <NumberField id="pg-temp" label="Temperature" min={0} max={2} step={0.1} tip="0 always takes the most likely token. Higher values pick less likely tokens more often." {...field('temperature')} />
              <NumberField id="pg-topk" label="Top-K" min={0} max={200} tip="Only the K most likely tokens can be picked." {...field('top_k')} />
              <NumberField id="pg-topp" label="Top-P" min={0.05} max={1} step={0.05} tip="Only the smallest set of tokens whose probabilities add up to P can be picked." {...field('top_p')} />
              <NumberField id="pg-max" label="Max tokens" min={16} max={512} step={16} {...field('max_tokens')} />
              <div className="check">
                <input
                  id="pg-cache"
                  type="checkbox"
                  checked={config.use_prefix_cache}
                  disabled={run.running}
                  onChange={(e) => setConfig({ ...config, use_prefix_cache: e.target.checked })}
                />
                <label htmlFor="pg-cache">Prefix cache</label>
                <InfoTip label="Prefix cache" text="Reuses the stored work for a system prompt the server has already read, so the first token arrives sooner." />
              </div>
              <div className="check">
                <input
                  id="pg-alts"
                  type="checkbox"
                  checked={alternatives}
                  disabled={run.running}
                  onChange={(e) => setAlternatives(e.target.checked)}
                />
                <label htmlFor="pg-alts">Show alternatives</label>
                <InfoTip
                  label="Show alternatives"
                  text="Asks the server for the top 5 candidates at each step. That is extra work for all running requests, so turn it off when measuring speed."
                />
              </div>
            </div>
            <div className="system-row">
              <button
                type="button"
                className="link-btn"
                aria-expanded={showSystem}
                aria-controls="pg-system"
                onClick={() => setShowSystem((v) => !v)}
              >
                System prompt{' '}
                <span className="muted num">{system.trim() ? `about ${int(approxTokens(system))} tokens` : 'none'}</span>
              </button>
              <label htmlFor="pg-preset" className="sr-only">
                System prompt preset
              </label>
              <select
                id="pg-preset"
                className="input"
                value={presetId}
                disabled={run.running}
                onChange={(e) => {
                  const hit = PLAYGROUND_SYSTEM_PRESETS.find((p) => p.id === e.target.value);
                  if (hit) setSystem(hit.content);
                }}
              >
                {PLAYGROUND_SYSTEM_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
                {presetId === 'custom' && <option value="custom">Custom</option>}
              </select>
            </div>

            {showSystem && (
              <textarea
                id="pg-system"
                className="input area"
                rows={4}
                aria-label="System prompt text"
                value={system}
                disabled={run.running}
                onChange={(e) => setSystem(e.target.value)}
              />
            )}
          </details>

          {run.error && (
            <div className="run-error" role="alert">
              <strong>{run.error.title}.</strong> {run.error.detail}
            </div>
          )}
        </div>

        <div className="output">
          <div className="pane-head">
            <h2>Output</h2>
            {output && (
              <button type="button" className="link-btn" onClick={() => void copy()}>
                {copied ? 'Copied' : 'Copy'}
              </button>
            )}
          </div>
          {fresh ? (
            <div className="empty-state">
              <p>Ask something to see each word the model chose and the four it passed over. Or start from an example:</p>
              {QUICK_PROMPTS.map((example) => (
                <button
                  key={example}
                  type="button"
                  className="btn"
                  onClick={() => {
                    setPrompt(example);
                    promptRef.current?.focus();
                  }}
                >
                  {example}
                </button>
              ))}
            </div>
          ) : (
            <TokenProse steps={run.steps} selected={selected} onSelect={pick} follow={follow && run.running} />
          )}
          <p className="sr-only" aria-live="polite">
            {run.running ? '' : output}
          </p>
        </div>

        <RequestFacts stats={run.stats} finish={run.finish} running={run.running} />
      </section>

      <aside className="split-side" aria-label="Decode steps">
        <div className="pane-head">
          <h2>
            Steps <span className="muted num">{run.steps.length}</span>
          </h2>
          <label className="check check-inline" htmlFor="pg-follow">
            <input id="pg-follow" type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />
            Follow
          </label>
        </div>
        {fresh ? (
          <p className="empty">Each step shows the five most likely next tokens, with the chosen one in blue, and how long the step took.</p>
        ) : !runHadAlternatives && run.steps.length > 0 ? (
          <p className="empty">Alternatives are off for this answer.</p>
        ) : runHadAlternatives && !run.running && run.steps.length > 0 && !run.steps.some((s) => s.top5.length > 0) ? (
          <p className="empty">The server sent no alternatives for this answer.</p>
        ) : (
          <StepList steps={run.steps} selected={selected} onSelect={pick} follow={follow && run.running} />
        )}
      </aside>
    </div>
  );
});
