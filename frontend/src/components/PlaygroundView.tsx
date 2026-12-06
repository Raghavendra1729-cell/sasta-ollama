import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  PLAYGROUND_SYSTEM_PRESETS,
  QUICK_PROMPTS,
  SystemPromptPresetId,
} from '../presets';
import {
  CompletionStats,
  DecodeStep,
  FinishReason,
  RunError,
  SamplingConfig,
} from '../types';
import {
  estimateApproxTokens,
  formatInt,
  formatMs,
  formatPercent,
  formatTps,
  formatTwoDecimal,
  visualizeToken,
} from '../utils';
import { InfoTip } from './InfoTip';

interface PlaygroundViewProps {
  connected: boolean;
  systemPrompt: string;
  onSystemPromptChange: (value: string) => void;
  prompt: string;
  onPromptChange: (value: string) => void;
  config: SamplingConfig;
  onConfigChange: (next: SamplingConfig) => void;
  isGenerating: boolean;
  steps: DecodeStep[];
  stats: CompletionStats | null;
  finishReason: FinishReason;
  error: RunError | null;
  onGenerate: () => void;
  onStop: () => void;
  onClear: () => void;
}

function detectPresetId(content: string): SystemPromptPresetId | 'custom' {
  const match = PLAYGROUND_SYSTEM_PRESETS.find((preset) => preset.content === content);
  return match ? match.id : 'custom';
}

function clampFloat(raw: string, min: number, max: number, fallback: number): number {
  const parsed = parseFloat(raw);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function clampInt(raw: string, min: number, max: number, fallback: number): number {
  const parsed = parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

interface TokenCellProps {
  step: DecodeStep;
  selected: boolean;
  onSelect: (index: number) => void;
  registerRef: (index: number, el: HTMLButtonElement | null) => void;
}

const TokenCell = memo<TokenCellProps>(({ step, selected, onSelect, registerRef }) => {
  return (
    <button
      ref={(el) => registerRef(step.index, el)}
      type="button"
      className={`token-cell ${selected ? 'is-selected' : ''}`}
      aria-pressed={selected}
      onClick={() => onSelect(step.index)}
      title={`Step ${step.index}: ${JSON.stringify(step.text)}${
        step.index === 0 ? ' (TTFT)' : ` (${step.itlMs.toFixed(1)} ms)`
      }`}
    >
      <span className="token-cell-idx tabular">{step.index}</span>
      <span className="token-cell-text" translate="no">
        {visualizeToken(step.text)}
      </span>
    </button>
  );
});
TokenCell.displayName = 'TokenCell';

interface StepRowProps {
  step: DecodeStep;
  selected: boolean;
  onSelect: (index: number) => void;
  registerRef: (index: number, el: HTMLButtonElement | null) => void;
}

const StepRow = memo<StepRowProps>(({ step, selected, onSelect, registerRef }) => {
  const chosenIdx = step.topCandidates.findIndex((c) => c.token === step.text);

  return (
    <button
      ref={(el) => registerRef(step.index, el)}
      type="button"
      className={`step-row ${selected ? 'is-selected' : ''}`}
      aria-pressed={selected}
      onClick={() => onSelect(step.index)}
    >
      <div className="step-row-left">
        <span className="step-row-num tabular">Step {step.index}</span>
        <span className="step-row-chosen" translate="no">
          {visualizeToken(step.text)}
        </span>
        {step.index === 0 ? (
          <span className="step-row-ttft">TTFT</span>
        ) : (
          <span className="step-row-itl tabular">
            {step.itlMs > 0 || step.topCandidates.length > 0
              ? `${step.itlMs.toFixed(1)}\u00A0ms`
              : '—'}
          </span>
        )}
      </div>

      <div className="step-row-candidates">
        {step.topCandidates.length === 0 ? (
          <span className="step-no-candidates">No probability trace recorded</span>
        ) : (
          step.topCandidates.map((cand, idx) => {
            const isChosen = idx === chosenIdx;
            const widthPct = Math.max(1, Math.min(100, cand.prob * 100));
            return (
              <div
                key={`${step.index}-${idx}`}
                className={`cand-line ${isChosen ? 'is-chosen' : ''}`}
              >
                <span className="cand-token" translate="no">
                  {visualizeToken(cand.token)}
                </span>
                <span className="cand-bar-track" aria-hidden="true">
                  <span className="cand-bar-fill" style={{ width: `${widthPct}%` }} />
                </span>
                <span className="cand-prob tabular">{formatPercent(cand.prob)}</span>
              </div>
            );
          })
        )}
      </div>
    </button>
  );
});
StepRow.displayName = 'StepRow';

export const PlaygroundView: React.FC<PlaygroundViewProps> = ({
  connected,
  systemPrompt,
  onSystemPromptChange,
  prompt,
  onPromptChange,
  config,
  onConfigChange,
  isGenerating,
  steps,
  stats,
  finishReason,
  error,
  onGenerate,
  onStop,
  onClear,
}) => {
  const [systemExpanded, setSystemExpanded] = useState(false);
  const [selectedStep, setSelectedStep] = useState<number | null>(null);
  const [followStream, setFollowStream] = useState(true);
  const [copiedOutput, setCopiedOutput] = useState(false);

  const promptRef = useRef<HTMLTextAreaElement | null>(null);
  const outputScrollRef = useRef<HTMLDivElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const tokenRefs = useRef<Map<number, HTMLButtonElement>>(new Map());
  const stepRefs = useRef<Map<number, HTMLButtonElement>>(new Map());
  const stepListRef = useRef<HTMLDivElement | null>(null);

  const approxSysTokens = estimateApproxTokens(systemPrompt);
  const activePreset = detectPresetId(systemPrompt);
  const outputText = useMemo(() => steps.map((s) => s.text).join(''), [steps]);

  useEffect(() => {
    if (steps.length === 0) {
      setSelectedStep(null);
      setCopiedOutput(false);
    }
  }, [steps.length]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!isGenerating || !outputScrollRef.current) return;
    outputScrollRef.current.scrollTop = outputScrollRef.current.scrollHeight;
  }, [outputText, isGenerating]);

  const handleCopyOutput = useCallback(async () => {
    if (!outputText) return;
    try {
      await navigator.clipboard.writeText(outputText);
      setCopiedOutput(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedOutput(false);
      }, 1500);
    } catch {
      return;
    }
  }, [outputText]);

  useEffect(() => {
    if (!followStream || steps.length === 0) return;
    const container = stepListRef.current;
    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  }, [steps.length, followStream]);

  const registerTokenRef = useCallback((index: number, el: HTMLButtonElement | null) => {
    if (el) tokenRefs.current.set(index, el);
    else tokenRefs.current.delete(index);
  }, []);

  const registerStepRef = useCallback((index: number, el: HTMLButtonElement | null) => {
    if (el) stepRefs.current.set(index, el);
    else stepRefs.current.delete(index);
  }, []);

  const handleSelectFromToken = useCallback((index: number) => {
    setSelectedStep(index);
    setFollowStream(false);
    stepRefs.current.get(index)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, []);

  const handleSelectFromStep = useCallback((index: number) => {
    setSelectedStep(index);
    setFollowStream(false);
    tokenRefs.current.get(index)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, []);

  const handlePresetChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const id = e.target.value as SystemPromptPresetId | 'custom';
    const match = PLAYGROUND_SYSTEM_PRESETS.find((preset) => preset.id === id);
    if (match) {
      onSystemPromptChange(match.content);
    }
  };

  const handleQuickPrompt = (text: string) => {
    onPromptChange(text);
    promptRef.current?.focus();
  };

  const handlePromptKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      if (connected && !isGenerating && prompt.trim()) {
        onGenerate();
      }
    }
  };

  const finishLabel =
    isGenerating
      ? 'Streaming…'
      : finishReason === 'stop'
        ? 'Stop'
        : finishReason === 'length'
          ? 'Max tokens'
          : finishReason === 'cancelled'
            ? 'Stopped'
            : finishReason === 'error'
              ? 'Error'
              : '—';

  const canClear = !isGenerating && (steps.length > 0 || stats !== null || error !== null);

  return (
    <div className="debugger-split">
      <section className="debugger-left" aria-label="Prompt input and generated tokens">
        <div className="prompt-panel">
          <div className="sys-row">
            <button
              type="button"
              className="sys-toggle"
              onClick={() => setSystemExpanded((prev) => !prev)}
              aria-expanded={systemExpanded}
              aria-controls="playground-system-drawer"
            >
              <span className="sys-chevron" aria-hidden="true">
                {systemExpanded ? '▾' : '▸'}
              </span>
              <span>System prompt</span>
              <span className="sys-tokens tabular">
                {approxSysTokens > 0 ? `~${formatInt(approxSysTokens)} tok` : 'None'}
              </span>
            </button>

            <div className="sys-preset-group">
              <label htmlFor="pg-sys-preset" className="sr-only">
                System prompt preset
              </label>
              <select
                id="pg-sys-preset"
                className="select-control"
                value={activePreset}
                onChange={handlePresetChange}
                disabled={isGenerating}
              >
                {PLAYGROUND_SYSTEM_PRESETS.map((preset) => (
                  <option key={preset.id} value={preset.id}>
                    {preset.label}
                  </option>
                ))}
                {activePreset === 'custom' && <option value="custom">Custom</option>}
              </select>
            </div>
          </div>

          {systemExpanded && (
            <div id="playground-system-drawer" className="sys-drawer">
              <label htmlFor="pg-sys-text" className="sr-only">
                System prompt text
              </label>
              <textarea
                id="pg-sys-text"
                className="text-area text-area-sys"
                rows={4}
                value={systemPrompt}
                onChange={(e) => onSystemPromptChange(e.target.value)}
                disabled={isGenerating}
                placeholder="System prompt…"
              />
            </div>
          )}

          <div className="prompt-field">
            <label htmlFor="pg-prompt" className="field-label">
              Prompt
            </label>

            <textarea
              ref={promptRef}
              id="pg-prompt"
              className="text-area text-area-prompt"
              rows={2}
              value={prompt}
              onChange={(e) => onPromptChange(e.target.value)}
              onKeyDown={handlePromptKeyDown}
              disabled={isGenerating}
              placeholder="Type a prompt… (⌘+Enter to run)"
            />
          </div>

          <div className="params-row" aria-label="Sampling settings">
            <div className="param-item">
              <div className="param-label-row">
                <label htmlFor="pg-temp">Temperature</label>
                <InfoTip
                  label="Temperature"
                  text="Controls randomness. Example: 0.0 always picks the safest #1 word, 0.7 is balanced, and 1.2+ gets more creative."
                />
              </div>
              <input
                id="pg-temp"
                type="number"
                inputMode="decimal"
                min={0}
                max={2}
                step={0.1}
                className="input-control tabular"
                value={config.temperature}
                disabled={isGenerating}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    temperature: clampFloat(e.target.value, 0, 2, 0.7),
                  })
                }
              />
            </div>

            <div className="param-item">
              <div className="param-label-row">
                <label htmlFor="pg-topk">Top-K</label>
                <InfoTip
                  label="Top-K"
                  text="Limits choices to the K most likely next words. Example: Top-K = 40 ignores every word ranked 41st or lower."
                />
              </div>
              <input
                id="pg-topk"
                type="number"
                inputMode="numeric"
                min={0}
                max={200}
                step={1}
                className="input-control tabular"
                value={config.top_k}
                disabled={isGenerating}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    top_k: clampInt(e.target.value, 0, 200, 40),
                  })
                }
              />
            </div>

            <div className="param-item">
              <div className="param-label-row">
                <label htmlFor="pg-topp">Top-P</label>
                <InfoTip
                  label="Top-P"
                  text="Keeps the smallest group of top words whose chances add up to P. Example: 0.9 keeps the top 90% probability mass."
                />
              </div>
              <input
                id="pg-topp"
                type="number"
                inputMode="decimal"
                min={0.05}
                max={1}
                step={0.05}
                className="input-control tabular"
                value={config.top_p}
                disabled={isGenerating}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    top_p: clampFloat(e.target.value, 0.05, 1, 0.9),
                  })
                }
              />
            </div>

            <div className="param-item">
              <div className="param-label-row">
                <label htmlFor="pg-max-tokens">Max tokens</label>
              </div>
              <input
                id="pg-max-tokens"
                type="number"
                inputMode="numeric"
                min={16}
                max={512}
                step={16}
                className="input-control tabular"
                value={config.max_tokens}
                disabled={isGenerating}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    max_tokens: clampInt(e.target.value, 16, 512, 128),
                  })
                }
              />
            </div>

            <div className="param-check">
              <input
                id="pg-prefix-cache"
                type="checkbox"
                checked={config.use_prefix_cache}
                disabled={isGenerating}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    use_prefix_cache: e.target.checked,
                  })
                }
              />
              <label htmlFor="pg-prefix-cache">Prefix cache</label>
              <InfoTip
                label="Prefix cache"
                text="Saves the system prompt's memory on the GPU so repeat prompts skip re-reading it. Example: wait time drops from ~1.5s to ~0.12s."
              />
            </div>
          </div>

          <div className="prompt-actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={onGenerate}
              disabled={!connected || isGenerating || !prompt.trim()}
            >
              {isGenerating ? 'Generating…' : 'Generate'}
            </button>

            {isGenerating && (
              <button type="button" className="btn btn-danger" onClick={onStop}>
                Stop
              </button>
            )}

            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => handleQuickPrompt(QUICK_PROMPTS[0])}
              disabled={isGenerating}
            >
              Example
            </button>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={onClear}
              disabled={!canClear}
            >
              Clear
            </button>

            {!connected && (
              <span className="inline-status-warn">
                Backend offline on{' '}
                <code className="inline-mono" translate="no">
                  :8000
                </code>
              </span>
            )}
          </div>

          {error && (
            <div className="run-error" role="alert">
              <strong>
                {error.code ? `HTTP ${error.code} — ` : ''}
                {error.title}:
              </strong>{' '}
              {error.detail}
              {error.retryAfter ? ` (Retry-After: ${error.retryAfter}s)` : ''}
            </div>
          )}
        </div>

        <div className="token-array-panel">
          <div className="output-panel">
            <div className="pane-subhead pane-subhead-compact">
              <div className="pane-title-group">
                <h2 className="pane-title">Output</h2>
                <InfoTip
                  label="Output"
                  text="The readable reply assembled live as each token streams in."
                />
              </div>
              {outputText.length > 0 && (
                <button
                  type="button"
                  className="tiny-action-btn"
                  onClick={() => void handleCopyOutput()}
                >
                  {copiedOutput ? 'Copied' : 'Copy'}
                </button>
              )}
            </div>
            <div ref={outputScrollRef} className="output-text-scroll" aria-live="polite">
              {outputText.length === 0 ? (
                <p className="empty-hint">No output yet.</p>
              ) : (
                <p className="output-text">{outputText}</p>
              )}
            </div>
          </div>

          <div className="pane-subhead pane-subhead-compact">
            <div className="pane-title-group">
              <h2 className="pane-title tabular">Tokens ({steps.length})</h2>
              <InfoTip
                label="Tokens"
                text="Each word or piece the model generated, numbered from 0. Click any box to jump to its step on the right."
              />
            </div>
          </div>

          <div className="token-array-scroll">
            {steps.length === 0 ? (
              <p className="empty-hint">No tokens yet.</p>
            ) : (
              <div className="token-grid" role="group" aria-label="Generated token sequence">
                {steps.map((step) => (
                  <TokenCell
                    key={step.index}
                    step={step}
                    selected={selectedStep === step.index}
                    onSelect={handleSelectFromToken}
                    registerRef={registerTokenRef}
                  />
                ))}
              </div>
            )}
          </div>

          <dl className="stats-strip tabular" aria-label="Run stats">
            <div className="stat-item">
              <dt className="stat-term">
                <span>TTFT</span>
                <InfoTip
                  label="TTFT"
                  text="Time To First Token: how long you wait for the first word. Example: ~1,500 ms cold vs ~120 ms with prefix cache."
                />
              </dt>
              <dd>{stats ? formatMs(stats.ttft_ms) : '—'}</dd>
            </div>
            <div className="stat-item">
              <dt className="stat-term">
                <span>TPOT</span>
                <InfoTip
                  label="TPOT"
                  text="Time Per Output Token: average ms spent writing each word. Example: ~28 ms per token is about 35 words/sec."
                />
              </dt>
              <dd>
                {stats && typeof stats.tpot_ms === 'number' && stats.tpot_ms > 0
                  ? formatMs(stats.tpot_ms)
                  : '—'}
              </dd>
            </div>
            <div className="stat-item">
              <dt className="stat-term">
                <span>p95 ITL</span>
                <InfoTip
                  label="p95 ITL"
                  text="95th-percentile time between tokens: catches stutters. Example: ~30 ms means steady typing with no stalls."
                />
              </dt>
              <dd>
                {stats && typeof stats.p95_itl_ms === 'number' && stats.p95_itl_ms > 0
                  ? formatMs(stats.p95_itl_ms)
                  : '—'}
              </dd>
            </div>
            <div className="stat-item">
              <dt>Decode</dt>
              <dd>{stats ? `${formatTps(stats.decode_tps)}\u00A0tok/s` : '—'}</dd>
            </div>
            <div className="stat-item">
              <dt>Cache</dt>
              <dd>
                {stats ? (
                  <span
                    className={`badge ${stats.prefix_cache_hit ? 'badge-pass' : 'badge-neutral'}`}
                  >
                    {stats.prefix_cache_hit
                      ? `HIT (${formatInt(stats.cached_prefix_tokens)})`
                      : 'MISS'}
                  </span>
                ) : (
                  '—'
                )}
              </dd>
            </div>
            <div className="stat-item">
              <dt>Peak GPU</dt>
              <dd>{stats ? `${formatTwoDecimal(stats.peak_memory_gb)}\u00A0GB` : '—'}</dd>
            </div>
            <div className="stat-item">
              <dt>Finish</dt>
              <dd>{finishLabel}</dd>
            </div>
          </dl>
        </div>
      </section>

      <section className="debugger-right" aria-label="Decode step probabilities">
        <div className="pane-subhead pane-subhead-right">
          <div className="pane-title-group">
            <h2 className="pane-title tabular">Steps ({steps.length})</h2>
            <InfoTip
              label="Steps"
              text="Shows every decode step in order: the word picked, how many ms it took, and the top 5 words the model considered."
            />
          </div>
          <label htmlFor="pg-follow-stream" className="follow-toggle">
            <input
              id="pg-follow-stream"
              type="checkbox"
              checked={followStream}
              onChange={(e) => setFollowStream(e.target.checked)}
            />
            <span>Follow</span>
          </label>
        </div>

        <div ref={stepListRef} className="step-array-scroll">
          {steps.length === 0 ? (
            <p className="empty-hint">No steps yet.</p>
          ) : (
            <div className="step-list" role="group" aria-label="Decode steps">
              {steps.map((step) => (
                <StepRow
                  key={step.index}
                  step={step}
                  selected={selectedStep === step.index}
                  onSelect={handleSelectFromStep}
                  registerRef={registerStepRef}
                />
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
