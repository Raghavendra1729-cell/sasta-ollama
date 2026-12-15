import { memo, useRef } from 'react';
import type { ServerStatus } from '../hooks/useServerStats';
import { modelLabel, one } from '../lib/format';

export type ViewId = 'playground' | 'load' | 'checks';

const TABS: Array<{ id: ViewId; label: string }> = [
  { id: 'playground', label: 'Playground' },
  { id: 'load', label: 'Load' },
  { id: 'checks', label: 'Checks' },
];

const STATUS_TEXT = {
  connecting: 'Connecting',
  ready: 'Ready',
  loading: 'Loading model',
  error: 'Model failed to load',
  unreachable: 'Unreachable',
  'needs-secret': 'Needs secret',
} as const;

interface HeaderProps {
  view: ViewId;
  onSelect: (view: ViewId) => void;
  status: ServerStatus;
  model: string | null;
  tokensPerSec: number | null;
  active: number | null;
  maxBatch: number | null;
}

export const Header = memo(function Header({ view, onSelect, status, model: modelId, tokensPerSec, active, maxBatch }: HeaderProps) {
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const model = modelLabel(modelId);

  const onKey = (e: React.KeyboardEvent, i: number) => {
    const move =
      e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? TABS.length - 1 : null;
    if (move === null) return;
    e.preventDefault();
    const next = (move + TABS.length) % TABS.length;
    onSelect(TABS[next].id);
    tabRefs.current[next]?.focus();
  };

  const live = status === 'ready' && tokensPerSec !== null && active !== null && maxBatch !== null;

  return (
    <header className="header">
      <div className="header-row">
        <div className="brand" translate="no">
          <span className="brand-name">Sasta Ollama</span>
          <span className="brand-model" title={modelId ?? undefined}>
            <span className={`dot dot-${status}`} aria-hidden="true" />
            <span className="brand-model-name">{model || (status === 'connecting' ? '' : 'no model')}</span>
            <span className="brand-status">{STATUS_TEXT[status]}</span>
          </span>
        </div>

        <nav className="tabs" role="tablist" aria-label="Views">
          {TABS.map((tab, i) => (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[i] = el;
              }}
              id={`tab-${tab.id}`}
              role="tab"
              type="button"
              aria-selected={view === tab.id}
              aria-controls={`panel-${tab.id}`}
              tabIndex={view === tab.id ? 0 : -1}
              className={`tab ${view === tab.id ? 'is-active' : ''}`}
              onClick={() => onSelect(tab.id)}
              onKeyDown={(e) => onKey(e, i)}
            >
              {tab.label}
            </button>
          ))}
        </nav>

        <dl className="live" aria-label="Live server numbers">
          <div>
            <dt>Tokens/s</dt>
            <dd className="num">{live ? one(tokensPerSec) : '-'}</dd>
          </div>
          <div>
            <dt>Slots</dt>
            <dd className="num">{live ? `${active}/${maxBatch}` : '-'}</dd>
          </div>
        </dl>
      </div>
    </header>
  );
});
