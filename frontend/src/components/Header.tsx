import React, { useRef } from 'react';
import { HealthResponse, ViewId } from '../types';
import { formatModelLabel } from '../utils';

interface HeaderProps {
  activeView: ViewId;
  onSelectView: (view: ViewId) => void;
  connected: boolean;
  health: HealthResponse | null;
  modelName: string | null;
}

const NAV_ITEMS: Array<{ id: ViewId; label: string }> = [
  { id: 'playground', label: 'Playground' },
  { id: 'tests', label: 'Tests' },
];

export const Header: React.FC<HeaderProps> = ({
  activeView,
  onSelectView,
  connected,
  health,
  modelName,
}) => {
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const shortModel = formatModelLabel(modelName ?? health?.model);

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null;
    if (e.key === 'ArrowRight') nextIndex = (index + 1) % NAV_ITEMS.length;
    else if (e.key === 'ArrowLeft') nextIndex = (index - 1 + NAV_ITEMS.length) % NAV_ITEMS.length;
    else if (e.key === 'Home') nextIndex = 0;
    else if (e.key === 'End') nextIndex = NAV_ITEMS.length - 1;

    if (nextIndex !== null) {
      e.preventDefault();
      onSelectView(NAV_ITEMS[nextIndex].id);
      tabRefs.current[nextIndex]?.focus();
    }
  };

  const handleWordmarkClick = (e: React.MouseEvent<HTMLAnchorElement>) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    onSelectView('playground');
  };

  return (
    <header className="site-header">
      <div className="site-header-inner">
        <a
          href="?view=playground"
          className="brand-link"
          onClick={handleWordmarkClick}
          translate="no"
        >
          Sasta&nbsp;Ollama
        </a>

        <nav className="header-nav" aria-label="Primary">
          <div className="nav-tablist" role="tablist" aria-label="Application views">
            {NAV_ITEMS.map((item, idx) => {
              const selected = activeView === item.id;
              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    tabRefs.current[idx] = el;
                  }}
                  id={`tab-${item.id}`}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={`panel-${item.id}`}
                  tabIndex={selected ? 0 : -1}
                  className={`nav-tab ${selected ? 'is-active' : ''}`}
                  onClick={() => onSelectView(item.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, idx)}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        </nav>

        <div className="header-right">
          <div
            className="status-indicator"
            title={
              connected
                ? `Online${shortModel ? ` — ${shortModel}` : ''}`
                : 'Backend offline on 127.0.0.1:8000'
            }
          >
            <span
              className={`status-dot ${connected ? 'is-online' : 'is-offline'}`}
              aria-hidden="true"
            />
            <span className="status-label">{connected ? 'Online' : 'Offline'}</span>
            {connected && shortModel && (
              <span className="status-model" translate="no">
                {shortModel}
              </span>
            )}
          </div>
        </div>
      </div>
    </header>
  );
};
