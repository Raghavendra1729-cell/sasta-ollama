import type { ReactNode } from 'react';
import { InfoTip } from '../InfoTip';
import type { Suite, CheckStatus } from '../../hooks/useLiveCheck';

const STATUS_TEXT: Partial<Record<CheckStatus, string>> = {
  running: 'Running',
  pass: 'Pass',
  fail: 'Fail',
};

export interface Check {
  label: string;
  ok: boolean;
  detail?: string;
}

interface CheckCardProps {
  suite: Suite;
  id: string;
  title: string;
  summary: string;
  tip: string;
  status: CheckStatus;
  phase?: string;
  error: string | null;
  onRun: () => void;
  params?: ReactNode;
  checks?: Check[];
  children?: ReactNode;
}

export function CheckCard({ suite, id, title, summary, tip, status, phase, error, onRun, params, checks, children }: CheckCardProps) {
  const disabled = !suite.ready || suite.busy;
  return (
    <section className={`test test-${status}`} aria-labelledby={`${id}-title`}>
      <header className="test-head">
        <div>
          <h2 id={`${id}-title`}>
            {title} <InfoTip label={title} text={tip} />
          </h2>
          <p className="muted">{summary}</p>
        </div>
        <div className="test-actions">
          {STATUS_TEXT[status] && <span className={`pill pill-${status}`}>{STATUS_TEXT[status]}</span>}
          <button type="button" className="btn" onClick={onRun} disabled={disabled}>
            {status === 'running' ? 'Running' : 'Run'}
          </button>
        </div>
      </header>

      {params && (
        <details className="settings test-params">
          <summary>Settings</summary>
          <div className="fields" role="group" aria-label={`${title} settings`}>
            {params}
          </div>
        </details>
      )}

      <div className="evidence" aria-live="polite">
        {status === 'running' && phase && <p className="muted">{phase}</p>}
        {error && <p className="run-error">{error}</p>}
        {checks && checks.length > 0 && (
          <ul className="checks">
            {checks.map((c) => (
              <li key={c.label} className={c.ok ? 'check-ok' : 'check-bad'}>
                <span className="check-mark" aria-hidden="true">
                  {c.ok ? 'ok' : 'no'}
                </span>
                <span>
                  {c.label}
                  {c.detail && <span className="muted num"> {c.detail}</span>}
                </span>
              </li>
            ))}
          </ul>
        )}
        {children}
      </div>
    </section>
  );
}

export function Field({ id, label, children }: { id: string; label: string; children: ReactNode }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {children}
    </div>
  );
}

export function Quote({ title, text }: { title: string; text: string }) {
  return (
    <figure className="quote">
      <figcaption>{title}</figcaption>
      <blockquote>{text || '(empty)'}</blockquote>
    </figure>
  );
}
