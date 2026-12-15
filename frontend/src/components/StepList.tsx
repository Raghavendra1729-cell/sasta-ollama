import { memo, useEffect, useRef } from 'react';
import type { Step } from '../hooks/useChatStream';
import { percent, showToken } from '../lib/format';

interface StepListProps {
  steps: Step[];
  selected: number | null;
  onSelect: (index: number) => void;
  follow: boolean;
}

const StepRow = memo(function StepRow({
  step,
  selected,
  onSelect,
}: {
  step: Step;
  selected: boolean;
  onSelect: (index: number) => void;
}) {
  return (
    <button
      type="button"
      id={`step-${step.index}`}
      className={`step ${selected ? 'is-selected' : ''}`}
      aria-pressed={selected}
      onClick={() => onSelect(step.index)}
    >
      <span className="step-head">
        <span className="step-n num">{step.index}</span>
        <span className="step-chosen" translate="no">
          {showToken(step.text)}
        </span>
        <span className="step-meta num">
          {step.index === 0 ? 'first token' : `${step.itlMs.toFixed(1)} ms`}
          {step.batchSize !== null && `, batch of ${step.batchSize}`}
        </span>
      </span>
      <span className="step-top5">
        {step.top5.length === 0 ? (
          <span className="empty">No probabilities for this step.</span>
        ) : (
          step.top5.map((c, i) => (
            <span key={i} className={`cand ${c.token === step.text ? 'is-chosen' : ''}`} title={c.token}>
              <span className="cand-token" translate="no">
                {showToken(c.token)}
              </span>
              <span className="cand-track" aria-hidden="true">
                <span className="cand-fill" style={{ width: `${Math.max(1, c.p * 100)}%` }} />
              </span>
              <span className="cand-p num">{percent(c.p)}</span>
            </span>
          ))
        )}
      </span>
    </button>
  );
});

export function StepList({ steps, selected, onSelect, follow }: StepListProps) {
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [steps.length, follow]);

  if (steps.length === 0) return null;

  return (
    <div ref={box} className="steps" role="group" aria-label="Decode steps">
      {steps.map((step) => (
        <StepRow key={step.index} step={step} selected={selected === step.index} onSelect={onSelect} />
      ))}
    </div>
  );
}
