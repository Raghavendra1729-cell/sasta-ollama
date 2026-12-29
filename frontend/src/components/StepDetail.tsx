import type { Step } from '../hooks/useChatStream';
import { chosenOf } from '../lib/answer';
import { percent, showToken } from '../lib/format';

export function StepDetail({ step }: { step: Step }) {
  const chosen = chosenOf(step);
  return (
    <>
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
            <span key={i} className={`cand ${c === chosen ? 'is-chosen' : ''}`} title={c.token}>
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
    </>
  );
}
