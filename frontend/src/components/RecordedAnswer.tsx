import { useMemo, useState } from 'react';
import { leastCertain, toSteps, type RecordedAnswer as Answer } from '../lib/answer';
import { RequestFacts } from './RequestFacts';
import { StepDetail } from './StepDetail';
import { TokenProse } from './TokenProse';

export function RecordedAnswer({ answer }: { answer: Answer }) {
  const steps = useMemo(() => toSteps(answer), [answer]);
  const [selected, setSelected] = useState(() => leastCertain(steps));

  return (
    <div className="answer">
      <div className="answer-text">
        <p className="asked">{answer.prompt}</p>
        <TokenProse steps={steps} selected={selected} onSelect={setSelected} follow={false} />
        <RequestFacts stats={answer.stats} finish={answer.finish} running={false} />
      </div>
      <div className="step" role="group" aria-label="Tokens the model weighed" aria-live="polite">
        <StepDetail step={steps[selected]} />
      </div>
    </div>
  );
}
