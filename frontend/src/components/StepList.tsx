import { memo, useEffect, useRef } from 'react';
import type { Step } from '../hooks/useChatStream';
import { StepDetail } from './StepDetail';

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
      <StepDetail step={step} />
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
