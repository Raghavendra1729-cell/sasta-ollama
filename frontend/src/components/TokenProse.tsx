import { memo, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import type { Step } from '../hooks/useChatStream';

interface TokenProseProps {
  steps: Step[];
  selected: number | null;
  onSelect: (index: number) => void;
  follow: boolean;
}

// A chosen token below this probability gets the dotted underline.
const LOW_CONFIDENCE = 0.5;

function isLow(step: Step): boolean {
  if (step.top5.length === 0) return false;
  const chosen = step.top5.find((c) => c.token === step.text);
  return !chosen || chosen.p < LOW_CONFIDENCE;
}

const Tok = memo(function Tok({
  step,
  selected,
  tabbable,
  onSelect,
  onFocusTok,
}: {
  step: Step;
  selected: boolean;
  tabbable: boolean;
  onSelect: (index: number) => void;
  onFocusTok: (index: number) => void;
}) {
  const [, lead, core, trail] = step.text.match(/^(\s*)([\s\S]*?)(\s*)$/)!;
  if (!core) return <>{step.text}</>;
  const cls = ['tok', selected && 'is-selected', isLow(step) && 'is-low'].filter(Boolean).join(' ');
  return (
    <>
      {lead}
      <button
        type="button"
        id={`token-${step.index}`}
        className={cls}
        aria-pressed={selected}
        tabIndex={tabbable ? 0 : -1}
        onFocus={() => onFocusTok(step.index)}
        onClick={() => onSelect(step.index)}
      >
        {core}
      </button>
      {trail}
    </>
  );
});

export function TokenProse({ steps, selected, onSelect, follow }: TokenProseProps) {
  const box = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState<number | null>(null);
  const clickable = steps.some((s) => s.top5.length > 0);
  const words = steps.filter((s) => s.text.trim() !== '');
  const stop = [active, selected].find((i) => i !== null && words.some((s) => s.index === i)) ?? words[0]?.index;

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [steps.length, follow]);

  const onKeyDown = (e: KeyboardEvent) => {
    const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End'];
    if (!keys.includes(e.key) || !box.current) return;
    const buttons = Array.from(box.current.querySelectorAll<HTMLButtonElement>('button.tok'));
    const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (at < 0) return;
    e.preventDefault();
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? buttons.length - 1 : at + (e.key === 'ArrowRight' ? 1 : -1);
    buttons[Math.min(buttons.length - 1, Math.max(0, next))].focus();
  };

  return (
    <div ref={box} className="prose" onKeyDown={onKeyDown}>
      {clickable
        ? steps.map((s) => (
            <Tok
              key={s.index}
              step={s}
              selected={selected === s.index}
              tabbable={stop === s.index}
              onSelect={onSelect}
              onFocusTok={setActive}
            />
          ))
        : steps.map((s) => s.text).join('')}
    </div>
  );
}
