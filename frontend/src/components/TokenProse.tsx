import { memo, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import type { Step } from '../hooks/useChatStream';
import { chosenOf } from '../lib/answer';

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
  const chosen = chosenOf(step);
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
      {/* Not a <button>: a line may break on both sides of one, so also in the middle of a word. */}
      <span
        role="button"
        id={`token-${step.index}`}
        className={cls}
        aria-pressed={selected}
        tabIndex={tabbable ? 0 : -1}
        onFocus={() => onFocusTok(step.index)}
        onClick={() => onSelect(step.index)}
      >
        {core}
      </span>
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
    const buttons = Array.from(box.current?.querySelectorAll<HTMLElement>('.tok') ?? []);
    const at = buttons.indexOf(e.target as HTMLElement);
    if (at < 0) return;
    const moves: Record<string, number> = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: buttons.length - 1 };
    if (e.key === 'Enter' || e.key === ' ') buttons[at].click();
    else if (e.key in moves) buttons[Math.min(buttons.length - 1, Math.max(0, moves[e.key]))].focus();
    else return;
    e.preventDefault();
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
