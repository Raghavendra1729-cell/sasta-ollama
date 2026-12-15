import { useEffect, useId, useState } from 'react';

interface InfoTipProps {
  text: string;
  label: string;
}

export function InfoTip({ text, label }: InfoTipProps) {
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const id = useId();
  const open = (hovered || focused) && !dismissed;

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDismissed(true);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  const show = (set: (v: boolean) => void) => () => {
    set(true);
    setDismissed(false);
  };

  return (
    <span className="infotip" onMouseEnter={show(setHovered)} onMouseLeave={() => setHovered(false)}>
      <button
        type="button"
        className="infotip-btn"
        aria-label={`About ${label}`}
        aria-describedby={id}
        onFocus={show(setFocused)}
        onBlur={() => setFocused(false)}
        onClick={show(setFocused)}
      >
        i
      </button>
      <span id={id} className="infotip-bubble" role="tooltip" hidden={!open}>
        {text}
      </span>
    </span>
  );
}
