import { useState } from 'react';
import { clamp } from '../lib/format';
import { InfoTip } from './InfoTip';

interface NumberFieldProps {
  id: string;
  label: string;
  tip?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}

export function NumberField({ id, label, tip, value, min, max, step = 1, disabled, onChange }: NumberFieldProps) {
  // While typing, the text may be half-finished (for example "0."), so it is held as a draft
  // and only the clamped number goes up. On blur the field shows the stored value again.
  const [draft, setDraft] = useState<string | null>(null);
  const whole = Number.isInteger(step);

  const edit = (raw: string) => {
    setDraft(raw);
    const parsed = parseFloat(raw);
    if (Number.isFinite(parsed)) onChange(clamp(whole ? Math.round(parsed) : parsed, min, max, value));
  };

  return (
    <div className="field">
      <label htmlFor={id}>
        {label}
        {tip && <InfoTip label={label} text={tip} />}
      </label>
      <input
        id={id}
        type="number"
        className="input num"
        min={min}
        max={max}
        step={step}
        value={draft ?? value}
        disabled={disabled}
        onChange={(e) => edit(e.target.value)}
        onBlur={() => setDraft(null)}
      />
    </div>
  );
}
