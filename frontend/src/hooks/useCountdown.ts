import { useEffect, useState } from 'react';

// Counts down from `from` each time `key` changes. The start value is derived in render,
// so the first render after a new key already shows it.
export function useCountdown(from: number, key: unknown): number {
  const [state, setState] = useState({ key, left: from });
  const fresh = state.key === key;
  if (!fresh) setState({ key, left: from });
  const left = fresh ? state.left : from;
  const active = left > 0;

  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setState((s) => ({ key: s.key, left: Math.max(0, s.left - 1) })), 1000);
    return () => window.clearInterval(id);
  }, [key, active]);

  return left;
}
