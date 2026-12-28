import { useEffect, useState } from 'react';

// A tab in the background gets no animation frames. The cap makes the player wait there instead of jumping ahead.
const MAX_STEP_MS = 100;

export interface Player {
  at: number;
  playing: boolean;
  play: () => void;
  pause: () => void;
  restart: () => void;
  seek: (at: number) => void;
}

// One clock for everything that is replayed together, in recorded milliseconds. It rests at the end.
export function usePlayer(durationMs: number, speed: number, autoplay: boolean): Player {
  const [at, setAt] = useState(autoplay ? 0 : durationMs);
  const [started, setStarted] = useState(autoplay);
  const ended = at >= durationMs;
  const playing = started && !ended;

  useEffect(() => {
    if (!playing) return;
    let last: number | null = null;
    const step = (now: number) => {
      const passed = last === null ? 0 : Math.min(now - last, MAX_STEP_MS);
      last = now;
      setAt((t) => Math.min(durationMs, t + passed * speed));
      frame = requestAnimationFrame(step);
    };
    let frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing, durationMs, speed]);

  const restart = () => {
    setAt(0);
    setStarted(true);
  };
  return {
    at,
    playing,
    play: () => (ended ? restart() : setStarted(true)),
    pause: () => setStarted(false),
    restart,
    seek: (to) => {
      setStarted(false);
      setAt(to);
    },
  };
}
