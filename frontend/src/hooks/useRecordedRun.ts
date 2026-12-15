import { useCallback, useEffect, useState } from 'react';
import type { Recording } from '../lib/recording';
import type { Snapshot } from '../lib/timeline';

interface Playing {
  rec: Recording;
  snapshots: Snapshot[];
  startedAt: number;
  index: number;
}

// One Snapshot object per frame, built once per play, because useStatsTimeline advances once per new object.
// A failed poll inside the recording reuses the previous snapshot, so the board holds instead of blanking.
function buildSnapshots(rec: Recording): Snapshot[] {
  let last: Snapshot | null = null;
  return rec.frames.map((f) => {
    if (f.stats === null && last) return last;
    last = { t: f.t, stats: f.stats };
    return last;
  });
}

// Each frame is scheduled against the start time, so timer delays do not add up.
// After the last frame the player holds it until stop().
export function useRecordedRun() {
  const [state, setState] = useState<Playing | null>(null);

  const play = useCallback((rec: Recording) => {
    setState({ rec, snapshots: buildSnapshots(rec), startedAt: performance.now(), index: 0 });
  }, []);
  const stop = useCallback(() => setState(null), []);

  useEffect(() => {
    if (!state) return;
    const { index } = state;
    if (index >= state.rec.frames.length - 1) return;
    const due = state.startedAt + state.rec.frames[index + 1].t;
    const timer = setTimeout(
      () => setState((s) => (s && s.startedAt === state.startedAt ? { ...s, index: s.index + 1 } : s)),
      Math.max(0, due - performance.now())
    );
    return () => clearTimeout(timer);
  }, [state]);

  return { playing: state?.rec ?? null, snapshot: state?.snapshots[state.index] ?? null, play, stop };
}
