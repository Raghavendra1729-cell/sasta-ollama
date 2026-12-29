import { useId, useMemo } from 'react';
import { usePlayer } from '../hooks/usePlayer';
import { secondTicks } from '../lib/axis';
import { one } from '../lib/format';
import { formatTtft } from '../lib/measured';
import { frameAt, laneStates, runNumbers, type Recording } from '../lib/recording';
import type { RunPair } from '../lib/recordings';
import { visibleSlots } from '../lib/slots';
import { LaneChart } from './LaneChart';
import { LaneLegend } from './LaneLegend';
import { PlayerControls } from './PlayerControls';
import { QueueSquares } from './QueueSquares';

// The slower run takes more than a minute, so the player runs faster than the clock and says so.
const SPEED = 4;

interface RecordedLanesProps {
  rec: Recording;
  at: number;
  durationMs: number;
}

function RecordedLanes({ rec, at, durationMs }: RecordedLanesProps) {
  const id = useId();
  const states = useMemo(() => laneStates(rec), [rec]);
  const numbers = useMemo(() => runNumbers(rec), [rec]);
  const lanes = states[frameAt(rec.frames, at)];
  const slots = visibleSlots(lanes);
  const total = rec.requests.length;
  const answered = rec.requests.filter((r) => r.done <= at).length;
  const title = `Batching ${rec.batching}`;

  return (
    <div className="run" role="group" aria-labelledby={id}>
      <div className="run-head">
        <h3 id={id}>{title}</h3>
        <span className="muted">{slots === 1 ? 'one request at a time' : `up to ${slots} requests in one batch`}</span>
        <span className="run-queue num">
          <span className="queue-squares">
            <QueueSquares waiting={lanes.waiting} maxQueue={lanes.maxQueue} />
          </span>
          {lanes.waiting} waiting
        </span>
        <span className={`run-state num ${answered === total ? 'is-done' : ''}`}>
          {answered === total ? `All ${total} answered` : `${answered} of ${total} answered`}
        </span>
      </div>
      <LaneChart timeline={lanes} label={`${title}: what the server worked on over time`} from={0} to={durationMs} now={at} ticks={secondTicks(durationMs)} />
      <dl className="run-numbers">
        <div>
          <dt>Everybody served after</dt>
          <dd className="num">{one(numbers.servedMs / 1000)} s</dd>
        </div>
        <div>
          <dt>Tokens per second, all users together</dt>
          <dd className="num">{one(numbers.tokensPerSecond)}</dd>
        </div>
        <div>
          <dt>Wait for the first token, median</dt>
          <dd className="num">{formatTtft(numbers.firstTokenMs)}</dd>
        </div>
      </dl>
    </div>
  );
}

export function RunComparison({ on, off, autoplay = false }: RunPair & { autoplay?: boolean }) {
  const durationMs = Math.max(runNumbers(on).servedMs, runNumbers(off).servedMs);
  const player = usePlayer(durationMs, SPEED, autoplay);

  return (
    <div className="comparison">
      <PlayerControls player={player} durationMs={durationMs} note={`Played ${SPEED} times faster than it ran.`} />
      <LaneLegend />
      <p className="hint">
        Sampled every {on.interval_ms / 1000} s, so start and end times are not exact. In a short gap between two answers the server was reading the next prompt.
      </p>
      <RecordedLanes rec={on} at={player.at} durationMs={durationMs} />
      <RecordedLanes rec={off} at={player.at} durationMs={durationMs} />
    </div>
  );
}
