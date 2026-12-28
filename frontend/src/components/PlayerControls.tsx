import type { Player } from '../hooks/usePlayer';
import { one } from '../lib/format';

interface PlayerControlsProps {
  player: Player;
  durationMs: number;
  note: string;
}

const STEP_MS = 250;

export function PlayerControls({ player, durationMs, note }: PlayerControlsProps) {
  const seconds = one(player.at / 1000);
  return (
    <div className="player">
      <button type="button" className="btn btn-primary player-toggle" onClick={player.playing ? player.pause : player.play}>
        {player.playing ? 'Pause' : 'Play'}
      </button>
      <button type="button" className="btn" onClick={player.restart}>
        Restart
      </button>
      <input
        type="range"
        className="player-time"
        aria-label="Time in the recording"
        aria-valuetext={`${seconds} seconds`}
        min={0}
        max={Math.ceil(durationMs / STEP_MS) * STEP_MS}
        step={STEP_MS}
        value={player.at}
        onChange={(e) => player.seek(Math.min(durationMs, Number(e.target.value)))}
      />
      <span className="player-clock num">
        {seconds} s of {one(durationMs / 1000)} s
      </span>
      <span className="muted">{note}</span>
    </div>
  );
}
