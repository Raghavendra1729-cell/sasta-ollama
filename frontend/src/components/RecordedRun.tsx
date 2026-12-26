import { useState } from 'react';
import { recordedDate, type Recording } from '../lib/recording';

interface RecordedRunProps {
  recordings: Recording[];
  disabled: boolean;
  onPlay: (rec: Recording) => void;
}

export function RecordedRun({ recordings, disabled, onPlay }: RecordedRunProps) {
  const [picked, setPicked] = useState(0);

  if (recordings.length === 0) {
    return (
      <div className="recorded">
        <h2>Recorded run</h2>
        <p className="hint">
          No recorded run yet. To make one: start the server with <code>BATCHING=off</code>, run{' '}
          <code>npm run record -- --label "batching off, 8 users"</code> in <code>frontend/</code>, then{' '}
          <code>npm run demo-load</code> in a second terminal. Rebuild the UI to include it.
        </p>
      </div>
    );
  }

  return (
    <div className="recorded">
      <h2>Recorded run</h2>
      <p className="hint">Plays a saved run ({recordings[picked].label}) in the slots above, for comparison.</p>
      <div className="recorded-row">
        {recordings.length > 1 && (
          <select aria-label="Recorded run" className="input" value={picked} onChange={(e) => setPicked(Number(e.target.value))}>
            {recordings.map((r, i) => (
              <option key={r.recorded_at + r.label} value={i}>
                {r.label}, {recordedDate(r)}
              </option>
            ))}
          </select>
        )}
        <button type="button" className="btn" disabled={disabled} onClick={() => onPlay(recordings[picked])}>
          Play recorded run
        </button>
      </div>
    </div>
  );
}
