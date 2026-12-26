import { memo, useState } from 'react';
import summary from 'virtual:bench-summary';
import { CopyButton } from '../components/CopyButton';
import { LiveBoard } from '../components/LiveBoard';
import { NumberField } from '../components/NumberField';
import { MeasuredPanel } from '../components/MeasuredPanel';
import { RecordedRun } from '../components/RecordedRun';
import { RunsTable } from '../components/RunsTable';
import type { ServerStatus } from '../hooks/useServerStats';
import { useLoadRun } from '../hooks/useLoadRun';
import { useRecordedRun } from '../hooks/useRecordedRun';
import { useSavedRuns } from '../hooks/useSavedRuns';
import { int } from '../lib/format';
import { pickComparison } from '../lib/measured';
import type { Sample } from '../lib/history';
import type { Recording } from '../lib/recording';
import { RECORDINGS } from '../lib/recordings';
import type { LiveSnapshot } from '../lib/timeline';

const USER_CHOICES = [1, 2, 4];
const COMPARISON = pickComparison(summary);

interface LoadPageProps {
  snapshot: LiveSnapshot | null;
  status: ServerStatus;
  history: Sample[];
  sampleMs: number;
  recordings?: Recording[];
}

export const LoadPage = memo(function LoadPage({ snapshot, status, history, sampleMs, recordings = RECORDINGS }: LoadPageProps) {
  const { playing, snapshot: recordedSnapshot, play, stop } = useRecordedRun();
  const { runs, add } = useSavedRuns();
  const { progress, start, stop: stopLoad } = useLoadRun(snapshot?.stats?.batching, add);
  const [users, setUsers] = useState(2);
  const [maxTokens, setMaxTokens] = useState(128);
  const [perUser, setPerUser] = useState(3);
  const ready = status === 'ready';

  return (
    <div className="page">
      <LiveBoard
        key={playing ? `${playing.recorded_at} ${playing.label}` : 'live'}
        snapshot={playing ? recordedSnapshot : snapshot}
        history={history}
        recorded={playing}
        comparison={COMPARISON}
        onBackToLive={stop}
        liveSampleMs={sampleMs}
        memoryGb={playing ? null : snapshot?.stats?.memory_gb ?? null}
      />

      <div className="load-row">
        <div className="load-side">
          <section aria-labelledby="run-title" className="runner">
            <h2 id="run-title">Send load from this browser</h2>
            <div className="fields">
              <div className="field">
                <span className="label" id="users-label">
                  Users
                </span>
                <div className="segmented" role="radiogroup" aria-labelledby="users-label">
                  {USER_CHOICES.map((n) => (
                    <button
                      key={n}
                      type="button"
                      role="radio"
                      aria-checked={users === n}
                      className={`seg ${users === n ? 'is-active' : ''}`}
                      disabled={progress.running}
                      onClick={() => setUsers(n)}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>
              <NumberField id="ld-max" label="Max tokens per request" min={8} max={512} step={8} value={maxTokens} disabled={progress.running} onChange={setMaxTokens} />
              <NumberField id="ld-per" label="Requests per user" min={1} max={20} value={perUser} disabled={progress.running} onChange={setPerUser} />
              <div className="actions">
                {progress.running ? (
                  <button type="button" className="btn btn-danger" onClick={stopLoad}>
                    Stop
                  </button>
                ) : (
                  <button type="button" className="btn btn-primary" disabled={!ready}
                    onClick={() => void start({ users, maxTokens, requestsPerUser: perUser })}>
                    Start
                  </button>
                )}
              </div>
            </div>
            <p className="hint">
              The browser runs at most 4 users. For 8, run <code>make demo-load</code> in a terminal. <CopyButton text="make demo-load" />
            </p>
            {!ready && <p className="note-warn">The model is not ready, so load cannot start.</p>}

            {(progress.running || progress.done > 0) && (
              <p className="progress num" role="status">
                {int(progress.done)} of {int(progress.planned)} requests done, {int(progress.ok)} ok, {int(progress.rejected429)} rejected with 429, {int(progress.errors)} errors
                {progress.running ? '' : ' (finished)'}
              </p>
            )}
          </section>
          <RecordedRun recordings={recordings} disabled={playing !== null} onPlay={play} />
        </div>
        <MeasuredPanel comparison={COMPARISON} />
      </div>

      {runs.length > 0 && (
        <section aria-labelledby="res-title">
          <div className="pane-head">
            <h2 id="res-title">This browser's runs</h2>
          </div>
          <RunsTable runs={runs} comparison={COMPARISON} />
        </section>
      )}
    </div>
  );
});
