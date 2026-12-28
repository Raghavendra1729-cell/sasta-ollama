import { memo, useState } from 'react';
import summary from 'virtual:bench-summary';
import { CopyButton } from '../components/CopyButton';
import { LiveBoard } from '../components/LiveBoard';
import { NotReady } from '../components/NotReady';
import { NumberField } from '../components/NumberField';
import { MeasuredPanel } from '../components/MeasuredPanel';
import { RunComparison } from '../components/RunComparison';
import { RunsTable } from '../components/RunsTable';
import type { ServerStatus } from '../hooks/useServerStats';
import { useLoadRun } from '../hooks/useLoadRun';
import { useSavedRuns } from '../hooks/useSavedRuns';
import { int } from '../lib/format';
import { pickComparison } from '../lib/measured';
import type { Sample } from '../lib/history';
import { loadSentence, machineName, recordedDay } from '../lib/recording';
import { RECORDED, type RunPair } from '../lib/recordings';
import type { Snapshot } from '../lib/timeline';

const USER_CHOICES = [1, 2, 4];
const COMPARISON = pickComparison(summary);

interface LoadPageProps {
  snapshot: Snapshot | null;
  status: ServerStatus;
  history: Sample[];
  sampleMs: number;
  recorded?: RunPair | null;
}

export const LoadPage = memo(function LoadPage({ snapshot, status, history, sampleMs, recorded = RECORDED.runs }: LoadPageProps) {
  const { runs, add } = useSavedRuns();
  const { progress, start, stop: stopLoad } = useLoadRun(snapshot?.stats?.batching, add);
  const [users, setUsers] = useState(2);
  const [maxTokens, setMaxTokens] = useState(128);
  const [perUser, setPerUser] = useState(3);
  const ready = status === 'ready';

  return (
    <div className="page">
      <LiveBoard snapshot={snapshot} history={history} comparison={COMPARISON} sampleMs={sampleMs} />

      <div className="load-row">
        <section aria-labelledby="run-title" className="runner">
          <h2 id="run-title">Send load from this browser</h2>
          <div className="fields">
            <div className="field">
              <span className="label" id="users-label">
                Users
              </span>
              <div className="segmented" role="group" aria-labelledby="users-label">
                {USER_CHOICES.map((n) => (
                  <button
                    key={n}
                    type="button"
                    aria-pressed={users === n}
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
          </div>
          <div className="actions">
            <button type="button" className="btn btn-primary" disabled={!ready || progress.running}
              onClick={() => void start({ users, maxTokens, requestsPerUser: perUser })}>
              {progress.running ? 'Running' : 'Start'}
            </button>
            {progress.running && (
              <button type="button" className="btn btn-danger" onClick={stopLoad}>
                Stop
              </button>
            )}
          </div>
          <p className="hint">
            The browser runs at most 4 users. For 8, run <code>make demo-load</code> in a terminal. <CopyButton text="make demo-load" />
          </p>
          <NotReady status={status}>The model is not ready, so load cannot start.</NotReady>

          {(progress.running || progress.done > 0) && (
            <p className="progress num" role="status">
              {int(progress.done)} of {int(progress.planned)} requests done, {int(progress.ok)} ok, {int(progress.rejected429)} rejected with 429, {int(progress.errors)} errors
              {progress.running ? '' : progress.stopped ? ' (stopped)' : ' (finished)'}
            </p>
          )}
        </section>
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

      <section aria-labelledby="recorded-title">
        <div className="pane-head">
          <h2 id="recorded-title">The same users, with batching on and off</h2>
          {recorded && (
            <span className="muted">
              Recorded on {recordedDay(recorded.on)} on a {machineName(recorded.on.machine)}. {loadSentence(recorded.on.load)}
            </span>
          )}
        </div>
        {recorded ? (
          <RunComparison {...recorded} />
        ) : (
          <p className="empty">
            No recorded runs. <code>make record-demo</code> makes them, then rebuild the UI.
          </p>
        )}
      </section>
    </div>
  );
});
