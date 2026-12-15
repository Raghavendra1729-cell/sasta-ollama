import { LaneTimeline } from './LaneTimeline';
import { recordedDate, type Recording } from '../lib/recording';
import { Sparkline } from './Sparkline';
import { useStatsTimeline } from '../hooks/useStatsTimeline';
import { one, two } from '../lib/format';
import { HISTORY_SLOTS, type Sample } from '../lib/history';
import { measuredAtOrBelow, type MeasuredComparison } from '../lib/measured';
import { busySlots, visibleSlots } from '../lib/slots';
import type { Snapshot } from '../lib/timeline';
import { ttftLabel } from '../lib/ttft';

interface LiveBoardProps {
  snapshot: Snapshot | null;
  history: Sample[];
  recorded: Recording | null;
  comparison: MeasuredComparison | null;
  onBackToLive: () => void;
  memoryGb: number | null;
  liveSampleMs: number;
}

// Keyed by its source in LoadPage, so switching between live and a recording starts the timeline fresh.
export function LiveBoard({ snapshot, history, recorded, comparison, onBackToLive, memoryGb, liveSampleMs }: LiveBoardProps) {
  const stats = snapshot?.stats ?? null;
  const { timeline, now, windowMs, ttft } = useStatsTimeline(snapshot);
  const busy = busySlots(timeline);
  const level = !recorded && stats ? measuredAtOrBelow(comparison, busy, stats.batching) : null;
  const measured = level && stats && {
    value: level.totalTokS,
    caption: `dashed: measured, ${level.users} ${level.users === 1 ? 'user' : 'users'}, batching ${stats.batching}`,
  };
  const sampleMs = recorded?.interval_ms ?? liveSampleMs;

  return (
    <>
      {recorded && (
        <div className="recorded-label" role="status">
          <span>
            Recorded {recordedDate(recorded)}, {recorded.label}. Not live.
          </span>
          <button type="button" className="btn btn-quiet" onClick={onBackToLive}>
            Back to live
          </button>
        </div>
      )}
      {stats && (
        <header className="headline">
          <div className="headline-top">
            <div className="headline-main">
              <span className="headline-num num">{one(stats.total_tokens_per_sec)}</span>
              <span className="headline-unit">tok/s total</span>
            </div>
            {!recorded && (
              <Sparkline label="Tokens per second" unit="tok/s" values={history.map((h) => h.tps)} slots={HISTORY_SLOTS} minTop={10} measured={measured} />
            )}
          </div>
          <div className="headline-items">
            <span className="num">
              {busy} of {visibleSlots(timeline)} slots busy
            </span>
            <span className="num">{stats.waiting} waiting</span>
            <span>
              <span className="muted">First token, recent: </span>
              <span className="num">{ttft ? ttftLabel(ttft.medianLe, stats.ttft_histogram.le) : '-'}</span>
            </span>
            <span className={stats.batching === 'on' ? 'pill pill-ok' : 'pill'}>Batching {stats.batching}</span>
          </div>
          {stats.batching === 'off' && <p className="headline-note">Batching is off: one request at a time.</p>}
        </header>
      )}

      <section aria-labelledby="lanes-title">
        <div className="pane-head">
          <h2 id="lanes-title">Batch slots, last 20 seconds</h2>
          <span className="muted">Every request the server is running, from this page or anywhere else.</span>
        </div>
        {stats ? (
          <LaneTimeline timeline={timeline} now={now} windowMs={windowMs} sampleMs={sampleMs} />
        ) : (
          <p className="empty">Slots appear when the model is ready.</p>
        )}
        {memoryGb !== null && <p className="timeline-note">Server memory in use: {two(memoryGb)} GB.</p>}
      </section>
    </>
  );
}
