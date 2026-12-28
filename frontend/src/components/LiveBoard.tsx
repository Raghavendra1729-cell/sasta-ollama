import { LaneTimeline } from './LaneTimeline';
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
  comparison: MeasuredComparison | null;
  sampleMs: number;
}

export function LiveBoard({ snapshot, history, comparison, sampleMs }: LiveBoardProps) {
  const stats = snapshot?.stats ?? null;
  const { timeline, now, windowMs, ttft } = useStatsTimeline(snapshot);
  const busy = busySlots(timeline);
  const level = stats ? measuredAtOrBelow(comparison, busy, stats.batching) : null;
  const measured = level && stats && {
    value: level.totalTokS,
    caption: `dashed: measured, ${level.users} ${level.users === 1 ? 'user' : 'users'}, batching ${stats.batching}`,
  };

  return (
    <>
      {stats && (
        <header className="headline">
          <div className="headline-top">
            <div className="headline-main">
              <span className="headline-num num">{one(stats.total_tokens_per_sec)}</span>
              <span className="headline-unit">tok/s total</span>
            </div>
            <Sparkline label="Tokens per second" unit="tok/s" values={history.map((h) => h.tps)} slots={HISTORY_SLOTS} minTop={10} measured={measured} />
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
            <span className="num">{two(stats.memory_gb)} GB memory</span>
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
      </section>
    </>
  );
}
