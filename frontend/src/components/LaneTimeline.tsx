import { useEffect, useRef, useState } from 'react';
import { busySlots, visibleSlots } from '../lib/slots';
import type { TimelineState } from '../lib/timeline';
import { LaneChart } from './LaneChart';
import { LaneLegend } from './LaneLegend';
import { QueueSquares } from './QueueSquares';

interface LaneTimelineProps {
  timeline: TimelineState;
  now: number;
  windowMs: number;
  sampleMs: number;
}

function summarise(timeline: TimelineState, windowS: number): string {
  const rows = visibleSlots(timeline);
  const busy = busySlots(timeline);
  const done = timeline.tracks.filter((t) => !t.live && t.lane < rows).length;
  return `${busy} of ${rows} slots busy, ${timeline.waiting} waiting, ${done} finished in the last ${windowS} s`;
}

const sampleNote = (ms: number) =>
  ms <= 250
    ? 'Sampled every 0.25 s, so start and end times are within a quarter second.'
    : `Sampled every ${Math.round(ms / 100) / 10} s, so start and end times are within ${ms >= 2000 ? 'a couple of seconds' : 'a second'}.`;

function useThrottled(text: string, ms: number): string {
  const [said, setSaid] = useState(text);
  const lastAt = useRef(Date.now());
  useEffect(() => {
    if (text === said) return;
    const id = setTimeout(() => {
      lastAt.current = Date.now();
      setSaid(text);
    }, Math.max(0, ms - (Date.now() - lastAt.current)));
    return () => clearTimeout(id);
  }, [text, said, ms]);
  return said;
}

export function LaneTimeline(props: LaneTimelineProps) {
  if (props.timeline.lanes === 0) return null;
  return <Live {...props} />;
}

function Live({ timeline, now, windowMs, sampleMs }: LaneTimelineProps) {
  const from = now - windowMs;
  const windowS = Math.round(windowMs / 1000);
  const said = useThrottled(summarise(timeline, windowS), 2000);
  const idle = timeline.tracks.every((t) => (t.live ? now : t.lastSeen) <= from);

  const [flash, setFlash] = useState(0);
  const lastRejected = useRef(timeline.rejected);
  useEffect(() => {
    if (timeline.rejected > lastRejected.current && !document.hidden) setFlash(timeline.rejected);
    lastRejected.current = timeline.rejected;
  }, [timeline.rejected]);

  return (
    <div className="timeline">
      <LaneChart
        timeline={timeline}
        label={`Batch slots over the last ${windowS} seconds`}
        from={from}
        to={now}
        now={now}
        ticks={[
          { t: from, text: `${windowS} s ago` },
          { t: from + windowMs / 2, text: `${windowS / 2} s ago` },
          { t: now, text: 'now' },
        ]}
      />
      <p className="timeline-idle">
        {idle ? 'Waiting for requests. Start a run below or send load from a terminal.' : sampleNote(sampleMs)}
      </p>

      <div className="queue">
        <span key={flash} className="queue-squares" data-flashing={flash > 0} onAnimationEnd={() => setFlash(0)}>
          <QueueSquares waiting={timeline.waiting} maxQueue={timeline.maxQueue} />
        </span>
        <span className="num">{timeline.waiting} waiting</span>
        {timeline.rejected > 0 && <span className="num queue-rejected">{timeline.rejected} turned away since you opened this page</span>}
      </div>
      <LaneLegend />
      <p className="sr-only" aria-live="polite">{said}</p>
    </div>
  );
}
