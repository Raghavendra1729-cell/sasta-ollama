import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { busySlots, visibleSlots } from '../lib/slots';
import type { TimelineState, Track } from '../lib/timeline';

const FALLBACK_W = 1000;
const ROW_H = 22;
const GAP = 6;
const LABEL_W = 56;
const MIN_W = 2;
const LABEL_MIN_W = 40;
const CHAR_W = 7.2;
const PAD = 6;

interface LaneTimelineProps {
  timeline: TimelineState;
  now: number;
  windowMs: number;
  sampleMs: number;
}

interface Seg {
  phase: 'prefill' | 'decode';
  x: number;
  w: number;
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

const phaseTitle = (id: string, seg: Seg, tokens: number, live: boolean) =>
  `Request ${id.slice(-6)}, ${
    seg.phase === 'prefill'
      ? 'reading the prompt'
      : live
        ? `writing, ${tokens} ${tokens === 1 ? 'token' : 'tokens'}`
        : `wrote at least ${tokens} ${tokens === 1 ? 'token' : 'tokens'} (last server sample, the final count can be a few higher)`
  }`;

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

// One viewBox unit is one CSS pixel, so rows stay 22 px and text stays on the type scale.
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(FALLBACK_W);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => {
      const w = Math.floor(el.getBoundingClientRect().width);
      if (w > 0) setWidth(w);
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return { ref, width };
}

function segments(track: Track, now: number, windowMs: number, width: number): Seg[] {
  const plotW = width - LABEL_W;
  const x = (t: number) => LABEL_W + ((t - (now - windowMs)) / windowMs) * plotW;
  const end = track.live ? now : track.lastSeen;
  if (x(end) <= LABEL_W) return [];

  const place = (from: number, to: number): Seg => {
    const left = Math.max(LABEL_W, x(from));
    const w = Math.max(MIN_W, x(to) - left);
    return { phase: 'decode', x: Math.min(left, width - w), w };
  };
  const out: Seg[] = [];
  const decode = track.decodeSeen === null ? null : place(track.decodeSeen, end);
  if (track.decodeSeen === null) {
    out.push({ ...place(track.firstSeen, end), phase: 'prefill' });
  } else if (track.decodeSeen > track.firstSeen && decode && x(track.decodeSeen) > LABEL_W) {
    const pre = place(track.firstSeen, track.decodeSeen);
    out.push({ ...pre, phase: 'prefill', w: Math.max(0, Math.min(pre.w, decode.x - pre.x)) });
  }
  if (decode) out.push(decode);
  return out.filter((s) => s.w > 0);
}

export function LaneTimeline(props: LaneTimelineProps) {
  if (props.timeline.lanes === 0) return null;
  return <Chart {...props} />;
}

function Chart({ timeline, now, windowMs, sampleMs }: LaneTimelineProps) {
  const { ref, width } = useWidth();
  const rows = visibleSlots(timeline);
  const windowS = Math.round(windowMs / 1000);
  const summary = summarise(timeline, windowS);
  const said = useThrottled(summary, 2000);

  const [flash, setFlash] = useState(0);
  const lastRejected = useRef(timeline.rejected);
  useEffect(() => {
    if (timeline.rejected > lastRejected.current && !document.hidden) setFlash(timeline.rejected);
    lastRejected.current = timeline.rejected;
  }, [timeline.rejected]);

  const plotW = width - LABEL_W;
  const plotH = rows * (ROW_H + GAP) - GAP;
  const rowY = (lane: number) => lane * (ROW_H + GAP);
  const drawn = timeline.tracks
    .filter((t) => t.lane < rows)
    .map((track) => ({ track, segs: segments(track, now, windowMs, width) }));
  const squares = Array.from({ length: timeline.maxQueue }, (_, i) => i < timeline.waiting);

  const nextStart = (track: Track, edge: number) =>
    Math.min(
      width,
      ...drawn
        .filter((d) => d.track.lane === track.lane && d.track.id !== track.id)
        .flatMap((d) => d.segs.map((s) => s.x))
        .filter((sx) => sx >= edge - 0.5),
    );

  return (
    <div className="timeline">
      <div ref={ref} className="timeline-plot">
        <svg width={width} height={plotH + 22} viewBox={`0 0 ${width} ${plotH + 22}`} role="img" aria-label={`Batch slots over the last ${windowS} seconds`} className="timeline-svg">
          {Array.from({ length: rows }, (_, lane) => (
            <g key={lane}>
              <text x={0} y={rowY(lane) + 15} className="tl-label">{`Slot ${lane + 1}`}</text>
              <rect x={LABEL_W + 0.5} y={rowY(lane) + 0.5} width={plotW - 1} height={ROW_H - 1} rx={2} className="tl-track" />
            </g>
          ))}
          {drawn.map(({ track, segs }) => (
            <g key={track.id} data-track={track.id} data-lane={track.lane} data-live={track.live}>
              {segs.map((seg) => {
                const y = rowY(track.lane) + 2;
                const text = seg.phase === 'decode' && seg.w > LABEL_MIN_W ? `${track.generated}${track.live ? '' : '+'} tok` : null;
                const textW = text ? text.length * CHAR_W : 0;
                const edge = seg.x + seg.w;
                const inside = seg.w >= textW + 2 * PAD;
                const room = nextStart(track, edge) - 2 - (edge + 4);
                const place = !text ? null : inside ? 'in' : room >= textW ? 'out' : null;
                return (
                  <g key={seg.phase}>
                    <title>{phaseTitle(track.id, seg, track.generated, track.live)}</title>
                    <rect
                      x={seg.x}
                      y={y}
                      width={seg.w}
                      height={ROW_H - 4}
                      rx={2}
                      data-phase={seg.phase}
                      data-live={track.live}
                      className={`tl-${seg.phase} ${track.live ? '' : 'tl-done'}`}
                    />
                    {text && place && (
                      <text
                        x={place === 'in' ? edge - PAD : edge + 4}
                        y={y + 12}
                        textAnchor={place === 'in' ? 'end' : 'start'}
                        className={place === 'in' && track.live ? 'tl-count tl-count-in' : 'tl-count'}
                      >
                        {text}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          ))}
          <text x={LABEL_W} y={plotH + 16} className="tl-tick">{`${windowS} s ago`}</text>
          <text x={LABEL_W + plotW / 2} y={plotH + 16} textAnchor="middle" className="tl-tick">{`${windowS / 2} s ago`}</text>
          <text x={width} y={plotH + 16} textAnchor="end" className="tl-tick">now</text>
        </svg>
      </div>
      <p className="timeline-idle">
        {drawn.every((d) => d.segs.length === 0) && 'Waiting for requests. Start a run below or send load from a terminal.'}
      </p>

      <div className="queue">
        <span key={flash} className="queue-squares" data-flashing={flash > 0} onAnimationEnd={() => setFlash(0)}>
          {squares.map((full, i) => (
            <span key={i} className="queue-sq" data-full={full} />
          ))}
        </span>
        <span className="num">{timeline.waiting} waiting</span>
        {timeline.rejected > 0 && <span className="num queue-rejected">{timeline.rejected} turned away since you opened this page</span>}
      </div>
      <ul className="tl-legend" aria-label="Colours">
        <li><span className="tl-swatch tl-prefill" />Reading the prompt</li>
        <li><span className="tl-swatch tl-decode" />Writing tokens</li>
      </ul>
      <p className="timeline-note">{sampleNote(sampleMs)}</p>
      <p className="sr-only" aria-live="polite">{said}</p>
    </div>
  );
}
