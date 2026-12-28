import { useLayoutEffect, useRef, useState } from 'react';
import type { Tick } from '../lib/axis';
import { visibleSlots } from '../lib/slots';
import type { TimelineState, Track } from '../lib/timeline';

const FALLBACK_W = 1000;
const ROW_H = 22;
const GAP = 6;
const LABEL_W = 56;
const MIN_W = 2;
const LABEL_MIN_W = 40;
const CHAR_W = 7.2;
const PAD = 6;
const TICK_HALF_W = 14;

interface LaneChartProps {
  timeline: TimelineState;
  label: string;
  from: number;
  to: number;
  // Running requests are drawn up to here. A line marks it when it is inside the chart.
  now: number;
  ticks: Tick[];
}

interface Seg {
  phase: 'prefill' | 'decode';
  x: number;
  w: number;
}

const phaseTitle = (id: string, seg: Seg, tokens: number, live: boolean) =>
  `Request ${id.slice(-6)}, ${
    seg.phase === 'prefill'
      ? 'reading the prompt'
      : live
        ? `writing, ${tokens} ${tokens === 1 ? 'token' : 'tokens'}`
        : `wrote at least ${tokens} ${tokens === 1 ? 'token' : 'tokens'} (last server sample, the final count can be a few higher)`
  }`;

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

function segments(track: Track, x: (t: number) => number, now: number, right: number): Seg[] {
  const end = track.live ? now : track.lastSeen;
  if (x(end) <= LABEL_W) return [];

  const place = (from: number, to: number): Seg => {
    const left = Math.max(LABEL_W, x(from));
    const w = Math.max(MIN_W, x(to) - left);
    return { phase: 'decode', x: Math.min(left, right - w), w };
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

const tickAnchor = (x: number, width: number) =>
  x < LABEL_W + TICK_HALF_W ? 'start' : x > width - TICK_HALF_W ? 'end' : 'middle';

export function LaneChart({ timeline, label, from, to, now, ticks }: LaneChartProps) {
  const { ref, width } = useWidth();
  const rows = visibleSlots(timeline);
  const plotW = width - LABEL_W;
  const plotH = rows * (ROW_H + GAP) - GAP;
  const x = (t: number) => LABEL_W + ((t - from) / (to - from)) * plotW;
  const rowY = (lane: number) => lane * (ROW_H + GAP);
  const drawn = timeline.tracks
    .filter((t) => t.lane < rows)
    .map((track) => ({ track, segs: segments(track, x, now, width) }));

  const nextStart = (track: Track, edge: number) =>
    Math.min(
      width,
      ...drawn
        .filter((d) => d.track.lane === track.lane && d.track.id !== track.id)
        .flatMap((d) => d.segs.map((s) => s.x))
        .filter((sx) => sx >= edge - 0.5),
    );

  return (
    <div ref={ref} className="timeline-plot">
      <svg width={width} height={plotH + 22} viewBox={`0 0 ${width} ${plotH + 22}`} role="img" aria-label={label} className="timeline-svg">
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
        {now < to && <line x1={x(now)} x2={x(now)} y1={0} y2={plotH} className="tl-now" />}
        {ticks.map((tick) => (
          <text key={tick.text} x={x(tick.t)} y={plotH + 16} textAnchor={tickAnchor(x(tick.t), width)} className="tl-tick">
            {tick.text}
          </text>
        ))}
      </svg>
    </div>
  );
}
