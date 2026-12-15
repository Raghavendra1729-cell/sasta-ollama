interface SparklineProps {
  values: number[];
  slots: number;
  label: string;
  unit: string;
  minTop?: number;
  measured?: { value: number; caption: string } | null;
}

const WIDTH = 200;
const HEIGHT = 32;

export function Sparkline({ values, slots, label, unit, minTop = 1, measured = null }: SparklineProps) {
  const shown = values.slice(-Math.max(slots, 1));
  const peak = shown.length ? Math.max(...shown) : 0;
  const top = Math.max(minTop, measured?.value ?? 0, peak);
  const y = (v: number) => (HEIGHT - 2 - (v / top) * (HEIGHT - 4)).toFixed(1);
  const step = slots > 1 ? WIDTH / (slots - 1) : 0;
  const offset = Math.max(0, slots - shown.length) * step;
  const points = shown.map((v, i) => `${(offset + i * step).toFixed(1)},${y(v)}`);
  const peakText = `${peak.toFixed(peak < 10 ? 1 : 0)} ${unit}`;

  return (
    <figure className="spark">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        width={WIDTH}
        height={HEIGHT}
        role="img"
        aria-label={`${label}, last 60 seconds, peak ${peakText}`}
        className="spark-svg"
      >
        <line x1="0" y1={HEIGHT - 0.5} x2={WIDTH} y2={HEIGHT - 0.5} className="spark-base" />
        {measured && <line x1="0" y1={y(measured.value)} x2={WIDTH} y2={y(measured.value)} className="spark-measured" />}
        {points.length > 1 && <polyline className="spark-line" points={points.join(' ')} />}
      </svg>
      <figcaption className="spark-cap">
        Last 60 s, peak {peakText}
        {measured && `, ${measured.caption}`}
      </figcaption>
    </figure>
  );
}
