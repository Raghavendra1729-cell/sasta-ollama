export function LaneLegend() {
  return (
    <ul className="tl-legend" aria-label="Colours">
      <li><span className="tl-swatch tl-prefill" />Reading the prompt</li>
      <li><span className="tl-swatch tl-decode" />Writing tokens</li>
    </ul>
  );
}
