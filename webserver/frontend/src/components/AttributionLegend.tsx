export default function AttributionLegend() {
  return (
    <div className="legend">
      <span>
        <i className="swatch favorable" /> Supports BBB+
      </span>
      <span>
        <i className="swatch unfavorable" /> Supports BBB-
      </span>
      <span>
        <i className="swatch neutral" /> Neutral / weak
      </span>
    </div>
  );
}
