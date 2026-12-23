function polar(cx, cy, r, deg) {
  const rad = (deg * Math.PI) / 180;
  return [cx + r * Math.cos(rad), cy - r * Math.sin(rad)];
}

function slicePath(cx, cy, outerR, innerR, startDeg, endDeg) {
  const [ox1, oy1] = polar(cx, cy, outerR, startDeg);
  const [ox2, oy2] = polar(cx, cy, outerR, endDeg);
  const [ix2, iy2] = polar(cx, cy, innerR, endDeg);
  const [ix1, iy1] = polar(cx, cy, innerR, startDeg);
  return `M ${ox1.toFixed(2)} ${oy1.toFixed(2)} A ${outerR} ${outerR} 0 0 1 ${ox2.toFixed(2)} ${oy2.toFixed(2)} L ${ix2.toFixed(2)} ${iy2.toFixed(2)} A ${innerR} ${innerR} 0 0 0 ${ix1.toFixed(2)} ${iy1.toFixed(2)} Z`;
}

export default function ArcGauge({
  count = 0,
  lowMax = 21,
  mediumMax = 43,
  typicalPeak = 55,
  level = "Low",
}) {
  const cx = 150;
  const cy = 132;
  const outerR = 104;
  const innerR = 68;

  const maxGauge = Math.max(typicalPeak * 1.18, mediumMax * 1.48, count * 1.08, 10);
  const fLow = Math.max(0.05, Math.min(0.85, lowMax / maxGauge));
  const fMed = Math.max(fLow + 0.05, Math.min(0.95, mediumMax / maxGauge));
  const fVal = Math.max(0, Math.min(1, count / maxGauge));

  const aStart = 180;
  const aLowEnd = 180 - 180 * fLow;
  const aMedEnd = 180 - 180 * fMed;
  const aEnd = 0;
  const needleRot = -90 + 180 * fVal;

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", minHeight: 256 }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <h3 className="card-title">Relative to peak</h3>
        <span className="tabular" style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--ink-muted)" }}>
          {level}
        </span>
      </div>

      <div className="gauge-wrap">
        <svg
          className="gauge-svg"
          viewBox="0 0 300 156"
          role="img"
          aria-label={`Predicted crowd ${Math.round(count)} people relative to typical peak ${Math.round(typicalPeak)}`}
        >
          <path
            d={slicePath(cx, cy, outerR, innerR, aStart, aLowEnd)}
            fill="#b8d0be"
            stroke="#1d2b36"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
          <path
            d={slicePath(cx, cy, outerR, innerR, aLowEnd, aMedEnd)}
            fill="#f1d690"
            stroke="#1d2b36"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
          <path
            d={slicePath(cx, cy, outerR, innerR, aMedEnd, aEnd)}
            fill="#eeae94"
            stroke="#1d2b36"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
          <g className="gauge-needle" style={{ transform: `rotate(${needleRot.toFixed(2)}deg)` }}>
            <rect
              x="146.5"
              y="18"
              width="7"
              height="58"
              rx="3.5"
              fill="#1d2b36"
              stroke="#ffffff"
              strokeWidth="1.2"
            />
          </g>
          <text
            x="150"
            y="128"
            textAnchor="middle"
            style={{
              fontFamily: "var(--font)",
              fontSize: "40px",
              fontWeight: 800,
              fill: "#1d2b36",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {Math.round(count)}
          </text>
        </svg>
      </div>

      <div className="gauge-footer tabular">
        <span className="zone-chip">
          <span className="zone-dot" style={{ background: "#b8d0be" }} />
          Low &le;{Math.round(lowMax)}
        </span>
        <span className="zone-chip">
          <span className="zone-dot" style={{ background: "#f1d690" }} />
          Med &le;{Math.round(mediumMax)}
        </span>
        <span className="zone-chip">
          <span className="zone-dot" style={{ background: "#eeae94" }} />
          High &gt;{Math.round(mediumMax)}
        </span>
        <span>Peak ~{Math.round(typicalPeak)}</span>
      </div>
    </div>
  );
}

