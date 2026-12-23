import LevelBadge from "./LevelBadge.jsx";

export default function BestTimesCard({ slots = [], title = "Best times today" }) {
  return (
    <div
      className="card card--sage"
      style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", minHeight: 256 }}
    >
      <h3 className="card-title">{title}</h3>
      <div className="best-times-list">
        {slots.map((slot) => (
          <div key={`${slot.time_label}-${slot.day || ""}`} className="best-time-pill">
            <span className="best-time-hour">
              {slot.day_short ? `${slot.day_short} · ${slot.time_label}` : slot.time_label}
            </span>
            <span className="best-time-right">
              <span className="best-time-count">~{Math.round(slot.count)} ppl</span>
              <LevelBadge level={slot.level} />
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

