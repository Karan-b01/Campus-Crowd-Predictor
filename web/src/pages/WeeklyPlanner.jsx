import { Search } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api.js";
import BestTimesCard from "../components/BestTimesCard.jsx";
import HeroBanner from "../components/HeroBanner.jsx";
import LevelBadge from "../components/LevelBadge.jsx";

const DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

function heatColor(val, lowMax, medMax, peak) {
  if (val <= lowMax) {
    const t = Math.max(0, Math.min(1, val / Math.max(lowMax, 1)));
    return t < 0.5 ? "#edf4ee" : "#b8d0be";
  }
  if (val <= medMax) {
    return "#f1d690";
  }
  return val >= peak * 0.9 ? "#e28c70" : "#eeae94";
}

export default function WeeklyPlanner({ ctx }) {
  const [filterDays, setFilterDays] = useState([0, 1, 2, 3, 4]);
  const [startHour, setStartHour] = useState(16);
  const [endHour, setEndHour] = useState(20);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .weekly({ ...ctx, filter_days: filterDays, start_hour: startHour, end_hour: endHour })
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [
    ctx.location,
    ctx.date,
    ctx.temperature,
    ctx.semester,
    ctx.is_holiday,
    filterDays.join(","),
    startHour,
    endHour,
  ]);

  const toggleDay = (idx) => {
    setFilterDays((prev) =>
      prev.includes(idx)
        ? prev.length > 1
          ? prev.filter((d) => d !== idx)
          : prev
        : [...prev, idx].sort((a, b) => a - b)
    );
  };

  if (error) return <div className="error-box">Could not load weekly planner: {error}</div>;

  return (
    <div className="page-enter">
      <HeroBanner
        title={`Weekly planner · ${data?.label || ctx.location}`}
        subtitle="Spot the quietest day-by-hour slots or filter for your exact schedule"
        chips={[`${ctx.temperature} °F`, ctx.semester === "break" ? "Break" : "Semester"]}
        isSimulated={data?.is_simulated}
      />

      {loading && !data ? (
        <div className="skeleton" style={{ height: 340 }} />
      ) : (
        data && (
          <>
            <div className="card card-mb">
              <div className="card-header">
                <h3 className="card-title">Day-by-hour crowd heatmap</h3>
                <div className="legend-row">
                  <span className="zone-chip">
                    <span className="zone-dot" style={{ background: "#b8d0be" }} /> Low
                  </span>
                  <span className="zone-chip">
                    <span className="zone-dot" style={{ background: "#f1d690" }} /> Medium
                  </span>
                  <span className="zone-chip">
                    <span className="zone-dot" style={{ background: "#eeae94" }} /> High
                  </span>
                </div>
              </div>
              <div className="heatmap-scroll">
                <table className="heatmap-table">
                  <thead>
                    <tr>
                      <th />
                      {data.days.map((d) => (
                        <th key={d} className="heatmap-th">
                          {d}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.hours.map((h) => (
                      <tr key={h}>
                        <td className="heatmap-hour">
                          {String(h).padStart(2, "0")}:00
                        </td>
                        {data.grid[h].map((val, di) => (
                          <td
                            key={`${h}-${di}`}
                            className="heatmap-cell"
                            title={`${data.days[di]} at ${String(h).padStart(2, "0")}:00 — ~${val.toFixed(1)} people`}
                            style={{
                              background: heatColor(
                                val,
                                data.low_max,
                                data.medium_max,
                                data.typical_peak
                              ),
                            }}
                          >
                            {Math.round(val)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid-2">
              <BestTimesCard slots={data.quietest} title="Quietest operating slots" />
              <div className="card card--peach" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
                <h3 className="card-title">Busiest operating slots</h3>
                <div className="best-times-list">
                  {data.busiest.map((s) => (
                    <div key={`${s.day_short}-${s.hour}`} className="best-time-pill">
                      <span className="best-time-hour">
                        {s.day_short} · {s.time_label}
                      </span>
                      <span className="best-time-right">
                        <span className="best-time-count">~{Math.round(s.count)} ppl</span>
                        <LevelBadge level={s.level} />
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                  <Search size={18} strokeWidth={2.4} /> Custom slot finder
                </h3>
                <span style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-muted)" }}>
                  Top 5 quietest matching slots
                </span>
              </div>

              <div className="day-chips">
                {DAY_LABELS.map((lbl, idx) => (
                  <button
                    key={lbl}
                    type="button"
                    className={`day-chip ${filterDays.includes(idx) ? "day-chip--active" : ""}`}
                    onClick={() => toggleDay(idx)}
                  >
                    {lbl}
                  </button>
                ))}
                <button
                  type="button"
                  className="day-chip"
                  onClick={() => {
                    setFilterDays([0, 1, 2, 3, 4]);
                    setStartHour(16);
                    setEndHour(20);
                  }}
                >
                  Weekdays 4–8 PM
                </button>
              </div>

              <div className="grid-2" style={{ marginBottom: "0.9rem" }}>
                <div>
                  <label className="control-label" htmlFor="finder-start">
                    From hour
                  </label>
                  <select
                    id="finder-start"
                    className="control-select"
                    value={startHour}
                    onChange={(e) => setStartHour(Number(e.target.value))}
                  >
                    {Array.from({ length: 24 }, (_, h) => (
                      <option key={h} value={h}>
                        {h === 0 ? "12 AM" : h === 12 ? "12 PM" : h < 12 ? `${h} AM` : `${h - 12} PM`}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="control-label" htmlFor="finder-end">
                    To hour
                  </label>
                  <select
                    id="finder-end"
                    className="control-select"
                    value={endHour}
                    onChange={(e) => setEndHour(Number(e.target.value))}
                  >
                    {Array.from({ length: 24 }, (_, h) => (
                      <option key={h} value={h}>
                        {h === 0 ? "12 AM" : h === 12 ? "12 PM" : h < 12 ? `${h} AM` : `${h - 12} PM`}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="best-times-list" style={{ marginTop: 0 }}>
                {data.finder_results.map((s) => (
                  <div key={`${s.day}-${s.hour}`} className="best-time-pill">
                    <span className="best-time-hour">
                      {s.day} · {s.time_label}
                    </span>
                    <span className="best-time-right">
                      <span className="best-time-count">~{Math.round(s.count)} ppl</span>
                      <LevelBadge level={s.level} />
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </>
        )
      )}
    </div>
  );
}

