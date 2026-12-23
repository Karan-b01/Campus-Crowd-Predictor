import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api.js";
import HeroBanner from "../components/HeroBanner.jsx";
import LevelBadge from "../components/LevelBadge.jsx";
import { formatMinutes } from "../holidays.js";

function CompareTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const h = Number(label);
  const lbl = h === 0 ? "12 AM" : h === 12 ? "12 PM" : h < 12 ? `${h} AM` : `${h - 12} PM`;
  return (
    <div className="chart-tooltip">
      <strong>{lbl}</strong>
      {payload.map((p) => (
        <div key={p.dataKey} style={{ display: "flex", justifyContent: "space-between", gap: "1rem" }}>
          <span>{p.name}:</span>
          <b>{Math.round(p.value)} ppl</b>
        </div>
      ))}
    </div>
  );
}

export default function Compare({ ctx }) {
  const [slotA, setSlotA] = useState(480); // 8:00 AM
  const [slotB, setSlotB] = useState(ctx.minutes || 1050); // current selected time
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .compare({
        date: ctx.date,
        temperature: ctx.temperature,
        semester: ctx.semester,
        is_holiday: ctx.is_holiday,
        slot_a_minutes: slotA,
        slot_b_minutes: slotB,
      })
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
  }, [ctx.date, ctx.temperature, ctx.semester, ctx.is_holiday, slotA, slotB]);

  if (error) return <div className="error-box">Could not load comparison: {error}</div>;

  return (
    <div className="page-enter">
      <HeroBanner
        title="Compare places & times"
        subtitle="See Gym (real), Library (simulated), and Canteen (simulated) together"
        chips={data ? [data.date_label, `${ctx.temperature} °F`] : []}
      />

      {loading && !data ? (
        <div className="skeleton" style={{ height: 320 }} />
      ) : (
        data && (
          <>
            <div className="card card-mb">
              <div className="card-header">
                <h3 className="card-title">All three places across 24 hours</h3>
                <span style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--ink-muted)" }}>
                  Predicted headcount (people)
                </span>
              </div>
              <div style={{ width: "100%", height: 320 }}>
                <ResponsiveContainer>
                  <LineChart data={data.timeline} margin={{ top: 10, right: 18, left: 0, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                    <XAxis
                      dataKey="hour"
                      ticks={[0, 3, 6, 9, 12, 15, 18, 21]}
                      tickFormatter={(h) => (h === 0 ? "12 AM" : h === 12 ? "12 PM" : h < 12 ? `${h} AM` : `${h - 12} PM`)}
                      stroke="#1d2b36"
                      tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }}
                    />
                    <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }} />
                    <Tooltip content={<CompareTooltip />} />
                    <Legend wrapperStyle={{ fontSize: "0.85rem", fontWeight: 700 }} />
                    <Line
                      type="monotone"
                      dataKey="gym"
                      name="Gym (Real)"
                      stroke="#1d2b36"
                      strokeWidth={3.2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="library"
                      name="Library (Sim)"
                      stroke="#4b7b59"
                      strokeWidth={3}
                      strokeDasharray="6 4"
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="canteen"
                      name="Canteen (Sim)"
                      stroke="#df6c4f"
                      strokeWidth={3}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="grid-2">
              {[
                { label: "Time Slot A", value: slotA, onChange: setSlotA, snap: data.slot_a, tone: "card--sage" },
                { label: "Time Slot B", value: slotB, onChange: setSlotB, snap: data.slot_b, tone: "card--sand" },
              ].map(({ label, value, onChange, snap, tone }) => (
                <div key={label} className={`card ${tone}`}>
                  <div className="card-header">
                    <h3 className="card-title">{label}</h3>
                    <span className="tabular" style={{ fontWeight: 800, fontSize: "1.1rem" }}>
                      {formatMinutes(value)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1430}
                    step={30}
                    className="control-range"
                    value={value}
                    onChange={(e) => onChange(Number(e.target.value))}
                    style={{ marginBottom: "1rem" }}
                    aria-label={`Select ${label}`}
                  />

                  <div className="best-times-list" style={{ marginTop: 0 }}>
                    {snap.places.map((p) => (
                      <div key={p.key} className="best-time-pill">
                        <div>
                          <span className="best-time-hour">{p.label}</span>
                          <span style={{ marginLeft: "0.45rem", fontSize: "0.7rem", fontWeight: 700, color: "var(--ink-muted)" }}>
                            {p.is_simulated ? "Sim" : "Real"}
                          </span>
                        </div>
                        <span className="best-time-right">
                          <span className="best-time-count">
                            ~{Math.round(p.count)} ppl ({p.pct_of_peak}%)
                          </span>
                          <LevelBadge level={p.level} />
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </>
        )
      )}
    </div>
  );
}

