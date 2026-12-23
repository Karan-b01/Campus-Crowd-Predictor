import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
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

function SimpleTooltip({ active, payload, label, suffix = " people" }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <strong>{label}</strong>
      {payload.map((p) => (
        <div key={p.dataKey}>
          {p.name}: <b>{Number(p.value).toFixed(1)}{suffix}</b>
        </div>
      ))}
    </div>
  );
}

export default function Insights({ ctx }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .insights(ctx.location)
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
  }, [ctx.location]);

  if (error) return <div className="error-box">Could not load insights: {error}</div>;

  const semData = data
    ? [
        { label: "Academic Break", mean: data.eda.semester_effect.break },
        { label: "Active Semester", mean: data.eda.semester_effect.active },
      ]
    : [];

  const holData = data
    ? [
        { label: "Regular Day", mean: data.eda.holiday_effect.regular },
        { label: "Holiday", mean: data.eda.holiday_effect.holiday },
      ]
    : [];

  return (
    <div className="page-enter">
      <HeroBanner
        title={`Insights · ${data?.label || ctx.location}`}
        subtitle={
          data
            ? `Aggregated patterns across ${data.rows.toLocaleString()} observations`
            : "Loading historical trends..."
        }
        chips={data ? [data.is_simulated ? "Simulated" : "OpenML 43752"] : []}
        isSimulated={data?.is_simulated}
      />

      {loading && !data ? (
        <div className="skeleton" style={{ height: 320 }} />
      ) : (
        data && (
          <>
            <div className="card card-mb">
              <div className="card-header">
                <h3 className="card-title">Average crowd by hour (weekday vs weekend)</h3>
              </div>
              <div style={{ width: "100%", height: 270 }}>
                <ResponsiveContainer>
                  <LineChart data={data.eda.by_hour} margin={{ top: 10, right: 18, left: 0, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                    <XAxis dataKey="hour" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }} />
                    <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }} />
                    <Tooltip content={<SimpleTooltip />} />
                    <Legend wrapperStyle={{ fontSize: "0.84rem", fontWeight: 700 }} />
                    <Line type="monotone" dataKey="weekday" name="Weekday" stroke="#1d2b36" strokeWidth={3} dot={false} />
                    <Line type="monotone" dataKey="weekend" name="Weekend" stroke="#df6c4f" strokeWidth={3} strokeDasharray="5 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="card-caption">{data.explanations.hourly}</p>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.55rem" }}>Average crowd by weekday</h3>
                <div style={{ width: "100%", height: 230 }}>
                  <ResponsiveContainer>
                    <BarChart data={data.eda.by_weekday}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                      <XAxis dataKey="day" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }} />
                      <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }} />
                      <Tooltip content={<SimpleTooltip />} />
                      <Bar dataKey="mean" name="Mean" fill="#b8d0be" stroke="#1d2b36" strokeWidth={1.8} radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">{data.explanations.weekday}</p>
              </div>

              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.55rem" }}>Average crowd by month</h3>
                <div style={{ width: "100%", height: 230 }}>
                  <ResponsiveContainer>
                    <BarChart data={data.eda.by_month}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                      <XAxis dataKey="month" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11.5, fontWeight: 600 }} />
                      <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }} />
                      <Tooltip content={<SimpleTooltip />} />
                      <Bar dataKey="mean" name="Mean" fill="#c1d2df" stroke="#1d2b36" strokeWidth={1.8} radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">{data.explanations.month}</p>
              </div>
            </div>

            <div className="grid-3">
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.5rem" }}>Temperature effect</h3>
                <div style={{ width: "100%", height: 200 }}>
                  <ResponsiveContainer>
                    <BarChart data={data.eda.by_temp_band}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                      <XAxis dataKey="band" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 10.5, fontWeight: 600 }} />
                      <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11, fontWeight: 600 }} />
                      <Tooltip content={<SimpleTooltip />} />
                      <Bar dataKey="mean" name="Mean" fill="#f1d690" stroke="#1d2b36" strokeWidth={1.8} radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">{data.explanations.temperature}</p>
              </div>

              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.5rem" }}>Semester effect</h3>
                <div style={{ width: "100%", height: 200 }}>
                  <ResponsiveContainer>
                    <BarChart data={semData}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                      <XAxis dataKey="label" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11, fontWeight: 600 }} />
                      <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11, fontWeight: 600 }} />
                      <Tooltip content={<SimpleTooltip />} />
                      <Bar dataKey="mean" name="Mean" fill="#eeae94" stroke="#1d2b36" strokeWidth={1.8} radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">{data.explanations.semester}</p>
              </div>

              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.5rem" }}>Holiday effect</h3>
                <div style={{ width: "100%", height: 200 }}>
                  <ResponsiveContainer>
                    <BarChart data={holData}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                      <XAxis dataKey="label" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11, fontWeight: 600 }} />
                      <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11, fontWeight: 600 }} />
                      <Tooltip content={<SimpleTooltip />} />
                      <Bar dataKey="mean" name="Mean" fill="#b8d0be" stroke="#1d2b36" strokeWidth={1.8} radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">{data.explanations.holiday}</p>
              </div>
            </div>
          </>
        )
      )}
    </div>
  );
}

