import { Lightbulb } from "lucide-react";
import { useEffect, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api.js";
import ArcGauge from "../components/ArcGauge.jsx";
import BestTimesCard from "../components/BestTimesCard.jsx";
import HeroBanner from "../components/HeroBanner.jsx";
import KpiCard from "../components/KpiCard.jsx";

function TimelineTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const pt = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <strong>{pt.time_label}</strong>
      <div>
        Forecast: <b>{Math.round(pt.count)} people</b> ({pt.level})
      </div>
      <div>
        80% range: {Math.round(pt.lower)} to {Math.round(pt.upper)}
      </div>
    </div>
  );
}

export default function LiveForecast({ ctx }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .forecast(ctx)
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
  }, [ctx.location, ctx.date, ctx.minutes, ctx.temperature, ctx.semester, ctx.is_holiday]);

  if (error) return <div className="error-box">Could not load forecast: {error}</div>;

  const levelTone =
    data?.level === "Low" ? "sage" : data?.level === "Medium" ? "sand" : "peach";

  const chartData = (data?.timeline || []).map((p) => ({
    ...p,
    band: [p.lower, p.upper],
  }));

  const selectedPt = chartData.reduce(
    (best, cur) =>
      !best || Math.abs(cur.minutes - ctx.minutes) < Math.abs(best.minutes - ctx.minutes)
        ? cur
        : best,
    null
  );

  const ticks = [0, 3, 6, 9, 12, 15, 18, 21];
  const tickFmt = (h) => {
    if (h === 0) return "12 AM";
    if (h === 12) return "12 PM";
    return h < 12 ? `${h} AM` : `${h - 12} PM`;
  };

  return (
    <div className="page-enter">
      <HeroBanner
        title={data ? `${data.headline} · ${data.label}` : "Loading forecast..."}
        subtitle={
          data
            ? `Quietest window: ${data.windows.quietest_window}`
            : "Calculating prediction..."
        }
        chips={data ? [data.date_label, `${ctx.temperature} °F`] : []}
        isSimulated={data?.is_simulated}
      />

      {loading && !data ? (
        <div className="grid-3">
          <div className="skeleton" />
          <div className="skeleton" />
          <div className="skeleton" />
        </div>
      ) : (
        data && (
          <>
            <div className="grid-3">
              <KpiCard
                label="Crowd level"
                value={data.level}
                sub={data.level_description}
                tone={levelTone}
                delay={40}
              />
              <KpiCard
                label="Predicted crowd"
                value={`${Math.round(data.count)} people`}
                sub={`${data.pct_of_peak.toFixed(1)}% of typical peak`}
                tone="sand"
                delay={100}
              />
              <KpiCard
                label="Likely range"
                value={`${Math.round(data.lower)} to ${Math.round(data.upper)}`}
                sub="80% prediction band"
                tone="sky"
                delay={160}
              />
            </div>

            <div className="card card-mb" style={{ animationDelay: "180ms" }}>
              <div className="card-header">
                <h3 className="card-title">24-hour timeline</h3>
                <div className="legend-row">
                  <span className="legend-item">
                    <span className="swatch-line" /> Forecast
                  </span>
                  <span className="legend-item">
                    <span className="swatch-band" /> 80% band
                  </span>
                  <span className="legend-item">
                    <span className="swatch-dot" /> Selected
                  </span>
                </div>
              </div>
              <div style={{ width: "100%", height: 270 }}>
                <ResponsiveContainer>
                  <ComposedChart data={chartData} margin={{ top: 10, right: 18, left: 0, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                    <XAxis
                      dataKey="hour"
                      type="number"
                      domain={[0, 23.5]}
                      ticks={ticks}
                      tickFormatter={tickFmt}
                      stroke="#1d2b36"
                      tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }}
                    />
                    <YAxis
                      stroke="#1d2b36"
                      tick={{ fill: "#5d6e7b", fontSize: 12, fontWeight: 600 }}
                    />
                    <Tooltip content={<TimelineTooltip />} />
                    <Area
                      type="monotone"
                      dataKey="band"
                      fill="rgba(193, 210, 223, 0.58)"
                      stroke="none"
                      isAnimationActive={true}
                    />
                    <Line
                      type="monotone"
                      dataKey="count"
                      stroke="#1d2b36"
                      strokeWidth={3.2}
                      dot={false}
                      isAnimationActive={true}
                    />
                    {selectedPt && (
                      <ReferenceDot
                        x={selectedPt.hour}
                        y={selectedPt.count}
                        r={7.5}
                        fill="#df6c4f"
                        stroke="#1d2b36"
                        strokeWidth={2}
                      />
                    )}
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="grid-bottom-forecast">
              <ArcGauge
                count={data.count}
                lowMax={data.low_max}
                mediumMax={data.medium_max}
                typicalPeak={data.typical_peak}
                level={data.level}
              />
              <BestTimesCard slots={data.best_times} title="Best times today" />
            </div>

            <div className="advice-banner card-mb">
              <Lightbulb size={20} strokeWidth={2.4} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>Advice:</strong> {data.advice}
              </span>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">What is driving this forecast?</h3>
                <span style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-muted)" }}>
                  Sensitivity vs baseline conditions
                </span>
              </div>
              {data.drivers.map((d) => {
                const cls =
                  d.delta > 0.5
                    ? "delta-pill--pos"
                    : d.delta < -0.5
                    ? "delta-pill--neg"
                    : "delta-pill--zero";
                const sign = d.delta > 0 ? "+" : "";
                return (
                  <div key={d.factor} className="driver-row">
                    <span style={{ fontSize: "0.9rem", fontWeight: 600 }}>{d.factor}</span>
                    <span className={`delta-pill ${cls}`}>
                      {sign}
                      {d.delta.toFixed(1)} people
                    </span>
                  </div>
                );
              })}
            </div>
          </>
        )
      )}
    </div>
  );
}

