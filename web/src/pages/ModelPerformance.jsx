import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api.js";
import HeroBanner from "../components/HeroBanner.jsx";
import KpiCard from "../components/KpiCard.jsx";

function ScatterTip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const pt = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <strong>Hour {pt.hour}:00</strong>
      <div>Actual: <b>{pt.actual}</b></div>
      <div>Predicted: <b>{pt.predicted}</b></div>
    </div>
  );
}

export default function ModelPerformance({ ctx }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .performance(ctx.location)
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

  if (error) return <div className="error-box">Could not load metrics: {error}</div>;

  const maxScatter = data
    ? Math.max(
        10,
        ...data.actual_vs_predicted.flatMap((p) => [p.actual, p.predicted])
      )
    : 100;

  return (
    <div className="page-enter">
      <HeroBanner
        title={`Model performance · ${data?.label || ctx.location}`}
        subtitle="Chronological evaluation: baseline vs linear, random forest, and gradient boosting"
        chips={data ? [data.best_model, `${data.rows.toLocaleString()} rows`] : []}
        isSimulated={data?.is_simulated}
      />

      {loading && !data ? (
        <div className="skeleton" style={{ height: 280 }} />
      ) : (
        data && (
          <>
            <div className="grid-4">
              <KpiCard
                label="Final Test MAE"
                value={data.test_metrics.MAE.toFixed(2)}
                sub="people average error"
                tone="sage"
                delay={30}
              />
              <KpiCard
                label="Final Test RMSE"
                value={data.test_metrics.RMSE.toFixed(2)}
                sub="penalizes large misses"
                tone="sand"
                delay={80}
              />
              <KpiCard
                label="Final Test R²"
                value={data.test_metrics.R2.toFixed(3)}
                sub={data.is_simulated ? "simulated schedule data" : "real late-period shift"}
                tone={data.test_metrics.R2 >= 0 ? "sky" : "peach"}
                delay={130}
              />
              <KpiCard
                label="Test SMAPE"
                value={`${data.test_metrics.SMAPE.toFixed(1)}%`}
                sub="zero-safe % error"
                tone="sky"
                delay={180}
              />
            </div>

            <div className="honest-banner">
              <strong>Honest evaluation note:</strong> {data.honest_note}
            </div>

            <div className="card card-mb">
              <div className="card-header">
                <h3 className="card-title">Validation model comparison</h3>
                <span style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--ink-muted)" }}>
                  Train: {data.train_rows.toLocaleString()} &middot; Val:{" "}
                  {data.val_rows.toLocaleString()} &middot; Test:{" "}
                  {data.test_rows.toLocaleString()}
                </span>
              </div>
              <div style={{ overflowX: "auto" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Val MAE</th>
                      <th>Val RMSE</th>
                      <th>Val R²</th>
                      <th>Val SMAPE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.model_comparison.map((row) => {
                      const isBest = row.model
                        .toLowerCase()
                        .includes(data.best_model.toLowerCase().split(" ")[0]);
                      return (
                        <tr key={row.model} className={isBest ? "row-best" : ""}>
                          <td>{row.model}</td>
                          <td>{row.val_mae.toFixed(3)}</td>
                          <td>{row.val_rmse.toFixed(3)}</td>
                          <td>{row.val_r2.toFixed(3)}</td>
                          <td>{row.val_smape.toFixed(2)}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.5rem" }}>
                  Actual vs predicted (validation sample)
                </h3>
                <div style={{ width: "100%", height: 270 }}>
                  <ResponsiveContainer>
                    <ScatterChart margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" />
                      <XAxis
                        type="number"
                        dataKey="actual"
                        name="Actual"
                        domain={[0, Math.ceil(maxScatter)]}
                        stroke="#1d2b36"
                        tick={{ fill: "#5d6e7b", fontSize: 11.5, fontWeight: 600 }}
                      />
                      <YAxis
                        type="number"
                        dataKey="predicted"
                        name="Predicted"
                        domain={[0, Math.ceil(maxScatter)]}
                        stroke="#1d2b36"
                        tick={{ fill: "#5d6e7b", fontSize: 11.5, fontWeight: 600 }}
                      />
                      <Tooltip content={<ScatterTip />} />
                      <ReferenceLine
                        segment={[
                          { x: 0, y: 0 },
                          { x: Math.ceil(maxScatter), y: Math.ceil(maxScatter) },
                        ]}
                        stroke="#df6c4f"
                        strokeDasharray="5 4"
                        strokeWidth={2}
                      />
                      <Scatter
                        data={data.actual_vs_predicted}
                        fill="#1d2b36"
                        fillOpacity={0.55}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">
                  Points near the dashed coral diagonal represent accurate predictions.
                </p>
              </div>

              <div className="card">
                <h3 className="card-title" style={{ marginBottom: "0.5rem" }}>
                  Validation error (MAE) by hour
                </h3>
                <div style={{ width: "100%", height: 270 }}>
                  <ResponsiveContainer>
                    <BarChart data={data.error_by_hour}>
                      <CartesianGrid stroke="rgba(29,43,54,0.08)" vertical={false} />
                      <XAxis dataKey="hour" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11.5, fontWeight: 600 }} />
                      <YAxis stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11.5, fontWeight: 600 }} />
                      <Tooltip
                        formatter={(v) => [`${Number(v).toFixed(2)} people`, "MAE"]}
                      />
                      <Bar dataKey="mae" fill="#eeae94" stroke="#1d2b36" strokeWidth={1.6} radius={[5, 5, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="card-caption">
                  Shows which hours of the day carry the highest average prediction error.
                </p>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Feature importance</h3>
                <span style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--ink-muted)" }}>
                  {data.importance_metric}
                </span>
              </div>
              <div style={{ width: "100%", height: 270 }}>
                <ResponsiveContainer>
                  <BarChart
                    data={[...data.feature_importance].reverse()}
                    layout="vertical"
                    margin={{ left: 24, right: 20, top: 4, bottom: 4 }}
                  >
                    <CartesianGrid stroke="rgba(29,43,54,0.08)" horizontal={false} />
                    <XAxis type="number" stroke="#1d2b36" tick={{ fill: "#5d6e7b", fontSize: 11.5, fontWeight: 600 }} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      width={190}
                      stroke="#1d2b36"
                      tick={{ fill: "#1d2b36", fontSize: 11.5, fontWeight: 600 }}
                    />
                    <Tooltip
                      formatter={(v) => [Number(v).toFixed(3), "Importance"]}
                    />
                    <Bar dataKey="importance" fill="#b8d0be" stroke="#1d2b36" strokeWidth={1.6} radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        )
      )}
    </div>
  );
}

