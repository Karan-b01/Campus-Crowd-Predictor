import { ArrowRight, CheckCircle2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api.js";
import HeroBanner from "../components/HeroBanner.jsx";
import LevelBadge from "../components/LevelBadge.jsx";

export default function CampusOverview({ ctx, onInspectLocation }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .overview(ctx)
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
  }, [ctx.date, ctx.minutes, ctx.temperature, ctx.semester, ctx.is_holiday]);

  if (error) return <div className="error-box">Could not load overview: {error}</div>;

  return (
    <div className="page-enter">
      <HeroBanner
        title="Campus overview"
        subtitle={
          data
            ? `Live crowd snapshot across all 3 campus spots at ${data.time_label}`
            : "Loading campus snapshot..."
        }
        chips={data ? [data.date_label, `${ctx.temperature} °F`] : []}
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
            <div className="quietest-callout">
              <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
                <CheckCircle2 size={20} strokeWidth={2.4} />
                <span>
                  Quietest right now (by % of peak):{" "}
                  <strong>{data.quietest_label}</strong>
                </span>
              </div>
              <button
                type="button"
                className="action-btn action-btn--dark"
                onClick={() => onInspectLocation(data.quietest_key)}
              >
                Open {data.quietest_label} forecast <ArrowRight size={14} />
              </button>
            </div>

            <div className="grid-3">
              {data.locations.map((loc, idx) => {
                const isQuietest = loc.key === data.quietest_key;
                const levelTone =
                  loc.level === "Low"
                    ? "card--sage"
                    : loc.level === "Medium"
                    ? "card--sand"
                    : "card--peach";

                return (
                  <div
                    key={loc.key}
                    className={`card ${isQuietest ? "card--highlight" : levelTone}`}
                    style={{
                      animationDelay: `${idx * 65}ms`,
                      display: "flex",
                      flexDirection: "column",
                      justifyContent: "space-between",
                      gap: "0.9rem",
                    }}
                  >
                    <div>
                      <div className="card-header" style={{ marginBottom: "0.5rem" }}>
                        <h3 className="card-title" style={{ fontSize: "1.35rem" }}>
                          {loc.label}
                        </h3>
                        <span
                          className={`source-tag ${loc.is_simulated ? "source-tag--sim" : "source-tag--real"}`}
                        >
                          {loc.is_simulated ? "Simulated" : "Real data"}
                        </span>
                      </div>

                      <div className="kpi-value" style={{ margin: "0.25rem 0 0.45rem" }}>
                        {Math.round(loc.count)} people
                      </div>

                      <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}>
                        <LevelBadge level={loc.level} />
                        <span className="tabular" style={{ fontSize: "0.82rem", fontWeight: 700, color: "var(--ink-soft)" }}>
                          {loc.pct_of_peak}% of peak
                        </span>
                      </div>
                    </div>

                    <div
                      style={{
                        background: "rgba(255,255,255,0.88)",
                        border: "1.8px solid var(--ink)",
                        borderRadius: "12px",
                        padding: "0.65rem 0.85rem",
                        fontSize: "0.83rem",
                      }}
                    >
                      <div style={{ color: "var(--ink-muted)", fontWeight: 600 }}>
                        Best time today
                      </div>
                      <div className="tabular" style={{ fontWeight: 800, fontSize: "0.95rem", marginTop: "0.1rem" }}>
                        {loc.best_time}{" "}
                        <span style={{ fontWeight: 600, color: "var(--ink-muted)", fontSize: "0.8rem" }}>
                          (~{Math.round(loc.best_time_count)} ppl · {loc.best_time_level})
                        </span>
                      </div>
                    </div>

                    <button
                      type="button"
                      className="action-btn"
                      onClick={() => onInspectLocation(loc.key)}
                      style={{ justifyContent: "center" }}
                    >
                      View {loc.label} details <ArrowRight size={14} />
                    </button>
                  </div>
                );
              })}
            </div>

            <div className="advice-banner">
              <span>
                <strong>Tip:</strong> All percentages compare each place against its own
                typical peak (
                {data.locations
                  .map((l) => `${l.label} ~${Math.round(l.typical_peak)}`)
                  .join(", ")}
                ), so you can compare crowdedness fairly even though room capacities
                differ.
              </span>
            </div>
          </>
        )
      )}
    </div>
  );
}
