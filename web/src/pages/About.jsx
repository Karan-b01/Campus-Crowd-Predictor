import { useEffect, useState } from "react";
import { api } from "../api.js";
import HeroBanner from "../components/HeroBanner.jsx";

export default function About() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .about()
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  if (error) return <div className="error-box">Could not load project details: {error}</div>;

  return (
    <div className="page-enter">
      <HeroBanner
        title="About CampusPulse"
        subtitle="Problem statement, data sources, simulated disclosures, method, and limitations"
        chips={["FastAPI + React", "scikit-learn"]}
      />

      {!data ? (
        <div className="skeleton" style={{ height: 220 }} />
      ) : (
        <>
          <div className="card card-mb">
            <h3 className="card-title">The problem</h3>
            <p style={{ margin: "0.5rem 0 0", lineHeight: 1.62, fontSize: "0.96rem", color: "var(--ink-soft)" }}>
              {data.problem}
            </p>
          </div>

          <div className="grid-3">
            {data.sources.map((src) => (
              <div
                key={src.location}
                className={`card ${src.is_simulated ? "card--sand" : "card--sage"}`}
              >
                <div className="card-header">
                  <h3 className="card-title">{src.location}</h3>
                  <span
                    className={`source-tag ${src.is_simulated ? "source-tag--sim" : "source-tag--real"}`}
                  >
                    {src.type}
                  </span>
                </div>
                <p style={{ margin: 0, fontSize: "0.88rem", lineHeight: 1.55 }}>
                  {src.details}
                </p>
              </div>
            ))}
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Methodology</h3>
              <ul className="clean-list">
                {data.method.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>

            <div className="card card--peach">
              <h3 className="card-title">Honest limitations</h3>
              <ul className="clean-list">
                {data.limitations.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="advice-banner">
            <span>
              <strong>Stack note:</strong> Python ML pipelines in <code>src/</code>,
              saved scikit-learn models in <code>{data.saved_artifacts_dir}/</code>,
              served through a FastAPI backend in <code>api/main.py</code> to this
              React + Vite web interface in <code>web/</code>.
            </span>
          </div>
        </>
      )}
    </div>
  );
}

