import { ArrowRight } from "lucide-react";
import { useEffect, useState } from "react";

const BARS = [
  { height: "34%", color: "#b8d0be", delay: "0.35s" },
  { height: "54%", color: "#c1d2df", delay: "0.5s" },
  { height: "44%", color: "#f1d690", delay: "0.65s" },
  { height: "76%", color: "#eeae94", delay: "0.8s" },
  { height: "100%", color: "#1d2b36", delay: "0.95s" },
];

export default function IntroSplash({ onEnter }) {
  const [leaving, setLeaving] = useState(false);

  const dismiss = () => {
    setLeaving((prev) => {
      if (prev) return prev;
      setTimeout(onEnter, 680);
      return true;
    });
  };

  // Auto-curtain slide after 3.7s (respects instant skip button too)
  useEffect(() => {
    const timer = setTimeout(dismiss, 3700);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      className={`gi-overlay ${leaving ? "gi-overlay--out" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label="CampusPulse intro"
    >
      <div className="gi-card">
        {/* Original stylized cloud + warm smile nod (no trademarked logo) */}
        <div className="gi-cloud-wrap" aria-hidden="true">
          <svg className="gi-cloud-svg" viewBox="0 0 120 68" fill="none">
            <path
              className="gi-cloud-shape"
              d="M28 46H92C102 46 110 38.5 110 29C110 20.5 103.5 13.5 95.2 12.4C92 5 84.5 0 76 0C68 0 61 4.4 57.5 11C54.8 9.2 51.6 8.2 48 8.2C38.6 8.2 31 15.2 30 24.3C22.2 25.4 16 31.4 16 38.6C16 42.7 21.4 46 28 46Z"
              fill="#e6eef4"
              stroke="#1d2b36"
              strokeWidth="3"
              strokeLinejoin="round"
            />
            <path
              className="gi-smile"
              d="M26 53C46 66 76 66 96 52"
              stroke="#df6c4f"
              strokeWidth="4.2"
              strokeLinecap="round"
              pathLength="100"
            />
            <path
              className="gi-smile-tip"
              d="M88 50L97 51.5L92.5 59.5"
              stroke="#df6c4f"
              strokeWidth="4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>

        {/* Staggered neo-brutalist rising crowd bars */}
        <div className="gi-bars" aria-hidden="true">
          {BARS.map((bar) => (
            <i
              key={bar.delay}
              style={{
                height: bar.height,
                background: bar.color,
                animationDelay: bar.delay,
              }}
            />
          ))}
        </div>

        <h1 className="gi-name">CampusPulse</h1>
        <div className="gi-sub">AWS VIT Vellore</div>

        <div className="gi-chips">
          <span className="gi-chip gi-chip--sage">Gym · Real Data</span>
          <span className="gi-chip gi-chip--sand">Library · Simulated</span>
          <span className="gi-chip gi-chip--peach">Canteen · Simulated</span>
        </div>

        <button type="button" className="gi-skip" onClick={dismiss}>
          Enter dashboard <ArrowRight size={15} />
        </button>
      </div>
    </div>
  );
}
