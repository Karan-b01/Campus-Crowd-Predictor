import { ArrowRight } from "lucide-react";
import { useState } from "react";

export default function IntroSplash({ onEnter }) {
  const [leaving, setLeaving] = useState(false);

  const handleStart = () => {
    setLeaving(true);
    setTimeout(onEnter, 380);
  };

  return (
    <div
      className={`intro-overlay ${leaving ? "intro-overlay--leaving" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label="Welcome to CampusPulse"
    >
      <div className="intro-card">
        <div className="intro-eyebrow">
          <span className="intro-eyebrow-dot" aria-hidden="true" />
          Campus Crowd Prediction
        </div>
        <h1 className="intro-title">
          Skip the crowd.
          <br />
          Plan smarter.
        </h1>
        <p className="intro-subtitle">
          Check predicted occupancy for the <strong>Gym</strong> (real OpenML
          dataset), <strong>Library</strong>, and <strong>Canteen</strong>{" "}
          (clearly labeled simulations) before you walk across campus.
        </p>

        <div className="intro-preview-row">
          <div className="intro-mini-card intro-mini-card--sage">
            <div className="intro-mini-label">Real data</div>
            <div className="intro-mini-title">Gym</div>
            <div className="intro-mini-note">62,184 readings · OpenML 43752</div>
          </div>
          <div className="intro-mini-card intro-mini-card--sand">
            <div className="intro-mini-label">Simulated</div>
            <div className="intro-mini-title">Library</div>
            <div className="intro-mini-note">Study plateaus &amp; exam waves</div>
          </div>
          <div className="intro-mini-card intro-mini-card--peach">
            <div className="intro-mini-label">Simulated</div>
            <div className="intro-mini-title">Canteen</div>
            <div className="intro-mini-note">Breakfast, lunch &amp; dinner peaks</div>
          </div>
        </div>

        <div className="intro-actions">
          <button type="button" className="intro-cta" onClick={handleStart}>
            Open Dashboard <ArrowRight size={18} />
          </button>
          <span className="intro-hint">
            Shown once automatically &middot; replay anytime from the sidebar
          </span>
        </div>
      </div>
    </div>
  );
}

