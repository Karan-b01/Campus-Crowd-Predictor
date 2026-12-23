import {
  Activity,
  BarChart3,
  CalendarRange,
  Compass,
  GitCompareArrows,
  Info,
  Lightbulb,
  RotateCcw,
} from "lucide-react";
import { formatMinutes } from "../holidays.js";

const NAV_ITEMS = [
  { key: "overview", label: "Campus Overview", icon: Compass },
  { key: "forecast", label: "Live Forecast", icon: Activity },
  { key: "weekly", label: "Weekly Planner", icon: CalendarRange },
  { key: "compare", label: "Compare", icon: GitCompareArrows },
  { key: "insights", label: "Insights", icon: Lightbulb },
  { key: "performance", label: "Model Performance", icon: BarChart3 },
  { key: "about", label: "About", icon: Info },
];

const LOCATIONS = [
  { key: "gym", label: "Gym" },
  { key: "library", label: "Library" },
  { key: "canteen", label: "Canteen" },
];

export default function Sidebar({
  activePage,
  onSelectPage,
  ctx,
  onChangeCtx,
  detectedHoliday,
  onReplayIntro,
  open,
  onClose,
}) {
  return (
    <>
      <div
        className={`sidebar-backdrop ${open ? "sidebar-backdrop--open" : ""}`}
        onClick={onClose}
      />
      <aside className={`sidebar ${open ? "sidebar--open" : ""}`}>
        <div className="sidebar-brand">
          <div>
            <h2 className="sidebar-brand-title">CampusPulse</h2>
            <p className="sidebar-brand-sub">Crowd Forecaster</p>
          </div>
          <span className="sidebar-live-dot" aria-hidden="true" />
        </div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              type="button"
              className={`nav-pill ${activePage === key ? "nav-pill--active" : ""}`}
              onClick={() => {
                onSelectPage(key);
                onClose();
              }}
            >
              <Icon size={16} strokeWidth={2.2} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <hr className="sidebar-divider" />
        <div className="controls-section-title">Global Controls</div>

        <div className="control-group">
          <div className="control-label-row">
            <span className="control-label">Location</span>
            <span className="control-readout" style={{ fontSize: "0.7rem", color: ctx.location === "gym" ? "var(--sage-ink)" : "var(--sand-ink)" }}>
              {ctx.location === "gym" ? "Real data" : "Simulated"}
            </span>
          </div>
          <div className="loc-segmented">
            {LOCATIONS.map((loc) => (
              <button
                key={loc.key}
                type="button"
                className={`loc-btn ${ctx.location === loc.key ? "loc-btn--active" : ""}`}
                onClick={() => onChangeCtx({ location: loc.key })}
              >
                {loc.label}
              </button>
            ))}
          </div>
        </div>

        <div className="control-group">
          <div className="control-label-row">
            <label className="control-label" htmlFor="ctl-date">
              Date
            </label>
          </div>
          <input
            id="ctl-date"
            type="date"
            className="control-input tabular"
            value={ctx.date}
            onChange={(e) => onChangeCtx({ date: e.target.value }, true)}
          />
        </div>

        <div className="control-group">
          <div className="control-label-row">
            <label className="control-label" htmlFor="ctl-time">
              Time
            </label>
            <span className="control-readout">{formatMinutes(ctx.minutes)}</span>
          </div>
          <input
            id="ctl-time"
            type="range"
            min={0}
            max={1430}
            step={10}
            className="control-range"
            value={ctx.minutes}
            onChange={(e) => onChangeCtx({ minutes: Number(e.target.value) })}
          />
        </div>

        <div className="control-group">
          <div className="control-label-row">
            <label className="control-label" htmlFor="ctl-temp">
              Temperature
            </label>
            <span className="control-readout">{ctx.temperature} °F</span>
          </div>
          <input
            id="ctl-temp"
            type="range"
            min={25}
            max={105}
            step={1}
            className="control-range"
            value={ctx.temperature}
            onChange={(e) => onChangeCtx({ temperature: Number(e.target.value) })}
          />
        </div>

        <div className="control-group">
          <div className="control-label-row">
            <label className="control-label" htmlFor="ctl-sem">
              Semester
            </label>
          </div>
          <select
            id="ctl-sem"
            className="control-select"
            value={ctx.semester}
            onChange={(e) => onChangeCtx({ semester: e.target.value })}
          >
            <option value="active">Active Semester</option>
            <option value="start">Semester Start</option>
            <option value="break">Academic Break</option>
          </select>
        </div>

        <div className="control-group">
          <label className="holiday-toggle">
            <span>Holiday</span>
            <input
              type="checkbox"
              checked={ctx.is_holiday}
              onChange={(e) => onChangeCtx({ is_holiday: e.target.checked })}
            />
          </label>
          {detectedHoliday && (
            <div className="holiday-note">
              Auto-detected: {detectedHoliday} (editable)
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          <button type="button" className="replay-btn" onClick={onReplayIntro}>
            <RotateCcw size={13} /> Replay intro
          </button>
        </div>
      </aside>
    </>
  );
}

