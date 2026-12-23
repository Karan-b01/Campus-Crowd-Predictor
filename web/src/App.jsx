import { Menu } from "lucide-react";
import { useEffect, useState } from "react";
import IntroSplash from "./components/IntroSplash.jsx";
import Sidebar from "./components/Sidebar.jsx";
import { detectHoliday } from "./holidays.js";
import About from "./pages/About.jsx";
import CampusOverview from "./pages/CampusOverview.jsx";
import Compare from "./pages/Compare.jsx";
import Insights from "./pages/Insights.jsx";
import LiveForecast from "./pages/LiveForecast.jsx";
import ModelPerformance from "./pages/ModelPerformance.jsx";
import WeeklyPlanner from "./pages/WeeklyPlanner.jsx";

const INTRO_KEY = "campuspulse_intro_seen_v2";

export default function App() {
  const [showIntro, setShowIntro] = useState(() => {
    try {
      return localStorage.getItem(INTRO_KEY) !== "1";
    } catch {
      return false;
    }
  });
  const [activePage, setActivePage] = useState("forecast");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [ctx, setCtx] = useState(() => {
    const initialDate = "2026-11-03";
    return {
      location: "gym",
      date: initialDate,
      minutes: 1050, // 5:30 PM
      temperature: 68,
      semester: "active",
      is_holiday: Boolean(detectHoliday(initialDate)),
    };
  });

  const detectedHoliday = detectHoliday(ctx.date);

  const handleChangeCtx = (patch, dateChanged = false) => {
    setCtx((prev) => {
      const next = { ...prev, ...patch };
      // When the date changes, auto-fill holiday checkbox from calendar (still editable)
      if (dateChanged && patch.date) {
        next.is_holiday = Boolean(detectHoliday(patch.date));
      }
      return next;
    });
  };

  const handleEnterApp = () => {
    try {
      localStorage.setItem(INTRO_KEY, "1");
    } catch {
      // ignore storage errors
    }
    setShowIntro(false);
  };

  const handleReplayIntro = () => {
    setShowIntro(true);
  };

  const handleInspectLocation = (locKey) => {
    setCtx((prev) => ({ ...prev, location: locKey }));
    setActivePage("forecast");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, [activePage]);

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return (
          <CampusOverview
            ctx={ctx}
            onInspectLocation={handleInspectLocation}
          />
        );
      case "forecast":
        return <LiveForecast ctx={ctx} />;
      case "weekly":
        return <WeeklyPlanner ctx={ctx} />;
      case "compare":
        return <Compare ctx={ctx} />;
      case "insights":
        return <Insights ctx={ctx} />;
      case "performance":
        return <ModelPerformance ctx={ctx} />;
      case "about":
        return <About />;
      default:
        return <LiveForecast ctx={ctx} />;
    }
  };

  return (
    <>
      {showIntro && <IntroSplash onEnter={handleEnterApp} />}

      <div className="mobile-topbar">
        <strong style={{ fontSize: "1.1rem", fontWeight: 800 }}>CampusPulse</strong>
        <button
          type="button"
          className="mobile-menu-btn"
          onClick={() => setSidebarOpen((v) => !v)}
          aria-label="Toggle menu"
        >
          <Menu size={18} /> Menu
        </button>
      </div>

      <div className="app-shell">
        <Sidebar
          activePage={activePage}
          onSelectPage={setActivePage}
          ctx={ctx}
          onChangeCtx={handleChangeCtx}
          detectedHoliday={detectedHoliday}
          onReplayIntro={handleReplayIntro}
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
        />
        <main className="main-content" key={activePage}>
          {renderPage()}
        </main>
      </div>
    </>
  );
}

