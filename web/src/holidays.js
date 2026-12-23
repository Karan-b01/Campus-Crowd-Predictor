// Auto-detect common fixed & recurring US/campus holidays from an ISO date.
// Users can always override the checkbox manually in the sidebar.

function nthWeekdayOfMonth(year, month, weekday, nth) {
  const first = new Date(year, month - 1, 1);
  const diff = (weekday - first.getDay() + 7) % 7;
  return 1 + diff + (nth - 1) * 7;
}

function lastWeekdayOfMonth(year, month, weekday) {
  const last = new Date(year, month, 0);
  const diff = (last.getDay() - weekday + 7) % 7;
  return last.getDate() - diff;
}

export function detectHoliday(isoDate) {
  if (!isoDate || !/^\d{4}-\d{2}-\d{2}$/.test(isoDate)) return null;
  const [y, m, d] = isoDate.split("-").map(Number);

  // Fixed-date holidays
  const fixed = {
    "1-1": "New Year's Day",
    "7-4": "Independence Day",
    "11-11": "Veterans Day",
    "12-25": "Christmas Day",
    "12-24": "Christmas Eve",
    "12-31": "New Year's Eve",
  };
  const key = `${m}-${d}`;
  if (fixed[key]) return fixed[key];

  // Floating US holidays (Mon = 1, Thu = 4)
  if (m === 1 && d === nthWeekdayOfMonth(y, 1, 1, 3))
    return "MLK Jr. Day";
  if (m === 2 && d === nthWeekdayOfMonth(y, 2, 1, 3))
    return "Presidents' Day";
  if (m === 5 && d === lastWeekdayOfMonth(y, 5, 1))
    return "Memorial Day";
  if (m === 9 && d === nthWeekdayOfMonth(y, 9, 1, 1))
    return "Labor Day";
  if (m === 11 && d === nthWeekdayOfMonth(y, 11, 4, 4))
    return "Thanksgiving Day";

  return null;
}

export function formatMinutes(minutes) {
  const h24 = Math.floor(minutes / 60);
  const m = minutes % 60;
  const period = h24 >= 12 ? "PM" : "AM";
  const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
  return `${h12}:${String(m).padStart(2, "0")} ${period}`;
}

export function formatDateShort(isoDate) {
  if (!isoDate) return "";
  const [y, m, d] = isoDate.split("-").map(Number);
  const dt = new Date(y, m - 1, d);
  return dt.toLocaleDateString("en-US", {
    weekday: "short",
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

