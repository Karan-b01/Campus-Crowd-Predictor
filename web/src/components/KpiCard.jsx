export default function KpiCard({
  label,
  value,
  sub,
  tone = "sand",
  delay = 0,
}) {
  return (
    <div
      className={`kpi-card card--${tone}`}
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

