export default function LevelBadge({ level }) {
  const clean = (level || "Low").trim();
  const slug = clean.toLowerCase();
  return (
    <span className={`level-badge level-badge--${slug}`}>
      <span className="level-badge-dot" aria-hidden="true" />
      {clean}
    </span>
  );
}

