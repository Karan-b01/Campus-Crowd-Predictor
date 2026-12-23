export default function HeroBanner({
  title,
  subtitle,
  chips = [],
  isSimulated = false,
}) {
  return (
    <header className="hero-banner">
      <div>
        <h1 className="hero-title">{title}</h1>
        {subtitle && <p className="hero-subtitle">{subtitle}</p>}
      </div>
      {(chips.length > 0 || isSimulated) && (
        <div className="hero-chips">
          {isSimulated && (
            <span className="hero-chip hero-chip--sim">Simulated Data</span>
          )}
          {chips.map((chip) => (
            <span key={chip} className="hero-chip tabular">
              {chip}
            </span>
          ))}
        </div>
      )}
    </header>
  );
}

