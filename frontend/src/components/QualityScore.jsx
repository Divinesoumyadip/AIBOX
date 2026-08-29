/**
 * QualityScore component.
 * Displays the overall quality score as a large circular gauge
 * with color coding based on the quality label.
 * @param {{ score: number, label: string }} props
 */
export default function QualityScore({ score, label }) {
  const getColor = () => {
    if (label === "ACCEPTABLE") return "#22c55e";
    if (label === "DEGRADED") return "#f59e0b";
    return "#ef4444";
  };

  const color = getColor();
  const circumference = 2 * Math.PI * 54;
  const strokeDashoffset = circumference - (score / 100) * circumference;

  return (
    <div className="quality-score-card">
      <div className="score-gauge">
        <svg viewBox="0 0 120 120" className="gauge-svg">
          <circle cx="60" cy="60" r="54" fill="none" stroke="#e5e7eb" strokeWidth="10" />
          <circle
            cx="60" cy="60" r="54"
            fill="none"
            stroke={color}
            strokeWidth="10"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            strokeLinecap="round"
            transform="rotate(-90 60 60)"
            style={{ transition: "stroke-dashoffset 0.8s ease" }}
          />
          <text x="60" y="55" textAnchor="middle" className="gauge-score" fill={color}>
            {score}
          </text>
          <text x="60" y="72" textAnchor="middle" className="gauge-label-text" fill="#6b7280">
            / 100
          </text>
        </svg>
      </div>
      <div className="score-info">
        <div className="quality-label" style={{ color }}>
          {label === "ACCEPTABLE" && "✅"}
          {label === "DEGRADED" && "⚠️"}
          {label === "DEFECTIVE" && "❌"}
          {" "}{label}
        </div>
        <p className="quality-description">
          {label === "ACCEPTABLE" && "Image meets quality standards"}
          {label === "DEGRADED" && "Image has noticeable quality issues"}
          {label === "DEFECTIVE" && "Image has significant defects"}
        </p>
      </div>
    </div>
  );
}
