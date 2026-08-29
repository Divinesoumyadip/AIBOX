/**
 * IssueCard component.
 * Displays a single detected quality issue with severity badge and confidence bar.
 * @param {{ issue: { type: string, severity: string, confidence: number } }} props
 */
const ISSUE_ICONS = {
  blur: "🌫️",
  underexposure: "🌑",
  overexposure: "☀️",
  noise: "📡",
  corruption: "💥",
  visual_defect: "🔴",
};

const SEVERITY_COLORS = {
  low: "#22c55e",
  medium: "#f59e0b",
  high: "#ef4444",
};

export default function IssueCard({ issue }) {
  const icon = ISSUE_ICONS[issue.type] || "⚠️";
  const severityColor = SEVERITY_COLORS[issue.severity] || "#6b7280";
  const confidencePct = Math.round(issue.confidence * 100);

  return (
    <div className="issue-card">
      <div className="issue-header">
        <span className="issue-icon">{icon}</span>
        <span className="issue-type">{issue.type.replace("_", " ")}</span>
        <span className="issue-severity" style={{ backgroundColor: severityColor }}>
          {issue.severity}
        </span>
      </div>
      <div className="issue-confidence">
        <span className="confidence-label">Confidence</span>
        <div className="confidence-bar">
          <div
            className="confidence-fill"
            style={{ width: `${confidencePct}%`, backgroundColor: severityColor }}
          />
        </div>
        <span className="confidence-value">{confidencePct}%</span>
      </div>
    </div>
  );
}
