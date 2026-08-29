/**
 * QualityBadge component. Small inline label badge.
 * @param {{ label: string }} props
 */
export default function QualityBadge({ label }) {
  const classMap = {
    ACCEPTABLE: "badge badge--acceptable",
    DEGRADED: "badge badge--degraded",
    DEFECTIVE: "badge badge--defective",
  };
  return <span className={classMap[label] || "badge"}>{label}</span>;
}
