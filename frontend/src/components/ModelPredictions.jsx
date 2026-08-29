/**
 * ModelPredictions component.
 * Shows RF, CNN, and Hybrid model prediction breakdown.
 * @param {{ predictions: object }} props
 */
export default function ModelPredictions({ predictions }) {
  if (!predictions) return null;

  const models = [
    { key: "rf", label: "Random Forest", icon: "🌲" },
    { key: "cnn", label: "CNN (PyTorch)", icon: "🧠" },
    { key: "hybrid", label: "Hybrid Fusion", icon: "⚡", highlight: true },
  ];

  const labelColors = {
    ACCEPTABLE: "#22c55e",
    DEGRADED: "#f59e0b",
    DEFECTIVE: "#ef4444",
  };

  return (
    <div className="model-predictions-section">
      <h3>Model Predictions Breakdown</h3>
      <div className="model-predictions-grid">
        {models.map(({ key, label, icon, highlight }) => {
          const pred = predictions[key];
          if (!pred) return null;
          const color = labelColors[pred.label] || "#6b7280";

          return (
            <div
              key={key}
              className={`model-card ${highlight ? "model-card--highlight" : ""}`}
            >
              <div className="model-card-header">
                <span className="model-icon">{icon}</span>
                <span className="model-name">{label}</span>
                {highlight && <span className="model-badge">Final</span>}
              </div>
              <div className="model-prediction" style={{ color }}>
                {pred.label}
              </div>
              <div className="model-confidence">
                {(pred.confidence * 100).toFixed(1)}% confidence
              </div>
              {pred.probabilities && (
                <div className="model-proba-bars">
                  {Object.entries(pred.probabilities).map(([lbl, prob]) => (
                    <div key={lbl} className="proba-row">
                      <span className="proba-label">{lbl.charAt(0)}</span>
                      <div className="proba-bar">
                        <div
                          className="proba-fill"
                          style={{
                            width: `${(prob * 100).toFixed(1)}%`,
                            backgroundColor: labelColors[lbl],
                          }}
                        />
                      </div>
                      <span className="proba-value">{(prob * 100).toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
              )}
              {key === "hybrid" && pred.fusion_weights && (
                <div className="fusion-weights">
                  RF: {pred.fusion_weights.rf} · CNN: {pred.fusion_weights.cnn}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
