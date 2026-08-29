/**
 * HeatmapView component.
 * Shows original image and Grad-CAM heatmap side by side.
 * @param {{ originalUrl: string|null, heatmapUrl: string|null }} props
 */
export default function HeatmapView({ originalUrl, heatmapUrl }) {
  if (!originalUrl && !heatmapUrl) return null;

  return (
    <div className="heatmap-section">
      <h3>Visual Explanation (Grad-CAM)</h3>
      <p className="heatmap-description">
        Red/warm regions indicate areas that most influenced the quality prediction.
      </p>
      <div className="heatmap-grid">
        {originalUrl && (
          <div className="heatmap-panel">
            <p className="heatmap-panel-label">Original Image</p>
            <img src={originalUrl} alt="Original uploaded image" className="heatmap-image" />
          </div>
        )}
        {heatmapUrl && (
          <div className="heatmap-panel">
            <p className="heatmap-panel-label">Grad-CAM Heatmap</p>
            <img src={heatmapUrl} alt="Grad-CAM attention heatmap" className="heatmap-image" />
          </div>
        )}
        {!heatmapUrl && (
          <div className="heatmap-panel heatmap-unavailable">
            <p className="heatmap-panel-label">Grad-CAM Heatmap</p>
            <div className="heatmap-placeholder">
              <span>🧠</span>
              <p>Heatmap unavailable<br/>(model not loaded)</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
