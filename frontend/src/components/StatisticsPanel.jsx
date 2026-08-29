/**
 * StatisticsPanel component.
 * Displays CV-extracted image statistics in a readable grid.
 * @param {{ statistics: object }} props
 */
const STAT_LABELS = {
  laplacian_variance: { label: "Sharpness (Laplacian)", unit: "", hint: "Higher = sharper" },
  mean_brightness: { label: "Mean Brightness", unit: "/255", hint: "0=black, 255=white" },
  noise_residual_std: { label: "Noise Level", unit: "", hint: "Higher = more noise" },
  dynamic_range: { label: "Dynamic Range", unit: "", hint: "Contrast span" },
  mean_saturation: { label: "Color Saturation", unit: "/255", hint: "Color richness" },
  fft_high_freq_ratio: { label: "High-Freq Energy", unit: "", hint: "Texture complexity" },
  extreme_pixel_ratio: { label: "Extreme Pixels", unit: "%", hint: "Black+white pixel ratio" },
  image_width: { label: "Width", unit: "px", hint: "" },
  image_height: { label: "Height", unit: "px", hint: "" },
};

export default function StatisticsPanel({ statistics }) {
  if (!statistics || Object.keys(statistics).length === 0) return null;

  return (
    <div className="statistics-section">
      <h3>Image Statistics</h3>
      <div className="statistics-grid">
        {Object.entries(STAT_LABELS).map(([key, meta]) => {
          if (!(key in statistics)) return null;
          let value = statistics[key];
          let display = typeof value === "number" ? value.toFixed(2) : value;
          if (meta.unit === "%") display = (value * 100).toFixed(1);

          return (
            <div key={key} className="stat-item" title={meta.hint}>
              <span className="stat-label">{meta.label}</span>
              <span className="stat-value">
                {display}{meta.unit && meta.unit !== "%" ? ` ${meta.unit}` : ""}
                {meta.unit === "%" ? "%" : ""}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
