/**
 * AnalyzePage component.
 * Handles image upload (drag-and-drop), analysis trigger,
 * and displays full quality assessment results.
 */

import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import QualityScore from "../components/QualityScore";
import IssueCard from "../components/IssueCard";
import HeatmapView from "../components/HeatmapView";
import StatisticsPanel from "../components/StatisticsPanel";
import ModelPredictions from "../components/ModelPredictions";
import LoadingSpinner from "../components/LoadingSpinner";
import { analyzeImage } from "../api/client";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

/** @param {{ initialResult: object|null, onViewHistory: function }} props */
export default function AnalyzePage({ initialResult, onViewHistory }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(initialResult || null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const onDrop = useCallback((acceptedFiles, rejectedFiles) => {
    if (rejectedFiles.length > 0) {
      setError("Invalid file type or size. Please upload an image under 20MB.");
      return;
    }
    if (acceptedFiles.length === 0) return;

    const file = acceptedFiles[0];
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError(null);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "image/*": [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"] },
    maxSize: 20 * 1024 * 1024,
    multiple: false,
  });

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await analyzeImage(selectedFile);
      setResult(data);
    } catch (err) {
      setError(err.message || "Analysis failed. Please try again.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const heatmapUrl = result?.heatmap_url ? `${API_BASE}${result.heatmap_url}` : null;

  return (
    <div className="analyze-page">
      <div className="page-header">
        <h1>Image Quality Analyzer</h1>
        <p className="page-subtitle">
          AI-powered defect detection using hybrid RF + CNN analysis
        </p>
      </div>

      {/* Upload Zone */}
      {!result && (
        <div
          {...getRootProps()}
          className={`dropzone ${isDragActive ? "dropzone--active" : ""} ${selectedFile ? "dropzone--has-file" : ""}`}
        >
          <input {...getInputProps()} />
          {selectedFile ? (
            <div className="dropzone-preview">
              <img src={previewUrl} alt="Selected" className="preview-image" />
              <div className="preview-info">
                <span className="preview-filename">{selectedFile.name}</span>
                <span className="preview-size">
                  {(selectedFile.size / 1024).toFixed(1)} KB
                </span>
              </div>
            </div>
          ) : (
            <div className="dropzone-placeholder">
              <div className="dropzone-icon">📁</div>
              <p className="dropzone-text">
                {isDragActive
                  ? "Drop image here..."
                  : "Drag & drop an image, or click to select"}
              </p>
              <p className="dropzone-hint">JPG, PNG, BMP, TIFF, WebP · Max 20MB</p>
            </div>
          )}
        </div>
      )}

      {/* Error state */}
      {error && (
        <div className="error-banner" role="alert">
          <span className="error-icon">⚠️</span>
          <span>{error}</span>
          <button className="error-dismiss" onClick={() => setError(null)}>✕</button>
        </div>
      )}

      {/* Action buttons */}
      {selectedFile && !result && !isLoading && (
        <div className="action-buttons">
          <button className="btn btn-primary" onClick={handleAnalyze}>
            🔍 Analyze Image
          </button>
          <button className="btn btn-secondary" onClick={handleReset}>
            ✕ Clear
          </button>
        </div>
      )}

      {/* Loading state */}
      {isLoading && (
        <div className="loading-container">
          <LoadingSpinner />
          <p className="loading-text">Running hybrid AI analysis...</p>
          <p className="loading-subtext">Extracting CV features · RF classification · CNN + Grad-CAM</p>
        </div>
      )}

      {/* Results */}
      {result && (
        <div className="results-container">
          {/* Header with reset */}
          <div className="results-header">
            <h2>Analysis Results</h2>
            <div className="results-meta">
              <span className="results-filename">{result.filename}</span>
              {result.processing_time_ms && (
                <span className="results-time">
                  {result.processing_time_ms.toFixed(0)}ms
                </span>
              )}
            </div>
            <button className="btn btn-secondary btn-sm" onClick={handleReset}>
              Analyze Another
            </button>
          </div>

          {/* Quality Score - prominently displayed */}
          <QualityScore
            score={result.quality_score}
            label={result.quality_label}
          />

          {/* Issues */}
          {result.issues && result.issues.length > 0 ? (
            <div className="issues-section">
              <h3>Detected Issues</h3>
              <div className="issues-grid">
                {result.issues.map((issue, idx) => (
                  <IssueCard key={idx} issue={issue} />
                ))}
              </div>
            </div>
          ) : (
            <div className="no-issues">
              <span className="no-issues-icon">✅</span>
              <p>No quality issues detected</p>
            </div>
          )}

          {/* Heatmap + Original side by side */}
          <HeatmapView
            originalUrl={previewUrl || (result.heatmap_url ? null : null)}
            heatmapUrl={heatmapUrl}
          />

          {/* Statistics */}
          <StatisticsPanel statistics={result.statistics} />

          {/* Model predictions breakdown */}
          <ModelPredictions predictions={result.model_predictions} />

          {/* View History link */}
          <div className="history-link">
            <button className="btn btn-ghost" onClick={onViewHistory}>
              📋 View Analysis History
            </button>
          </div>
        </div>
      )}

      {/* Empty state */}
      {!selectedFile && !result && !isLoading && (
        <div className="empty-state">
          <div className="empty-icon">🖼️</div>
          <h3>No image selected</h3>
          <p>Upload an image above to start quality analysis</p>
          <button className="btn btn-ghost" onClick={onViewHistory}>
            View previous analyses →
          </button>
        </div>
      )}
    </div>
  );
}
