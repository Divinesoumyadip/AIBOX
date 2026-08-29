/**
 * HistoryPage component.
 * Displays paginated list of previous image analyses.
 */

import { useState, useEffect } from "react";
import { fetchHistory } from "../api/client";
import QualityBadge from "../components/QualityBadge";
import LoadingSpinner from "../components/LoadingSpinner";

/** @param {{ onViewDetail: function, onNavigate: function }} props */
export default function HistoryPage({ onViewDetail, onNavigate }) {
  const [history, setHistory] = useState([]);
  const [pagination, setPagination] = useState({ page: 1, total_pages: 1, total: 0 });
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const [currentPage, setCurrentPage] = useState(1);

  useEffect(() => {
    loadHistory(currentPage);
  }, [currentPage]);

  const loadHistory = async (page) => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await fetchHistory(page);
      setHistory(data.items);
      setPagination({
        page: data.page,
        total_pages: data.total_pages,
        total: data.total,
      });
    } catch (err) {
      setError("Failed to load history. Please try again.");
    } finally {
      setIsLoading(false);
    }
  };

  if (isLoading) {
    return (
      <div className="history-page">
        <div className="loading-container">
          <LoadingSpinner />
          <p className="loading-text">Loading analysis history...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="history-page">
        <div className="error-banner">
          <span>⚠️ {error}</span>
          <button className="btn btn-secondary" onClick={() => loadHistory(currentPage)}>
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (history.length === 0) {
    return (
      <div className="history-page">
        <div className="page-header">
          <h1>Analysis History</h1>
        </div>
        <div className="empty-state">
          <div className="empty-icon">📋</div>
          <h3>No analyses yet</h3>
          <p>Upload and analyze an image to see results here</p>
          <button className="btn btn-primary" onClick={() => onNavigate("analyze")}>
            Analyze an Image
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="history-page">
      <div className="page-header">
        <h1>Analysis History</h1>
        <p className="page-subtitle">{pagination.total} total analyses</p>
      </div>

      <div className="history-list">
        {history.map((item) => (
          <div
            key={item.analysis_id}
            className="history-item"
            onClick={() => onViewDetail(item)}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => e.key === "Enter" && onViewDetail(item)}
          >
            <div className="history-item-left">
              <div className="history-score-circle" data-label={item.quality_label}>
                {item.quality_score}
              </div>
              <div className="history-info">
                <span className="history-filename">{item.filename}</span>
                <span className="history-date">
                  {new Date(item.created_at).toLocaleString()}
                </span>
                {item.issues && item.issues.length > 0 && (
                  <span className="history-issues">
                    {item.issues.length} issue{item.issues.length !== 1 ? "s" : ""} detected
                  </span>
                )}
              </div>
            </div>
            <div className="history-item-right">
              <QualityBadge label={item.quality_label} />
              <span className="history-arrow">→</span>
            </div>
          </div>
        ))}
      </div>

      {/* Pagination */}
      {pagination.total_pages > 1 && (
        <div className="pagination">
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
            disabled={currentPage === 1}
          >
            ← Previous
          </button>
          <span className="pagination-info">
            Page {pagination.page} of {pagination.total_pages}
          </span>
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => setCurrentPage((p) => Math.min(pagination.total_pages, p + 1))}
            disabled={currentPage === pagination.total_pages}
          >
            Next →
          </button>
        </div>
      )}
    </div>
  );
}
