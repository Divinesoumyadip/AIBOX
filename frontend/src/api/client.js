/**
 * API client module.
 * Handles all communication with the FastAPI backend.
 */

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

/**
 * Analyze a single image file.
 * @param {File} file - Image file to analyze
 * @returns {Promise<object>} Analysis result
 */
export async function analyzeImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/api/analyze`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Analysis failed (${response.status})`);
  }

  return response.json();
}

/**
 * Analyze multiple images in a batch.
 * @param {File[]} files - Array of image files
 * @returns {Promise<object>} Batch result
 */
export async function analyzeImageBatch(files) {
  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));

  const response = await fetch(`${API_BASE}/api/analyze/batch`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Batch analysis failed (${response.status})`);
  }

  return response.json();
}

/**
 * Fetch paginated analysis history.
 * @param {number} page - Page number (1-based)
 * @param {number} pageSize - Items per page
 * @returns {Promise<object>} History list response
 */
export async function fetchHistory(page = 1, pageSize = 20) {
  const response = await fetch(
    `${API_BASE}/api/history?page=${page}&page_size=${pageSize}`
  );

  if (!response.ok) {
    throw new Error(`Failed to fetch history (${response.status})`);
  }

  return response.json();
}

/**
 * Fetch a specific analysis by ID.
 * @param {string} analysisId - UUID of the analysis
 * @returns {Promise<object>} Analysis result
 */
export async function fetchAnalysis(analysisId) {
  const response = await fetch(`${API_BASE}/api/history/${analysisId}`);

  if (!response.ok) {
    if (response.status === 404) throw new Error("Analysis not found");
    throw new Error(`Failed to fetch analysis (${response.status})`);
  }

  return response.json();
}

/**
 * Check API health status.
 * @returns {Promise<object>} Health status
 */
export async function checkHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) throw new Error("API health check failed");
  return response.json();
}
