/**
 * API client tests.
 * Mocks fetch to test request construction and error handling.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { analyzeImage, fetchHistory, fetchAnalysis, checkHealth } from "../api/client";

const MOCK_ANALYSIS = {
  analysis_id: "test-uuid",
  quality_score: 82,
  quality_label: "ACCEPTABLE",
  issues: [],
  statistics: {},
  model_predictions: {},
  created_at: "2024-01-01T00:00:00",
};

function mockFetchOk(body) {
  global.fetch = vi.fn().mockResolvedValue({
    ok: true,
    json: () => Promise.resolve(body),
  });
}

function mockFetchError(status, detail) {
  global.fetch = vi.fn().mockResolvedValue({
    ok: false,
    status,
    json: () => Promise.resolve({ detail }),
  });
}

beforeEach(() => { vi.clearAllMocks(); });
afterEach(() => { vi.restoreAllMocks(); });

// ── analyzeImage ──────────────────────────────────────────────────────────────

describe("analyzeImage", () => {
  it("sends a POST request with FormData", async () => {
    mockFetchOk(MOCK_ANALYSIS);
    const file = new File(["data"], "test.png", { type: "image/png" });
    await analyzeImage(file);
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/analyze"),
      expect.objectContaining({ method: "POST" })
    );
  });

  it("returns parsed JSON on success", async () => {
    mockFetchOk(MOCK_ANALYSIS);
    const file = new File(["data"], "test.png", { type: "image/png" });
    const result = await analyzeImage(file);
    expect(result.quality_score).toBe(82);
    expect(result.quality_label).toBe("ACCEPTABLE");
  });

  it("throws with server detail on 422", async () => {
    mockFetchError(422, "Image cannot be decoded.");
    const file = new File(["bad"], "bad.jpg", { type: "image/jpeg" });
    await expect(analyzeImage(file)).rejects.toThrow("Image cannot be decoded.");
  });

  it("throws generic message on 500", async () => {
    mockFetchError(500, "Internal error");
    const file = new File(["data"], "test.png", { type: "image/png" });
    await expect(analyzeImage(file)).rejects.toThrow();
  });
});

// ── fetchHistory ──────────────────────────────────────────────────────────────

describe("fetchHistory", () => {
  const MOCK_HISTORY = {
    items: [MOCK_ANALYSIS],
    total: 1,
    page: 1,
    page_size: 20,
    total_pages: 1,
  };

  it("sends GET to /api/history with page params", async () => {
    mockFetchOk(MOCK_HISTORY);
    await fetchHistory(2, 10);
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining("page=2"),
    );
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining("page_size=10"),
    );
  });

  it("returns paginated data", async () => {
    mockFetchOk(MOCK_HISTORY);
    const result = await fetchHistory();
    expect(result.items).toHaveLength(1);
    expect(result.total).toBe(1);
  });

  it("throws on network error", async () => {
    mockFetchError(500, "server error");
    await expect(fetchHistory()).rejects.toThrow();
  });
});

// ── fetchAnalysis ─────────────────────────────────────────────────────────────

describe("fetchAnalysis", () => {
  it("fetches by analysis id", async () => {
    mockFetchOk(MOCK_ANALYSIS);
    const result = await fetchAnalysis("test-uuid");
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/history/test-uuid")
    );
    expect(result.analysis_id).toBe("test-uuid");
  });

  it("throws 'not found' on 404", async () => {
    mockFetchError(404, "not found");
    await expect(fetchAnalysis("bad-id")).rejects.toThrow("Analysis not found");
  });
});

// ── checkHealth ───────────────────────────────────────────────────────────────

describe("checkHealth", () => {
  it("calls /api/health", async () => {
    mockFetchOk({ status: "ok", rf_model_loaded: true, cnn_model_loaded: true, version: "1.0.0" });
    const result = await checkHealth();
    expect(fetch).toHaveBeenCalledWith(expect.stringContaining("/api/health"));
    expect(result.status).toBe("ok");
  });

  it("throws when health check fails", async () => {
    mockFetchError(503, "unavailable");
    await expect(checkHealth()).rejects.toThrow();
  });
});
