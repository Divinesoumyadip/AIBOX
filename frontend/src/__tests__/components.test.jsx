/**
 * Frontend component unit tests.
 * Uses Vitest + React Testing Library.
 */

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import QualityScore from "../components/QualityScore";
import IssueCard from "../components/IssueCard";
import QualityBadge from "../components/QualityBadge";
import HeatmapView from "../components/HeatmapView";
import StatisticsPanel from "../components/StatisticsPanel";
import ModelPredictions from "../components/ModelPredictions";
import Navbar from "../components/Navbar";
import LoadingSpinner from "../components/LoadingSpinner";

// ── QualityScore ───────────────────────────────────────────────────────────────

describe("QualityScore", () => {
  it("renders score value", () => {
    render(<QualityScore score={82} label="ACCEPTABLE" />);
    expect(screen.getByText("82")).toBeTruthy();
  });

  it("renders ACCEPTABLE label with correct text", () => {
    render(<QualityScore score={82} label="ACCEPTABLE" />);
    expect(screen.getByText(/ACCEPTABLE/)).toBeTruthy();
    expect(screen.getByText(/meets quality standards/i)).toBeTruthy();
  });

  it("renders DEGRADED label", () => {
    render(<QualityScore score={55} label="DEGRADED" />);
    expect(screen.getByText(/DEGRADED/)).toBeTruthy();
    expect(screen.getByText(/noticeable quality issues/i)).toBeTruthy();
  });

  it("renders DEFECTIVE label", () => {
    render(<QualityScore score={20} label="DEFECTIVE" />);
    expect(screen.getByText(/DEFECTIVE/)).toBeTruthy();
    expect(screen.getByText(/significant defects/i)).toBeTruthy();
  });

  it("renders score out of 100", () => {
    render(<QualityScore score={75} label="DEGRADED" />);
    expect(screen.getByText("/ 100")).toBeTruthy();
  });
});

// ── IssueCard ─────────────────────────────────────────────────────────────────

describe("IssueCard", () => {
  const blurIssue = { type: "blur", severity: "high", confidence: 0.92 };
  const noiseIssue = { type: "noise", severity: "low", confidence: 0.61 };

  it("renders issue type", () => {
    render(<IssueCard issue={blurIssue} />);
    expect(screen.getByText(/blur/i)).toBeTruthy();
  });

  it("renders severity badge", () => {
    render(<IssueCard issue={blurIssue} />);
    expect(screen.getByText("high")).toBeTruthy();
  });

  it("renders confidence percentage", () => {
    render(<IssueCard issue={blurIssue} />);
    expect(screen.getByText("92%")).toBeTruthy();
  });

  it("renders low severity correctly", () => {
    render(<IssueCard issue={noiseIssue} />);
    expect(screen.getByText("low")).toBeTruthy();
    expect(screen.getByText("61%")).toBeTruthy();
  });

  it("renders confidence label", () => {
    render(<IssueCard issue={blurIssue} />);
    expect(screen.getByText(/confidence/i)).toBeTruthy();
  });
});

// ── QualityBadge ──────────────────────────────────────────────────────────────

describe("QualityBadge", () => {
  it("renders ACCEPTABLE badge", () => {
    render(<QualityBadge label="ACCEPTABLE" />);
    expect(screen.getByText("ACCEPTABLE")).toBeTruthy();
  });

  it("renders DEGRADED badge", () => {
    render(<QualityBadge label="DEGRADED" />);
    expect(screen.getByText("DEGRADED")).toBeTruthy();
  });

  it("renders DEFECTIVE badge", () => {
    render(<QualityBadge label="DEFECTIVE" />);
    expect(screen.getByText("DEFECTIVE")).toBeTruthy();
  });

  it("applies acceptable class", () => {
    const { container } = render(<QualityBadge label="ACCEPTABLE" />);
    expect(container.firstChild.className).toContain("badge--acceptable");
  });

  it("applies defective class", () => {
    const { container } = render(<QualityBadge label="DEFECTIVE" />);
    expect(container.firstChild.className).toContain("badge--defective");
  });
});

// ── HeatmapView ───────────────────────────────────────────────────────────────

describe("HeatmapView", () => {
  it("renders nothing when both urls are null", () => {
    const { container } = render(<HeatmapView originalUrl={null} heatmapUrl={null} />);
    expect(container.firstChild).toBeNull();
  });

  it("renders original image when provided", () => {
    render(<HeatmapView originalUrl="http://test/orig.png" heatmapUrl={null} />);
    expect(screen.getByAltText(/original/i)).toBeTruthy();
  });

  it("renders heatmap image when provided", () => {
    render(<HeatmapView originalUrl="http://test/orig.png" heatmapUrl="http://test/heat.jpg" />);
    expect(screen.getByAltText(/heatmap/i)).toBeTruthy();
  });

  it("shows unavailable state when heatmap missing but original present", () => {
    render(<HeatmapView originalUrl="http://test/orig.png" heatmapUrl={null} />);
    expect(screen.getByText(/unavailable/i)).toBeTruthy();
  });

  it("renders Grad-CAM section heading", () => {
    render(<HeatmapView originalUrl="http://test/orig.png" heatmapUrl="http://test/heat.jpg" />);
    expect(screen.getAllByText(/Grad-CAM/i).length).toBeGreaterThan(0);
  });
});

// ── StatisticsPanel ───────────────────────────────────────────────────────────

describe("StatisticsPanel", () => {
  const stats = {
    laplacian_variance: 412.3,
    mean_brightness: 127.5,
    noise_residual_std: 8.2,
    dynamic_range: 200.0,
    image_width: 224,
    image_height: 224,
  };

  it("renders statistics heading", () => {
    render(<StatisticsPanel statistics={stats} />);
    expect(screen.getByText(/Image Statistics/i)).toBeTruthy();
  });

  it("renders sharpness label", () => {
    render(<StatisticsPanel statistics={stats} />);
    expect(screen.getByText(/Sharpness/i)).toBeTruthy();
  });

  it("renders brightness label", () => {
    render(<StatisticsPanel statistics={stats} />);
    expect(screen.getByText(/Mean Brightness/i)).toBeTruthy();
  });

  it("renders nothing for empty statistics", () => {
    const { container } = render(<StatisticsPanel statistics={{}} />);
    expect(container.firstChild).toBeNull();
  });

  it("renders width and height labels", () => {
    render(<StatisticsPanel statistics={stats} />);
    expect(screen.getByText("Width")).toBeTruthy();
    expect(screen.getByText("Height")).toBeTruthy();
  });
});

// ── ModelPredictions ──────────────────────────────────────────────────────────

describe("ModelPredictions", () => {
  const predictions = {
    rf: { label: "ACCEPTABLE", confidence: 0.87, probabilities: { ACCEPTABLE: 0.87, DEGRADED: 0.09, DEFECTIVE: 0.04 } },
    cnn: { label: "ACCEPTABLE", confidence: 0.91, probabilities: { ACCEPTABLE: 0.91, DEGRADED: 0.06, DEFECTIVE: 0.03 } },
    hybrid: { label: "ACCEPTABLE", confidence: 0.89, probabilities: { ACCEPTABLE: 0.89, DEGRADED: 0.07, DEFECTIVE: 0.04 }, fusion_weights: { rf: 0.45, cnn: 0.55 } },
  };

  it("renders model predictions heading", () => {
    render(<ModelPredictions predictions={predictions} />);
    expect(screen.getByText(/Model Predictions/i)).toBeTruthy();
  });

  it("renders Random Forest card", () => {
    render(<ModelPredictions predictions={predictions} />);
    expect(screen.getByText(/Random Forest/i)).toBeTruthy();
  });

  it("renders CNN card", () => {
    render(<ModelPredictions predictions={predictions} />);
    expect(screen.getByText("CNN (PyTorch)")).toBeTruthy();
  });

  it("renders Hybrid Fusion card", () => {
    render(<ModelPredictions predictions={predictions} />);
    expect(screen.getByText(/Hybrid Fusion/i)).toBeTruthy();
  });

  it("renders Final badge on hybrid", () => {
    render(<ModelPredictions predictions={predictions} />);
    expect(screen.getByText("Final")).toBeTruthy();
  });

  it("renders fusion weights", () => {
    render(<ModelPredictions predictions={predictions} />);
    expect(screen.getByText(/0.45/)).toBeTruthy();
  });

  it("returns null for missing predictions", () => {
    const { container } = render(<ModelPredictions predictions={null} />);
    expect(container.firstChild).toBeNull();
  });
});

// ── Navbar ────────────────────────────────────────────────────────────────────

describe("Navbar", () => {
  it("renders brand name", () => {
    render(<Navbar currentPage="analyze" onNavigate={() => {}} />);
    expect(screen.getByText("ImageQC")).toBeTruthy();
  });

  it("renders Analyze nav link", () => {
    render(<Navbar currentPage="analyze" onNavigate={() => {}} />);
    expect(screen.getByText("Analyze")).toBeTruthy();
  });

  it("renders History nav link", () => {
    render(<Navbar currentPage="analyze" onNavigate={() => {}} />);
    expect(screen.getByText("History")).toBeTruthy();
  });

  it("calls onNavigate when History clicked", () => {
    const onNavigate = vi.fn();
    render(<Navbar currentPage="analyze" onNavigate={onNavigate} />);
    fireEvent.click(screen.getByText("History"));
    expect(onNavigate).toHaveBeenCalledWith("history");
  });

  it("applies active class to current page", () => {
    render(<Navbar currentPage="history" onNavigate={() => {}} />);
    const historyBtn = screen.getByText("History");
    expect(historyBtn.className).toContain("nav-link--active");
  });
});

// ── LoadingSpinner ────────────────────────────────────────────────────────────

describe("LoadingSpinner", () => {
  it("renders spinner element", () => {
    render(<LoadingSpinner />);
    expect(screen.getByRole("status")).toBeTruthy();
  });

  it("has accessible aria-label", () => {
    render(<LoadingSpinner />);
    expect(screen.getByLabelText(/loading/i)).toBeTruthy();
  });
});
