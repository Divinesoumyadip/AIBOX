/**
 * Navbar component. Top navigation bar.
 * @param {{ currentPage: string, onNavigate: function }} props
 */
export default function Navbar({ currentPage, onNavigate }) {
  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <span className="navbar-logo">🔬</span>
        <span className="navbar-title">ImageQC</span>
        <span className="navbar-subtitle">AI Quality Inspector</span>
      </div>
      <div className="navbar-links">
        <button
          className={`nav-link ${currentPage === "analyze" ? "nav-link--active" : ""}`}
          onClick={() => onNavigate("analyze")}
        >
          Analyze
        </button>
        <button
          className={`nav-link ${currentPage === "history" ? "nav-link--active" : ""}`}
          onClick={() => onNavigate("history")}
        >
          History
        </button>
      </div>
    </nav>
  );
}
