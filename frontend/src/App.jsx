/**
 * Root application component.
 * Manages routing between the Upload/Analyze view and History view.
 */

import { useState } from "react";
import AnalyzePage from "./pages/AnalyzePage";
import HistoryPage from "./pages/HistoryPage";
import Navbar from "./components/Navbar";
import "./index.css";

export default function App() {
  const [currentPage, setCurrentPage] = useState("analyze");
  const [selectedHistoryItem, setSelectedHistoryItem] = useState(null);

  const handleViewHistory = () => {
    setSelectedHistoryItem(null);
    setCurrentPage("history");
  };

  const handleViewDetail = (item) => {
    setSelectedHistoryItem(item);
    setCurrentPage("analyze");
  };

  return (
    <div className="app">
      <Navbar
        currentPage={currentPage}
        onNavigate={setCurrentPage}
      />
      <main className="main-content">
        {currentPage === "analyze" ? (
          <AnalyzePage
            initialResult={selectedHistoryItem}
            onViewHistory={handleViewHistory}
          />
        ) : (
          <HistoryPage
            onViewDetail={handleViewDetail}
            onNavigate={setCurrentPage}
          />
        )}
      </main>
    </div>
  );
}
