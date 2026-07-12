import { useEffect, useState } from "react";
import BatchScreening from "./pages/BatchScreening";
import Documentation from "./pages/Documentation";
import Examples from "./pages/Examples";
import Home from "./pages/Home";
import Optimization from "./pages/Optimization";
import SinglePrediction from "./pages/SinglePrediction";

type Page = "home" | "single" | "batch" | "optimization" | "examples" | "docs";

const navItems: Array<{ id: Page; label: string }> = [
  { id: "home", label: "Home" },
  { id: "single", label: "Predict" },
  { id: "batch", label: "Batch Screening" },
  { id: "optimization", label: "Optimization" },
  { id: "examples", label: "Download" },
  { id: "docs", label: "Documentation" }
];

const pageTitles: Record<Page, string> = {
  home: "Home",
  single: "Predict",
  batch: "Batch Screening",
  optimization: "Optimization",
  examples: "Data Download",
  docs: "Documentation"
};

export default function App() {
  const [page, setPage] = useState<Page>("home");

  useEffect(() => {
    document.title = pageTitles[page];
  }, [page]);

  const pageNode =
    page === "single" ? (
      <SinglePrediction />
    ) : page === "batch" ? (
      <BatchScreening />
    ) : page === "optimization" ? (
      <Optimization />
    ) : page === "examples" ? (
      <Examples />
    ) : page === "docs" ? (
      <Documentation />
    ) : (
      <Home setPage={setPage} />
    );

  return (
    <div className="site-frame">
      <header className="site-header">
        <div className="nav-inner">
          <button className="brand-button" onClick={() => setPage("home")} aria-label="Go to home">
            <span className="brand-mark">M</span>
            <span className="brand-text">
              M4BBB<span>Web Server</span>
            </span>
          </button>
          <nav className="top-nav" aria-label="Main navigation">
            {navItems.map((item) => (
              <button className={page === item.id ? "active" : ""} key={item.id} onClick={() => setPage(item.id)}>
                {item.label}
              </button>
            ))}
          </nav>
          <div className="nav-actions">
            <button className="quote-button" onClick={() => setPage("single")}>
              Predict Now
            </button>
          </div>
        </div>
      </header>
      <main className={page === "home" ? "main-home" : "app-shell"}>{pageNode}</main>
      <footer>
        Center for Informational Biology, University of Electronic Science and Technology of China, Sichuan,
        Chengdu 611731, China.
      </footer>
    </div>
  );
}
