import HeroBBBVisual from "../components/HeroBBBVisual";

type Page = "home" | "single" | "batch" | "optimization" | "examples" | "docs";

export default function Home({ setPage }: { setPage: (page: Page) => void }) {
  return (
    <section className="home-stack">
      <div className="hero">
        <div className="hero-copy">
          <h2>
            Explainable BBB Permeability <span>Prediction</span>
          </h2>
          <p>
            M4BBB Web Server helps medicinal chemists rank brain-penetrant candidates with calibrated confidence,
            atom-level attribution, applicability-domain checks, and practical triage recommendations.
          </p>
          <div className="button-row">
            <button onClick={() => setPage("single")}>Start Prediction</button>
            <button className="secondary hero-outline" onClick={() => setPage("batch")}>
              Batch Screening
            </button>
            <button className="secondary" onClick={() => setPage("optimization")}>
              Optimization
            </button>
            <button className="secondary" onClick={() => setPage("examples")}>
              Data Download
            </button>
            <button className="secondary" onClick={() => setPage("docs")}>
              Usage Notes
            </button>
          </div>
        </div>
        <HeroBBBVisual />
      </div>
    </section>
  );
}
