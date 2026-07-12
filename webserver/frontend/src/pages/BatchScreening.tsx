import { FormEvent, useMemo, useState } from "react";
import { predictBatch, predictCsv } from "../api/client";
import BatchResultsTable from "../components/BatchResultsTable";
import type { ApplicabilityDomain, PredictRequest, PredictionResponse, Recommendation } from "../types";

function parsePaste(text: string): PredictRequest[] {
  return text
    .split(/\r?\n/)
    .map((line, index) => {
      const [smiles, name] = line.trim().split(/[\t,]/);
      return smiles ? { smiles, name, compound_id: `paste-${index + 1}` } : null;
    })
    .filter(Boolean) as PredictRequest[];
}

export default function BatchScreening() {
  const [paste, setPaste] = useState("Cn1cnc2n(C)c(=O)n(C)c(=O)c12,Caffeine\nCC(=O)NC1=CC=C(O)C=C1,Acetaminophen");
  const [file, setFile] = useState<File | null>(null);
  const [rows, setRows] = useState<PredictionResponse[]>([]);
  const [recommendation, setRecommendation] = useState<Recommendation | "all">("all");
  const [ad, setAd] = useState<ApplicabilityDomain | "all">("all");
  const [probMin, setProbMin] = useState("0");
  const [confidenceMin, setConfidenceMin] = useState("0");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      setRows(file ? await predictCsv(file) : await predictBatch(parsePaste(paste)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const filtered = useMemo(() => {
    const pMin = Number(probMin);
    const cMin = Number(confidenceMin);
    return rows.filter((row) => {
      if (recommendation !== "all" && row.recommendation !== recommendation) return false;
      if (ad !== "all" && row.applicability_domain !== ad) return false;
      if (row.bbb_probability < pMin) return false;
      if (row.calibrated_confidence < cMin) return false;
      return true;
    });
  }, [rows, recommendation, ad, probMin, confidenceMin]);

  return (
    <div className="page-stack">
      <section className="input-card">
        <p className="eyebrow">Batch screening</p>
        <h2>Upload CSV or paste SMILES</h2>
        <form onSubmit={onSubmit} className="predict-form">
          <label>
            CSV file with compound_id, smiles, optional name
            <input type="file" accept=".csv,text/csv" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
            <a className="inline-download" href="/downloads/example_batch_input.csv" download="m4bbb_example_batch_input.csv">
              Download example CSV
            </a>
          </label>
          <label>
            Or paste SMILES, one per line. Optional second column can be name.
            <textarea value={paste} onChange={(event) => setPaste(event.target.value)} rows={7} />
          </label>
          <button disabled={loading}>{loading ? "Screening..." : "Run batch prediction"}</button>
          {error && <p className="error-text">{error}</p>}
        </form>
      </section>

      {rows.length > 0 && (
        <section className="filter-card">
          <label>
            Recommendation
            <select value={recommendation} onChange={(event) => setRecommendation(event.target.value as Recommendation | "all")}>
              <option value="all">All</option>
              <option value="Advance">Advance</option>
              <option value="Manual review">Manual review</option>
              <option value="Experimental validation">Experimental validation</option>
              <option value="Do not rely">Do not rely</option>
            </select>
          </label>
          <label>
            AD status
            <select value={ad} onChange={(event) => setAd(event.target.value as ApplicabilityDomain | "all")}>
              <option value="all">All</option>
              <option value="Core">Core</option>
              <option value="Boundary">Boundary</option>
              <option value="Out-of-domain">Out-of-domain</option>
            </select>
          </label>
          <label>
            Probability min
            <input type="number" min="0" max="1" step="0.05" value={probMin} onChange={(event) => setProbMin(event.target.value)} />
          </label>
          <label>
            Confidence min
            <input
              type="number"
              min="0"
              max="1"
              step="0.05"
              value={confidenceMin}
              onChange={(event) => setConfidenceMin(event.target.value)}
            />
          </label>
        </section>
      )}

      <BatchResultsTable rows={filtered} />
    </div>
  );
}
