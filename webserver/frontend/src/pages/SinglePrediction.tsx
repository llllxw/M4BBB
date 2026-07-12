import { FormEvent, useState } from "react";
import { predictOne } from "../api/client";
import PredictionCard from "../components/PredictionCard";
import type { PredictionResponse } from "../types";

export default function SinglePrediction() {
  const [smiles, setSmiles] = useState("Cn1cnc2n(C)c(=O)n(C)c(=O)c12");
  const [name, setName] = useState("Caffeine");
  const [compoundId, setCompoundId] = useState("");
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      setPrediction(await predictOne({ smiles, name: name || undefined, compound_id: compoundId || undefined }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-stack">
      <section className="input-card">
        <p className="eyebrow">Single molecule prediction</p>
        <h2>Predict BBB permeability</h2>
        <form onSubmit={onSubmit} className="predict-form">
          <label>
            SMILES
            <textarea value={smiles} onChange={(event) => setSmiles(event.target.value)} rows={4} required />
          </label>
          <div className="form-grid">
            <label>
              Compound name
              <input value={name} onChange={(event) => setName(event.target.value)} placeholder="optional" />
            </label>
            <label>
              Compound ID
              <input value={compoundId} onChange={(event) => setCompoundId(event.target.value)} placeholder="optional" />
            </label>
          </div>
          <button disabled={loading}>{loading ? "Predicting..." : "Predict BBB permeability"}</button>
          {error && <p className="error-text">{error}</p>}
        </form>
      </section>
      {prediction && <PredictionCard prediction={prediction} />}
    </div>
  );
}
