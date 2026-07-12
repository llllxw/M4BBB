import { FormEvent, useState } from "react";
import { getStructureDiff, predictOne } from "../api/client";
import ApplicabilityBadge from "../components/ApplicabilityBadge";
import type { PredictionResponse, PredictRequest, StructureDiffResponse } from "../types";

const caseStudies = [
  {
    label: "Cetirizine → Hydroxyzine",
    before: {
      name: "Cetirizine",
      smiles: "C1CN(CCN1CCOCC(=O)O)C(C2=CC=CC=C2)C3=CC=C(C=C3)Cl"
    },
    after: {
      name: "Hydroxyzine",
      smiles: "C1CN(CCN1CCOCCO)C(C2=CC=CC=C2)C3=CC=C(C=C3)Cl"
    },
    note:
      "A retrospective matched-pair antihistamine example. Cetirizine is the carboxylated, more polar analogue of hydroxyzine; removing the terminal carboxylate and returning to a neutral hydroxyethyl side chain illustrates a BBB-enhancing structural direction.",
    references: [
      {
        label: "Snowman and Snyder, 1990",
        href: "https://pubmed.ncbi.nlm.nih.gov/1979798/"
      },
      {
        label: "Snyder and Snowman, 1987",
        href: "https://pubmed.ncbi.nlm.nih.gov/2892448/"
      }
    ]
  }
];

function percent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function signedPercent(value: number) {
  const sign = value >= 0 ? "+" : "";
  return `${sign}${(value * 100).toFixed(1)} pp`;
}

function signedNumber(value: number, digits = 2) {
  const sign = value >= 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)}`;
}

function buildRequest(name: string, smiles: string): PredictRequest {
  return { name: name || undefined, smiles };
}

function DiffMoleculeViewer({ svg }: { svg?: string }) {
  return (
    <section className="molecule-viewer diff-molecule-viewer">
      <div className="molecule-canvas">
        {svg ? <div dangerouslySetInnerHTML={{ __html: svg }} /> : <div className="empty-molecule">Difference drawing unavailable</div>}
      </div>
      <div className="legend">
        <span>
          <i className="swatch modified-site" /> Difference / modification site
        </span>
      </div>
    </section>
  );
}

function OptimizationResultCard({
  title,
  prediction,
  diffSvg
}: {
  title: string;
  prediction: PredictionResponse;
  diffSvg?: string;
}) {
  const props = prediction.properties;
  return (
    <article className="optimization-result-card">
      <p className="eyebrow">{title}</p>
      <h3>{prediction.name || "Submitted molecule"}</h3>
      <p className="mono break">{prediction.canonical_smiles}</p>
      <div className="optimization-score-grid">
        <div>
          <span>BBB+ probability</span>
          <strong>{percent(prediction.bbb_probability)}</strong>
        </div>
        <div>
          <span>Confidence</span>
          <strong>{percent(prediction.calibrated_confidence)}</strong>
          <small>{prediction.confidence_label}</small>
        </div>
        <div>
          <span>Predicted class</span>
          <strong>{prediction.predicted_class}</strong>
        </div>
      </div>
      <div className="recommendation-strip">
        <ApplicabilityBadge value={prediction.applicability_domain} />
        <span>Max Tanimoto {prediction.max_tanimoto_similarity.toFixed(3)}</span>
      </div>
      <DiffMoleculeViewer svg={diffSvg} />
      <dl className="property-list optimization-property-list">
        <div>
          <dt>MW</dt>
          <dd>{props.MW.toFixed(1)} Da</dd>
        </div>
        <div>
          <dt>TPSA</dt>
          <dd>{props.TPSA.toFixed(1)} Å²</dd>
        </div>
        <div>
          <dt>LogP</dt>
          <dd>{props.LogP.toFixed(2)}</dd>
        </div>
        <div>
          <dt>HBD / HBA</dt>
          <dd>
            {props.HBD} / {props.HBA}
          </dd>
        </div>
      </dl>
    </article>
  );
}

export default function Optimization() {
  const [beforeName, setBeforeName] = useState(caseStudies[0].before.name);
  const [beforeSmiles, setBeforeSmiles] = useState(caseStudies[0].before.smiles);
  const [afterName, setAfterName] = useState(caseStudies[0].after.name);
  const [afterSmiles, setAfterSmiles] = useState(caseStudies[0].after.smiles);
  const [beforePrediction, setBeforePrediction] = useState<PredictionResponse | null>(null);
  const [afterPrediction, setAfterPrediction] = useState<PredictionResponse | null>(null);
  const [structureDiff, setStructureDiff] = useState<StructureDiffResponse | null>(null);
  const [activeNote, setActiveNote] = useState(caseStudies[0].note);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadCase = (index: number) => {
    const selected = caseStudies[index];
    setBeforeName(selected.before.name);
    setBeforeSmiles(selected.before.smiles);
    setAfterName(selected.after.name);
    setAfterSmiles(selected.after.smiles);
    setActiveNote(selected.note);
    setBeforePrediction(null);
    setAfterPrediction(null);
    setStructureDiff(null);
    setError("");
  };

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    setBeforePrediction(null);
    setAfterPrediction(null);
    setStructureDiff(null);
    try {
      const [before, after, diff] = await Promise.all([
        predictOne(buildRequest(beforeName, beforeSmiles)),
        predictOne(buildRequest(afterName, afterSmiles)),
        getStructureDiff({ before_smiles: beforeSmiles, after_smiles: afterSmiles })
      ]);
      setBeforePrediction(before);
      setAfterPrediction(after);
      setStructureDiff(diff);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Optimization comparison failed");
    } finally {
      setLoading(false);
    }
  };

  const hasComparison = beforePrediction?.valid && afterPrediction?.valid;
  const probabilityDelta = hasComparison ? afterPrediction.bbb_probability - beforePrediction.bbb_probability : 0;
  const confidenceDelta = hasComparison
    ? afterPrediction.calibrated_confidence - beforePrediction.calibrated_confidence
    : 0;
  const propsBefore = beforePrediction?.properties;
  const propsAfter = afterPrediction?.properties;

  return (
    <div className="page-stack">
      <section className="input-card optimization-intro">
        <p className="eyebrow">Structure optimization guidance</p>
        <h2>Compare a molecule before and after structural modification</h2>
        <p>
          This page is designed for retrospective matched-pair examples and early-stage medicinal-chemistry decision
          support. It compares BBB+ probability, calibrated confidence, applicability-domain status, physicochemical
          properties, and structural-difference highlights before and after a proposed structural change.
        </p>
        <div className="case-button-row">
          {caseStudies.map((item, index) => (
            <button className="secondary" key={item.label} onClick={() => loadCase(index)} type="button">
              Load {item.label}
            </button>
          ))}
        </div>
        <p className="quiet">{activeNote}</p>
        {caseStudies[0].references.length ? (
          <p className="quiet reference-line">
            References:{" "}
            {caseStudies[0].references.map((reference, index) => (
              <span key={reference.href}>
                <a href={reference.href} target="_blank" rel="noreferrer">
                  {reference.label}
                </a>
                {index < caseStudies[0].references.length - 1 ? "; " : "."}
              </span>
            ))}
          </p>
        ) : null}
      </section>

      <section className="input-card">
        <form className="predict-form" onSubmit={onSubmit}>
          <div className="optimization-input-grid">
            <div>
              <p className="eyebrow">Before modification</p>
              <label>
                Compound name
                <input value={beforeName} onChange={(event) => setBeforeName(event.target.value)} />
              </label>
              <label>
                SMILES
                <textarea value={beforeSmiles} onChange={(event) => setBeforeSmiles(event.target.value)} rows={5} required />
              </label>
            </div>
            <div className="optimization-arrow" aria-hidden="true">
              →
            </div>
            <div>
              <p className="eyebrow">After modification</p>
              <label>
                Compound name
                <input value={afterName} onChange={(event) => setAfterName(event.target.value)} />
              </label>
              <label>
                SMILES
                <textarea value={afterSmiles} onChange={(event) => setAfterSmiles(event.target.value)} rows={5} required />
              </label>
            </div>
          </div>
          <button disabled={loading}>{loading ? "Comparing molecules..." : "Compare BBB optimization"}</button>
          {error && <p className="error-text">{error}</p>}
        </form>
      </section>

      {hasComparison && propsBefore && propsAfter ? (
        <section className="prediction-card optimization-summary">
          <p className="eyebrow">Optimization shift</p>
          <h2>
            {beforePrediction.name} → {afterPrediction.name}
          </h2>
          <div className="optimization-delta-grid">
            <div className={probabilityDelta >= 0 ? "delta-positive" : "delta-negative"}>
              <span>Δ BBB+ probability</span>
              <strong>{signedPercent(probabilityDelta)}</strong>
            </div>
            <div className={confidenceDelta >= 0 ? "delta-positive" : "delta-negative"}>
              <span>Δ confidence</span>
              <strong>{signedPercent(confidenceDelta)}</strong>
            </div>
          </div>
          <div className="mini-card optimization-note">
            <h3>How to read this comparison</h3>
            <p>
              A higher BBB+ probability after modification suggests a model-supported direction for BBB permeability.
              However, the result should be prioritized only when confidence and applicability-domain status are also
              acceptable. If the optimized molecule is out-of-domain, interpret the comparison as a design hypothesis
              rather than a standalone go/no-go decision.
            </p>
          </div>
          <div className="optimization-property-table">
            <table>
              <thead>
                <tr>
                  <th>Property</th>
                  <th>Before</th>
                  <th>After</th>
                  <th>Change</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>MW</td>
                  <td>{propsBefore.MW.toFixed(1)}</td>
                  <td>{propsAfter.MW.toFixed(1)}</td>
                  <td>{signedNumber(propsAfter.MW - propsBefore.MW, 1)}</td>
                </tr>
                <tr>
                  <td>TPSA</td>
                  <td>{propsBefore.TPSA.toFixed(1)}</td>
                  <td>{propsAfter.TPSA.toFixed(1)}</td>
                  <td>{signedNumber(propsAfter.TPSA - propsBefore.TPSA, 1)}</td>
                </tr>
                <tr>
                  <td>LogP</td>
                  <td>{propsBefore.LogP.toFixed(2)}</td>
                  <td>{propsAfter.LogP.toFixed(2)}</td>
                  <td>{signedNumber(propsAfter.LogP - propsBefore.LogP, 2)}</td>
                </tr>
                <tr>
                  <td>HBD / HBA</td>
                  <td>
                    {propsBefore.HBD} / {propsBefore.HBA}
                  </td>
                  <td>
                    {propsAfter.HBD} / {propsAfter.HBA}
                  </td>
                  <td>
                    {signedNumber(propsAfter.HBD - propsBefore.HBD, 0)} /{" "}
                    {signedNumber(propsAfter.HBA - propsBefore.HBA, 0)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {beforePrediction && afterPrediction ? (
        <section className="optimization-result-grid">
          <OptimizationResultCard title="Before" prediction={beforePrediction} diffSvg={structureDiff?.before_svg} />
          <OptimizationResultCard title="After" prediction={afterPrediction} diffSvg={structureDiff?.after_svg} />
        </section>
      ) : null}
    </div>
  );
}
