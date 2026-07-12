import type { PredictionResponse } from "../types";
import ApplicabilityBadge from "./ApplicabilityBadge";
import MoleculeViewer from "./MoleculeViewer";
import WarningFlags from "./WarningFlags";

function percent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function metric(value: number, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : "NA";
}

export default function PredictionCard({ prediction }: { prediction: PredictionResponse }) {
  if (!prediction.valid) {
    return (
      <section className="prediction-card error-card">
        <h2>Invalid structure</h2>
        <p>{prediction.error ?? "The submitted molecule could not be processed."}</p>
        <p className="recommendation">Recommendation: {prediction.recommendation}</p>
      </section>
    );
  }

  const props = prediction.properties;
  return (
    <section className="prediction-card">
      <div className="card-grid">
        <div>
          <p className="eyebrow">Prediction summary</p>
          <h2>{prediction.name || prediction.compound_id || "Submitted compound"}</h2>
          <p className="mono break">{prediction.canonical_smiles}</p>
          <div className="score-row">
            <div className="score-tile primary">
              <span>BBB+ probability</span>
              <strong>{percent(prediction.bbb_probability)}</strong>
            </div>
            <div className="score-tile">
              <span>Predicted class</span>
              <strong>{prediction.predicted_class}</strong>
            </div>
            <div className="score-tile confidence">
              <span>Calibrated confidence</span>
              <strong>{percent(prediction.calibrated_confidence)}</strong>
              <small>{prediction.confidence_label}</small>
            </div>
          </div>
          <div className="recommendation-strip">
            <ApplicabilityBadge value={prediction.applicability_domain} />
            <span className={`recommendation rec-${prediction.recommendation.toLowerCase().replaceAll(" ", "-")}`}>
              {prediction.recommendation}
            </span>
            <span>Max Tanimoto {prediction.max_tanimoto_similarity.toFixed(3)}</span>
          </div>
          <p className="interpretation">{prediction.interpretation}</p>
        </div>
        <div>
          <MoleculeViewer svg={prediction.molecule_svg} />
          {prediction.attribution_note ? <p className="quiet attribution-note">{prediction.attribution_note}</p> : null}
        </div>
      </div>

      {prediction.umap_svg ? (
        <div className="mini-card umap-card">
          <h3>Training-set UMAP context</h3>
          <div className="umap-canvas" dangerouslySetInnerHTML={{ __html: prediction.umap_svg }} />
        </div>
      ) : null}

      <div className="section-grid three">
        <div className="mini-card">
          <h3>Physicochemical profile</h3>
          <dl className="property-list">
            <div>
              <dt>MW</dt>
              <dd>{metric(props.MW)} Da</dd>
            </div>
            <div>
              <dt>TPSA</dt>
              <dd>{metric(props.TPSA)} Å²</dd>
            </div>
            <div>
              <dt>LogP</dt>
              <dd>{metric(props.LogP)}</dd>
            </div>
            <div>
              <dt>HBD / HBA</dt>
              <dd>
                {props.HBD} / {props.HBA}
              </dd>
            </div>
            <div>
              <dt>RotB</dt>
              <dd>{props.rotatable_bonds}</dd>
            </div>
            <div>
              <dt>Charge</dt>
              <dd>{props.formal_charge}</dd>
            </div>
          </dl>
        </div>
        <div className="mini-card">
          <h3>Favorable fragments</h3>
          {prediction.favorable_fragments.length ? (
            <ul>{prediction.favorable_fragments.map((item) => <li key={item}>{item}</li>)}</ul>
          ) : (
            <p className="quiet">No favorable fragment was detected.</p>
          )}
          <h3>Unfavorable fragments</h3>
          {prediction.unfavorable_fragments.length ? (
            <ul>{prediction.unfavorable_fragments.map((item) => <li key={item}>{item}</li>)}</ul>
          ) : (
            <p className="quiet">No unfavorable fragment was detected.</p>
          )}
        </div>
        <div className="mini-card">
          <h3>Warning flags</h3>
          <WarningFlags flags={prediction.warning_flags} />
        </div>
      </div>
    </section>
  );
}
