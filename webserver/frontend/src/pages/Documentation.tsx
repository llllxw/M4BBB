import { useEffect, useState } from "react";
import { getModelInfo } from "../api/client";
import type { ModelInfo } from "../types";

export default function Documentation() {
  const [info, setInfo] = useState<ModelInfo | null>(null);

  useEffect(() => {
    getModelInfo().then(setInfo).catch(() => setInfo(null));
  }, []);

  const thresholdRows: Array<[string, unknown]> = info
    ? [
        ["BBB+ decision", info.thresholds.probability_threshold],
        ["High confidence", info.thresholds.high_confidence],
        ["Medium confidence", info.thresholds.medium_confidence],
        ["Core similarity", info.thresholds.core_similarity],
        ["Boundary similarity", info.thresholds.boundary_similarity],
        ["High similarity", info.thresholds.high_similarity],
        ["Max batch size", info.thresholds.max_batch_size]
      ]
    : [];
  const visibleLimitations =
    info?.limitations.filter(
      (item) =>
        item !==
        "Live attribution is derived from Integrated Gradients on the final SMARTS-fragment graph branch and mapped back to atoms by fragment atom coverage."
    ) ?? [];

  return (
    <article className="docs-card">
      <p className="eyebrow">Usage notes</p>
      <h2>How to interpret M4BBB output</h2>
      <p>
        <strong>BBB+ probability</strong> is the model-estimated probability that a molecule belongs to the
        BBB-permeable class in the training data. It is not a direct estimate of logBB, logPS, Kp,uu,brain,
        passive diffusion ability, or transporter-mediated brain exposure.
      </p>
      <p>
        <strong>Calibrated confidence</strong> is defined as <code>confidence = max(p, 1 - p)</code>, where
        <code>p</code> is the calibrated BBB+ probability. It describes distance from the decision boundary,
        not experimental certainty.
      </p>
      <p>
        <strong>Atom-level attribution</strong> highlights model-derived structural hypotheses. Positive
        attribution supports a BBB+ prediction, negative attribution supports a BBB- prediction. These highlights
        are not direct mechanistic proof.
      </p>
      <p>
        <strong>Applicability domain</strong> is interpreted primarily as a similarity-domain check based on
        nearest-neighbor Morgan fingerprint Tanimoto similarity to the training set. Exact or near-exact training-set
        matches are reported as Core AD. MW/TPSA/LogP ranges are shown as property alerts and do not by themselves
        demote a high-similarity compound from Core AD. Boundary AD indicates weaker similarity support or extreme
        property coverage concerns, whereas Out-of-domain indicates low similarity or low similarity combined with
        properties outside the extended training coverage ranges.
      </p>
      <p>
        <strong>Important:</strong> M4BBB is a first-pass ranking and triage tool. It should not be used as a
        standalone go/no-go decision tool.
      </p>
      {info && (
        <section className="model-info">
          <div className="model-info-header">
            <div>
              <p className="eyebrow">Current backend</p>
              <h3>{info.model_name}</h3>
              <p>{info.intended_use}</p>
            </div>
            <span className={`backend-pill mode-${info.model_mode}`}>{info.model_mode}</span>
          </div>

          <div className="backend-two-column">
            <div className="backend-panel">
              <h4>Decision thresholds</h4>
              <dl className="threshold-list">
                {thresholdRows.map(([label, value]) => (
                  <div key={label}>
                    <dt>{label}</dt>
                    <dd>{typeof value === "number" ? value.toFixed(value < 10 ? 2 : 0) : String(value)}</dd>
                  </div>
                ))}
              </dl>
            </div>

            <div className="backend-panel">
              <h4>Limitations</h4>
              <ul>
                {visibleLimitations.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}
    </article>
  );
}
