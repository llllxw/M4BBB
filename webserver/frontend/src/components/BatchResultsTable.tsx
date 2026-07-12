import type { PredictionResponse, Recommendation } from "../types";
import ApplicabilityBadge from "./ApplicabilityBadge";
import WarningFlags from "./WarningFlags";

interface Props {
  rows: PredictionResponse[];
}

function csvEscape(value: unknown) {
  const text = Array.isArray(value) ? value.join("; ") : String(value ?? "");
  return `"${text.replaceAll('"', '""')}"`;
}

function download(filename: string, content: string, type: string) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export default function BatchResultsTable({ rows }: Props) {
  const exportCsv = () => {
    const headers = [
      "rank",
      "compound_id",
      "name",
      "SMILES",
      "BBB+ probability",
      "predicted class",
      "calibrated confidence",
      "confidence label",
      "AD status",
      "max training-set Tanimoto similarity",
      "MW",
      "TPSA",
      "LogP",
      "HBD",
      "HBA",
      "rotatable bonds",
      "warning flags",
      "final recommendation"
    ];
    const lines = rows.map((row, index) =>
      [
        index + 1,
        row.compound_id,
        row.name,
        row.canonical_smiles || row.input_smiles,
        row.bbb_probability,
        row.predicted_class,
        row.calibrated_confidence,
        row.confidence_label,
        row.applicability_domain,
        row.max_tanimoto_similarity,
        row.properties.MW,
        row.properties.TPSA,
        row.properties.LogP,
        row.properties.HBD,
        row.properties.HBA,
        row.properties.rotatable_bonds,
        row.warning_flags,
        row.recommendation
      ]
        .map(csvEscape)
        .join(",")
    );
    download("m4bbb_batch_predictions.csv", [headers.join(","), ...lines].join("\n"), "text/csv");
  };

  const exportJson = () => {
    download("m4bbb_batch_predictions.json", JSON.stringify(rows, null, 2), "application/json");
  };

  if (!rows.length) return null;

  return (
    <section className="table-card">
      <div className="table-toolbar">
        <div>
          <p className="eyebrow">Ranked screening results</p>
          <h2>{rows.length} molecules</h2>
        </div>
        <div className="button-row">
          <button className="secondary" onClick={exportCsv}>
            Download CSV
          </button>
          <button className="secondary" onClick={exportJson}>
            Download JSON
          </button>
          <button className="secondary" onClick={() => window.print()}>
            PDF-style report
          </button>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Compound</th>
              <th>BBB+ prob.</th>
              <th>Class</th>
              <th>Confidence</th>
              <th>AD</th>
              <th>Sim.</th>
              <th>MW</th>
              <th>TPSA</th>
              <th>LogP</th>
              <th>Warnings</th>
              <th>Recommendation</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={`${row.compound_id}-${row.input_smiles}-${index}`}>
                <td>{index + 1}</td>
                <td>
                  <strong>{row.name || row.compound_id || "compound"}</strong>
                  <span className="mono small break">{row.canonical_smiles || row.input_smiles}</span>
                </td>
                <td>{(row.bbb_probability * 100).toFixed(1)}%</td>
                <td>{row.predicted_class}</td>
                <td>
                  {(row.calibrated_confidence * 100).toFixed(1)}% <span className="quiet">{row.confidence_label}</span>
                </td>
                <td>
                  <ApplicabilityBadge value={row.applicability_domain} />
                </td>
                <td>{row.max_tanimoto_similarity.toFixed(3)}</td>
                <td>{row.properties.MW.toFixed(1)}</td>
                <td>{row.properties.TPSA.toFixed(1)}</td>
                <td>{row.properties.LogP.toFixed(2)}</td>
                <td>
                  <WarningFlags flags={row.warning_flags.slice(0, 3)} />
                </td>
                <td>
                  <span className={`recommendation rec-${row.recommendation.toLowerCase().replaceAll(" ", "-")}`}>
                    {row.recommendation as Recommendation}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
