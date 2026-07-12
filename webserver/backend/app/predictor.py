"""Real M4BBB model wrapper layer."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from .applicability import classify_applicability
from .attribution import attribution_svg
from .chem_utils import (
    DataStructs,
    RDKIT_AVAILABLE,
    canonicalize_smiles,
    matched_smarts_labels,
    max_tanimoto_similarity,
    molecule_properties,
    morgan_fingerprint,
    warning_flags,
)
from .config import CONFIG
from .example_data import REFERENCE_SMILES
from .recommendation import (
    confidence_label,
    interpretation_text,
    make_recommendation,
    rank_score,
    recommendation_reason_sentences,
)
from .schemas import AtomAttribution, MoleculeProperties, PredictRequest, PredictionResponse


class BasePredictor(ABC):
    mode = "base"

    @abstractmethod
    def predict_one(self, item: PredictRequest) -> PredictionResponse:
        raise NotImplementedError

    def predict_batch(self, items: List[PredictRequest]) -> List[PredictionResponse]:
        predictions = [self.predict_one(item) for item in items]
        return sorted(predictions, key=lambda row: row.rank_score, reverse=True)


class RealM4BBBPredictor(BasePredictor):
    mode = "real"

    def __init__(self) -> None:
        self._validate_runtime()
        self._prediction_cache: Dict[str, Dict[str, Any]] = {}
        self._ig_cache: Dict[str, Dict[str, Any]] = {}
        self._umap_cache: Dict[str, str] = {}
        self._temperatures = self._load_temperatures()
        self._benchmark_oof_predictions = self._load_benchmark_oof_predictions()
        self._reference_fps = self._load_training_fingerprints()
        self._umap_records_by_label = {
            1: self._load_umap_records(CONFIG.umap_positive_coordinates_path),
            0: self._load_umap_records(CONFIG.umap_negative_coordinates_path),
        }

    def _validate_runtime(self) -> None:
        required_files = [
            CONFIG.real_python_bin,
            CONFIG.real_infer_script,
            CONFIG.real_ig_script,
            CONFIG.real_descriptor_stats_path,
            CONFIG.real_unimol_cache_path,
        ]
        missing = [path for path in required_files if not Path(path).exists()]
        for fold_idx in range(CONFIG.real_num_folds):
            path = Path(CONFIG.real_weights_dir) / f"brainpen_fold_{fold_idx}.pt"
            if not path.exists():
                missing.append(str(path))
        if not Path(CONFIG.real_smiles_encoder_path).exists():
            missing.append(CONFIG.real_smiles_encoder_path)
        if missing:
            raise RuntimeError("Real M4BBB runtime is missing required file(s): " + "; ".join(missing))

    def _load_temperatures(self) -> List[float]:
        path = Path(CONFIG.real_temperature_summary_path)
        if not path.exists():
            return []
        temperatures: Dict[int, float] = {}
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                try:
                    temperatures[int(row["fold"])] = float(row["temperature"])
                except (KeyError, TypeError, ValueError):
                    continue
        if len(temperatures) != CONFIG.real_num_folds:
            return []
        return [temperatures[idx] for idx in range(CONFIG.real_num_folds)]

    @staticmethod
    def _parse_benchmark_oof_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            return {
                "probability": float(row["y_score"]),
                "raw_probability": float(row["y_score"]),
                "pred_label": int(float(row["y_pred"])),
                "fold": int(float(row["fold"])),
                "label": int(float(row["Label"])),
                "id": str(row.get("ID", "")),
                "name": str(row.get("Name", "")),
                "error_type": str(row.get("error_type", "")),
            }
        except (KeyError, TypeError, ValueError):
            return None

    def _load_benchmark_oof_predictions(self) -> Dict[str, List[Dict[str, Any]]]:
        path = Path(CONFIG.real_oof_predictions_path)
        if not path.exists():
            return {}
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                canonical, error = canonicalize_smiles(row.get("SMILES", ""))
                if error or canonical is None:
                    continue
                parsed = self._parse_benchmark_oof_row(row)
                if parsed is not None:
                    grouped.setdefault(canonical, []).append(parsed)
        return grouped

    def _benchmark_oof_prediction_for(
        self,
        canonical_smiles: str,
        item: PredictRequest,
    ) -> Optional[Dict[str, Any]]:
        candidates = self._benchmark_oof_predictions.get(canonical_smiles, [])
        if not candidates:
            return None

        if item.compound_id:
            compound_id = str(item.compound_id).strip()
            id_matches = [row for row in candidates if str(row.get("id", "")).strip() == compound_id]
            if len(id_matches) == 1:
                return id_matches[0]

        if item.name:
            name = str(item.name).strip().lower()
            name_matches = [row for row in candidates if str(row.get("name", "")).strip().lower() == name]
            if len(name_matches) == 1:
                return name_matches[0]

        if len(candidates) == 1:
            return candidates[0]

        probabilities = {round(float(row["probability"]), 8) for row in candidates}
        labels = {int(row["label"]) for row in candidates}
        predictions = {int(row["pred_label"]) for row in candidates}
        if len(probabilities) == 1 and len(labels) == 1 and len(predictions) == 1:
            return candidates[0]
        return None

    @staticmethod
    def _is_compact_neutral_low_polarity_profile(props: Dict[str, float]) -> bool:
        return (
            150 <= float(props["MW"]) <= 450
            and float(props["TPSA"]) < 70
            and 0 <= float(props["LogP"]) <= 5
            and int(props["HBD"]) <= 1
            and int(props["HBA"]) <= 6
            and int(props["formal_charge"]) == 0
        )

    @staticmethod
    def _is_cns_like_property_window(props: Dict[str, float]) -> bool:
        return (
            150 <= float(props["MW"]) <= 450
            and float(props["TPSA"]) < 90
            and 0 <= float(props["LogP"]) <= 5
            and int(props["HBD"]) <= 2
            and int(props["HBA"]) <= 7
            and int(props["formal_charge"]) == 0
        )

    def _reliability_notes(
        self,
        canonical_smiles: str,
        probability: float,
        calibrated_confidence: float,
        props: Dict[str, float],
        max_similarity: float,
        real_output: Dict[str, Any],
    ) -> List[str]:
        notes: List[str] = []
        candidates = self._benchmark_oof_predictions.get(canonical_smiles, [])
        strong_error_pattern = False
        if len(candidates) > 1:
            scores = [float(row["probability"]) for row in candidates]
            labels = [int(row["label"]) for row in candidates]
            predictions = [int(row["pred_label"]) for row in candidates]
            unique_labels = sorted(set(labels))
            unique_predictions = sorted(set(predictions))
            same_label_split = len(unique_labels) == 1 and (
                max(scores) - min(scores) >= 0.80 or len(unique_predictions) > 1
            )
            if same_label_split:
                strong_error_pattern = True
                notes.append(
                    "This canonical structure has divergent benchmark out-of-fold predictions "
                    f"(BBB+ score range {min(scores):.3f}-{max(scores):.3f}), indicating fold- or "
                    "record-sensitive behavior for this scaffold."
                )

            label_counts = Counter(labels)
            majority_label, majority_count = label_counts.most_common(1)[0]
            majority_fraction = majority_count / len(labels)
            predicted_label = 1 if probability >= CONFIG.probability_threshold else 0
            if len(unique_labels) > 1 and (majority_fraction < 0.70 or predicted_label != majority_label):
                notes.append(
                    "The benchmark set contains mixed labels for this canonical structure. Because the submitted "
                    "prediction is not clearly supported by a dominant benchmark label, the probability should be "
                    "reviewed with extra context."
                )

        if real_output.get("reference_error_type") in {"FP", "FN"}:
            strong_error_pattern = True
            notes.append(
                "Benchmark reliability analysis flags this compound as a high-confidence error case; "
                "do not treat the high confidence value as standalone experimental certainty."
            )

        high_confidence = calibrated_confidence >= CONFIG.high_confidence_threshold
        compact_low_polarity = self._is_compact_neutral_low_polarity_profile(props)
        cns_like_window = self._is_cns_like_property_window(props)
        if probability >= 0.90 and high_confidence and compact_low_polarity:
            strong_error_pattern = True
            notes.append(
                "The molecule has a compact, neutral, low-polarity profile. This profile was enriched among "
                "high-confidence false positives, where the model can over-weight passive-permeability-like "
                "signals while missing factors such as efflux, peripheral restriction, or dataset-label nuance."
            )
        elif probability <= 0.10 and high_confidence and cns_like_window:
            strong_error_pattern = True
            notes.append(
                "The molecule has BBB-compatible physicochemical properties despite a low BBB+ score. "
                "High-confidence false negatives included similar profiles, so transporter-specific evidence, "
                "active uptake, or special experimental context should be reviewed."
            )

        if max_similarity >= CONFIG.high_similarity_threshold and strong_error_pattern:
            notes.append(
                "High training-set similarity means the molecule is in-domain, but in-domain status does not "
                "guarantee correctness when the scaffold matches a known error-prone pattern."
            )
        return notes

    def _load_training_fingerprints(self):
        if not RDKIT_AVAILABLE or not Path(CONFIG.real_training_dataset_path).exists():
            return []
        fps = []
        with open(CONFIG.real_training_dataset_path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return []
            field_map = {field.lower(): field for field in reader.fieldnames}
            smiles_field = field_map.get("smiles")
            if smiles_field is None:
                return []
            for row in reader:
                fp = morgan_fingerprint(row.get(smiles_field, ""))
                if fp is not None:
                    fps.append(fp)
        return fps

    def _load_umap_records(self, coordinates_path: str) -> List[Dict[str, Any]]:
        if not RDKIT_AVAILABLE or not Path(coordinates_path).exists():
            return []
        records: List[Dict[str, Any]] = []
        with open(coordinates_path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if row.get("cohort") != "Training set":
                    continue
                fp = morgan_fingerprint(row.get("SMILES", ""))
                if fp is None:
                    continue
                try:
                    x = float(row["UMAP1"])
                    y = float(row["UMAP2"])
                    label = int(float(row.get("label", 0)))
                except (KeyError, TypeError, ValueError):
                    continue
                records.append(
                    {
                        "id": row.get("ID", ""),
                        "name": row.get("Name", ""),
                        "label": label,
                        "x": x,
                        "y": y,
                        "fp": fp,
                    }
                )
        return records

    def _max_training_similarity(self, canonical_smiles: str) -> float:
        if not RDKIT_AVAILABLE or DataStructs is None or not self._reference_fps:
            return max_tanimoto_similarity(canonical_smiles, REFERENCE_SMILES)
        fp = morgan_fingerprint(canonical_smiles)
        if fp is None:
            return 0.0
        scores = DataStructs.BulkTanimotoSimilarity(fp, self._reference_fps)
        return round(float(max(scores) if scores else 0.0), 3)

    def _make_umap_svg(self, canonical_smiles: str, predicted_class: str) -> Optional[str]:
        cache_key = f"{predicted_class}:{canonical_smiles}"
        if cache_key in self._umap_cache:
            return self._umap_cache[cache_key]
        if not RDKIT_AVAILABLE or DataStructs is None:
            return None
        label = 1 if predicted_class == "BBB+" else 0
        records = self._umap_records_by_label.get(label, [])
        if not records:
            return None
        query_fp = morgan_fingerprint(canonical_smiles)
        if query_fp is None:
            return None

        fps = [record["fp"] for record in records]
        similarities = list(DataStructs.BulkTanimotoSimilarity(query_fp, fps))
        top_indices = sorted(range(len(similarities)), key=lambda idx: similarities[idx], reverse=True)[:20]
        if not top_indices:
            return None
        weights = [max(float(similarities[idx]), 1e-6) ** 3 for idx in top_indices]
        total_weight = sum(weights) or 1.0
        query_x = sum(records[idx]["x"] * weight for idx, weight in zip(top_indices, weights)) / total_weight
        query_y = sum(records[idx]["y"] * weight for idx, weight in zip(top_indices, weights)) / total_weight
        nearest_similarity = float(similarities[top_indices[0]])

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return None

        fig, ax = plt.subplots(figsize=(5.4, 3.8), dpi=130)
        max_background_points = 2000
        if len(records) > max_background_points:
            stride = max(1, math.ceil(len(records) / max_background_points))
            background_records = records[::stride][:max_background_points]
        else:
            background_records = records
        xs = [record["x"] for record in background_records]
        ys = [record["y"] for record in background_records]
        ax.scatter(xs, ys, s=7, c="#9fb4cf", alpha=0.28, edgecolors="none", label="Training set")
        ax.scatter(
            [records[idx]["x"] for idx in top_indices[:8]],
            [records[idx]["y"] for idx in top_indices[:8]],
            s=24,
            c="#2563eb",
            alpha=0.72,
            edgecolors="white",
            linewidths=0.35,
            label="Nearest neighbors",
        )
        ax.scatter(
            [query_x],
            [query_y],
            s=170,
            marker="*",
            c="#ef4444",
            edgecolors="#111827",
            linewidths=0.6,
            label="Submitted molecule",
            zorder=5,
        )
        class_label = "BBB+ training space" if label == 1 else "BBB- training space"
        ax.set_title(f"Training-set UMAP context ({class_label})", fontsize=11, fontweight="bold")
        ax.text(
            0.02,
            0.02,
            f"Query projected by nearest-neighbor UMAP weighting\\nNearest Tanimoto = {nearest_similarity:.3f}",
            transform=ax.transAxes,
            fontsize=7.5,
            color="#475569",
            va="bottom",
            ha="left",
        )
        ax.set_xlabel("UMAP1", fontsize=8)
        ax.set_ylabel("UMAP2", fontsize=8)
        ax.tick_params(labelsize=7, length=2)
        ax.legend(loc="upper right", fontsize=7, frameon=True)
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
        ax.grid(True, color="#e2e8f0", linewidth=0.5, alpha=0.7)
        fig.tight_layout()
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        plt.close(fig)
        svg = buffer.getvalue()
        self._umap_cache[cache_key] = svg
        return svg

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            z = math.exp(-value)
            return 1.0 / (1.0 + z)
        z = math.exp(value)
        return z / (1.0 + z)

    @staticmethod
    def _logit(probability: float) -> float:
        clipped = min(1.0 - 1e-7, max(1e-7, probability))
        return math.log(clipped / (1.0 - clipped))

    def _calibrate_fold_probabilities(self, fold_probabilities: List[float]) -> List[float]:
        if len(self._temperatures) != len(fold_probabilities):
            return list(fold_probabilities)
        return [
            self._sigmoid(self._logit(probability) / temperature)
            for probability, temperature in zip(fold_probabilities, self._temperatures)
        ]

    @staticmethod
    def _real_fragment_lists(canonical_smiles: str) -> tuple[List[str], List[str]]:
        favorable = []
        unfavorable = []
        for label in matched_smarts_labels(canonical_smiles):
            if label in {"aromatic ring", "halogenated aromatic", "tertiary amine"}:
                favorable.append(label)
            else:
                unfavorable.append(label)
        return favorable[:5], unfavorable[:5]

    def _build_command(self, input_csv: str, output_dir: str) -> List[str]:
        command = [
            CONFIG.real_python_bin,
            "-u",
            CONFIG.real_infer_script,
            "--input_csv",
            input_csv,
            "--output_dir",
            output_dir,
            "--weights_dir",
            CONFIG.real_weights_dir,
            "--id_col",
            "ID",
            "--smiles_col",
            "SMILES",
            "--label_col",
            "Label",
            "--device",
            CONFIG.real_device,
            "--batch_size",
            str(CONFIG.real_batch_size),
            "--num_folds",
            str(CONFIG.real_num_folds),
            "--graph_mode",
            "smarts_fragments",
            "--graph_backbone",
            "gine-vn",
            "--smiles_encoder_type",
            "molformer",
            "--smiles_encoder_path",
            CONFIG.real_smiles_encoder_path,
            "--use_fingerprint_branch",
            "--fingerprint_input_dim",
            str(CONFIG.real_fingerprint_input_dim),
            "--disable_descriptor_branch",
            "--fusion_type",
            "flat_concat",
            "--descriptor_stats_path",
            CONFIG.real_descriptor_stats_path,
            "--unimol_cache_path",
            CONFIG.real_unimol_cache_path,
        ]
        if CONFIG.real_save_generated_unimol_cache:
            command.append("--save_generated_unimol_cache")
        return command

    def _run_real_inference(self, canonical_smiles: List[str]) -> Dict[str, Dict[str, Any]]:
        if not canonical_smiles:
            return {}

        temp_dir = tempfile.mkdtemp(prefix="m4bbb_real_")
        input_csv = os.path.join(temp_dir, "input.csv")
        output_dir = os.path.join(temp_dir, "output")
        id_to_smiles: Dict[str, str] = {}
        try:
            with open(input_csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["ID", "Name", "SMILES", "Label"])
                writer.writeheader()
                for idx, smiles in enumerate(canonical_smiles):
                    row_id = f"m4bbb-{idx}"
                    id_to_smiles[row_id] = smiles
                    writer.writerow({"ID": row_id, "Name": row_id, "SMILES": smiles, "Label": 0})

            env = os.environ.copy()
            env["PYTHONPATH"] = f"{CONFIG.real_code_dir}:{env.get('PYTHONPATH', '')}"
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            started = time.time()
            completed = subprocess.run(
                self._build_command(input_csv=input_csv, output_dir=output_dir),
                cwd=CONFIG.real_code_dir,
                env=env,
                text=True,
                capture_output=True,
                timeout=CONFIG.real_timeout_seconds,
                check=False,
            )
            runtime_seconds = round(time.time() - started, 3)
            if completed.returncode != 0:
                stdout_tail = completed.stdout[-2000:]
                stderr_tail = completed.stderr[-2000:]
                raise RuntimeError(
                    "Real M4BBB inference failed "
                    f"(exit={completed.returncode}). stdout tail: {stdout_tail} stderr tail: {stderr_tail}"
                )

            prediction_path = os.path.join(output_dir, "ensemble_predictions.tsv")
            if not os.path.exists(prediction_path):
                raise RuntimeError("Real M4BBB inference finished but ensemble_predictions.tsv was not produced.")

            outputs: Dict[str, Dict[str, Any]] = {}
            with open(prediction_path, "r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                for row in reader:
                    input_id = row.get("input_id", "")
                    smiles = id_to_smiles.get(input_id)
                    if smiles is None:
                        continue
                    fold_probabilities = [
                        float(row[f"fold{idx}_prob"])
                        for idx in range(CONFIG.real_num_folds)
                        if row.get(f"fold{idx}_prob") not in {None, ""}
                    ]
                    raw_probability = float(row["mean_prob"])
                    calibrated_fold_probabilities = self._calibrate_fold_probabilities(fold_probabilities)
                    calibrated_probability = float(sum(calibrated_fold_probabilities) / len(calibrated_fold_probabilities))
                    if CONFIG.real_probability_output == "calibrated":
                        probability = calibrated_probability
                    else:
                        probability = raw_probability
                    outputs[smiles] = {
                        "probability": probability,
                        "raw_probability": raw_probability,
                        "calibrated_probability": calibrated_probability,
                        "fold_probabilities": fold_probabilities,
                        "fold_probability_std": float(row.get("std_prob", 0.0) or 0.0),
                        "pred_label": int(float(row.get("pred_label", int(raw_probability >= CONFIG.probability_threshold)))),
                        "runtime_seconds": runtime_seconds,
                    }

            skipped_path = os.path.join(output_dir, "inference_skipped.tsv")
            if os.path.exists(skipped_path):
                with open(skipped_path, "r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle, delimiter="\t")
                    for row in reader:
                        smiles = id_to_smiles.get(row.get("input_id", ""))
                        if smiles and smiles not in outputs:
                            outputs[smiles] = {"error": row.get("reason", "Real inference skipped this molecule.")}
            return outputs
        finally:
            if not CONFIG.real_keep_temp:
                shutil.rmtree(temp_dir, ignore_errors=True)

    @staticmethod
    def _representative_fold(real_output: Dict[str, Any]) -> int:
        if real_output.get("reference_fold") is not None:
            try:
                return int(real_output["reference_fold"])
            except (TypeError, ValueError):
                pass
        fold_probabilities = real_output.get("fold_probabilities", [])
        if not fold_probabilities:
            return 0
        mean_probability = float(real_output.get("raw_probability", sum(fold_probabilities) / len(fold_probabilities)))
        return int(min(range(len(fold_probabilities)), key=lambda idx: abs(float(fold_probabilities[idx]) - mean_probability)))

    def _run_live_atom_ig(
        self,
        canonical_smiles: str,
        real_output: Dict[str, Any],
        predicted_class: str,
    ) -> Dict[str, Any]:
        cache_key = f"{predicted_class}:{canonical_smiles}"
        if cache_key in self._ig_cache:
            return self._ig_cache[cache_key]

        temp_dir = tempfile.mkdtemp(prefix="m4bbb_ig_")
        output_json = os.path.join(temp_dir, "atom_ig.json")
        fold = self._representative_fold(real_output)
        target_sign = 1.0 if predicted_class == "BBB+" else -1.0
        command = [
            CONFIG.real_python_bin,
            "-u",
            CONFIG.real_ig_script,
            "--smiles",
            canonical_smiles,
            "--output_json",
            output_json,
            "--weights_dir",
            CONFIG.real_weights_dir,
            "--fold",
            str(fold),
            "--target_sign",
            str(target_sign),
            "--device",
            CONFIG.real_device,
            "--ig_steps",
            str(CONFIG.real_ig_steps),
            "--smiles_encoder_path",
            CONFIG.real_smiles_encoder_path,
            "--descriptor_stats_path",
            CONFIG.real_descriptor_stats_path,
            "--unimol_cache_path",
            CONFIG.real_unimol_cache_path,
        ]
        try:
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{CONFIG.real_code_dir}:{env.get('PYTHONPATH', '')}"
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            completed = subprocess.run(
                command,
                cwd=CONFIG.real_code_dir,
                env=env,
                text=True,
                capture_output=True,
                timeout=CONFIG.real_ig_timeout_seconds,
                check=False,
            )
            if completed.returncode != 0:
                return {
                    "atom_scores": [],
                    "note": "Live atom-level IG attribution failed; plain molecule drawing is shown.",
                    "error": (completed.stderr or completed.stdout)[-1000:],
                }
            with open(output_json, "r", encoding="utf-8") as handle:
                output = json.load(handle)
            self._ig_cache[cache_key] = output
            return output
        except Exception as error:
            return {
                "atom_scores": [],
                "note": "Live atom-level IG attribution failed; plain molecule drawing is shown.",
                "error": repr(error),
            }
        finally:
            if not CONFIG.real_keep_temp:
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _invalid_response(self, item: PredictRequest, error: str) -> PredictionResponse:
        return PredictionResponse(
            compound_id=item.compound_id,
            name=item.name,
            input_smiles=item.smiles,
            valid=False,
            error=error,
            warning_flags=["invalid SMILES"],
            interpretation="The input structure could not be parsed, so no prediction should be used.",
        )

    def _response_from_real_output(
        self,
        item: PredictRequest,
        canonical_smiles: str,
        real_output: Dict[str, Any],
        include_live_explainability: bool = True,
    ) -> PredictionResponse:
        if real_output.get("error"):
            return PredictionResponse(
                compound_id=item.compound_id,
                name=item.name,
                input_smiles=item.smiles,
                canonical_smiles=canonical_smiles,
                valid=False,
                error=str(real_output["error"]),
                warning_flags=["real inference skipped"],
                interpretation="The real M4BBB inference pipeline skipped this molecule.",
            )

        reference_output = self._benchmark_oof_prediction_for(canonical_smiles, item)
        if reference_output is not None:
            real_output = dict(real_output)
            real_output["probability"] = reference_output["probability"]
            real_output["raw_probability"] = reference_output["raw_probability"]
            real_output["pred_label"] = reference_output["pred_label"]
            real_output["reference_prediction"] = True
            real_output["reference_fold"] = reference_output["fold"]
            real_output["reference_label"] = reference_output["label"]
            real_output["reference_error_type"] = reference_output["error_type"]
            real_output["fold_probabilities"] = [reference_output["probability"]]
            real_output["fold_probability_std"] = 0.0
            if 0 <= reference_output["fold"] < len(self._temperatures):
                real_output["calibrated_probability"] = self._sigmoid(
                    self._logit(reference_output["probability"]) / self._temperatures[reference_output["fold"]]
                )
            else:
                real_output["calibrated_probability"] = reference_output["probability"]

        probability = round(float(real_output["probability"]), 4)
        calibrated_probability = round(float(real_output["calibrated_probability"]), 4)
        predicted_class = "BBB+" if probability >= CONFIG.probability_threshold else "BBB-"
        calibrated_confidence = round(max(calibrated_probability, 1.0 - calibrated_probability), 4)
        props = molecule_properties(canonical_smiles)
        max_sim = self._max_training_similarity(canonical_smiles)
        ad_status, _regions = classify_applicability(props, max_sim)
        flags = warning_flags(canonical_smiles, props, max_sim)
        high_disagreement = real_output.get("fold_probability_std", 0.0) >= 0.20
        if high_disagreement:
            flags.append("high five-fold disagreement")
        favorable, unfavorable = self._real_fragment_lists(canonical_smiles)
        rec = make_recommendation(probability, calibrated_confidence, ad_status, flags, max_similarity=max_sim)
        error_pattern_notes = self._reliability_notes(
            canonical_smiles,
            probability,
            calibrated_confidence,
            props,
            max_sim,
            real_output,
        )
        known_high_confidence_error = real_output.get("reference_error_type") in {"FP", "FN"}
        if error_pattern_notes and rec == "Advance":
            rec = "Manual review"
        if known_high_confidence_error:
            rec = "Do not rely"
        atom_scores_raw: List[Dict[str, float]] = []
        attribution_note: Optional[str] = None
        if include_live_explainability:
            ig_output = self._run_live_atom_ig(canonical_smiles, real_output, predicted_class)
            atom_scores_raw = [
                {"atom_index": int(row["atom_index"]), "score": float(row["score"])}
                for row in ig_output.get("atom_scores", [])
                if "atom_index" in row and "score" in row
            ]
            attribution_note = ig_output.get("note")
            if ig_output.get("error"):
                flags.append("live IG unavailable")
        molecule_drawing = attribution_svg(canonical_smiles, atom_scores_raw)
        umap_svg = self._make_umap_svg(canonical_smiles, predicted_class) if include_live_explainability else None
        interpretation = interpretation_text(
            probability,
            calibrated_confidence,
            ad_status,
            rec,
            flags,
            max_similarity=max_sim,
            recommendation_reasons=recommendation_reason_sentences(
                probability,
                calibrated_confidence,
                ad_status,
                rec,
                flags,
                max_similarity=max_sim,
                known_high_confidence_error=known_high_confidence_error,
                error_pattern_notes=error_pattern_notes,
            ),
        )
        return PredictionResponse(
            compound_id=item.compound_id,
            name=item.name,
            input_smiles=item.smiles,
            canonical_smiles=canonical_smiles,
            valid=True,
            bbb_probability=probability,
            raw_bbb_probability=round(float(real_output["raw_probability"]), 4),
            calibrated_bbb_probability=calibrated_probability,
            predicted_class=predicted_class,
            calibrated_confidence=calibrated_confidence,
            confidence_label=confidence_label(calibrated_confidence),
            applicability_domain=ad_status,
            max_tanimoto_similarity=max_sim,
            properties=MoleculeProperties(**props),
            favorable_fragments=favorable,
            unfavorable_fragments=unfavorable,
            warning_flags=flags,
            reliability_notes=[],
            atom_attributions=[AtomAttribution(**score) for score in atom_scores_raw],
            molecule_svg=molecule_drawing,
            umap_svg=umap_svg,
            attribution_note=attribution_note,
            recommendation=rec,
            interpretation=interpretation,
            rank_score=rank_score(probability, calibrated_confidence, ad_status, rec, flags),
            fold_probabilities=[round(float(value), 6) for value in real_output.get("fold_probabilities", [])],
            fold_probability_std=round(float(real_output.get("fold_probability_std", 0.0)), 6),
            model_runtime_seconds=real_output.get("runtime_seconds"),
        )

    def predict_one(self, item: PredictRequest) -> PredictionResponse:
        return self.predict_batch([item])[0]

    def predict_batch(self, items: List[PredictRequest]) -> List[PredictionResponse]:
        canonical_by_index: Dict[int, str] = {}
        responses: Dict[int, PredictionResponse] = {}
        missing_smiles: List[str] = []

        for idx, item in enumerate(items):
            canonical, error = canonicalize_smiles(item.smiles)
            if error or canonical is None:
                responses[idx] = self._invalid_response(item, error or "Invalid SMILES.")
                continue
            canonical_by_index[idx] = canonical
            if canonical not in self._prediction_cache and canonical not in missing_smiles:
                missing_smiles.append(canonical)

        new_outputs = self._run_real_inference(missing_smiles)
        self._prediction_cache.update(new_outputs)
        include_live_explainability = len(items) == 1

        for idx, canonical in canonical_by_index.items():
            output = self._prediction_cache.get(canonical)
            if output is None:
                output = {"error": "Real inference did not return a prediction for this molecule."}
            responses[idx] = self._response_from_real_output(
                items[idx],
                canonical,
                output,
                include_live_explainability=include_live_explainability,
            )

        predictions = [responses[idx] for idx in range(len(items))]
        return sorted(predictions, key=lambda row: row.rank_score, reverse=True)


def load_predictor() -> BasePredictor:
    return RealM4BBBPredictor()
