"""Runtime configuration for the M4BBB Web Server backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple


DEFAULT_RUNTIME_ROOT = os.getenv("M4BBB_RUNTIME_ROOT", "/opt/m4bbb")


@dataclass(frozen=True)
class PropertyRange:
    core: Tuple[float, float]
    extended: Tuple[float, float]


@dataclass(frozen=True)
class AppConfig:
    app_name: str = "M4BBB Web Server"
    model_name: str = "M4BBB"
    model_version: str = "flatconcat-rerun-202606"
    model_mode: str = os.getenv("M4BBB_MODEL_MODE", "real").lower()
    api_prefix: str = "/api"

    probability_threshold: float = float(os.getenv("M4BBB_PROBABILITY_THRESHOLD", "0.50"))
    high_confidence_threshold: float = float(os.getenv("M4BBB_HIGH_CONFIDENCE", "0.95"))
    medium_confidence_threshold: float = float(os.getenv("M4BBB_MEDIUM_CONFIDENCE", "0.80"))

    core_similarity_threshold: float = float(os.getenv("M4BBB_CORE_SIMILARITY", "0.50"))
    boundary_similarity_threshold: float = float(os.getenv("M4BBB_BOUNDARY_SIMILARITY", "0.35"))
    high_similarity_threshold: float = float(os.getenv("M4BBB_HIGH_SIMILARITY", "0.85"))

    max_batch_size: int = int(os.getenv("M4BBB_MAX_BATCH_SIZE", "1000"))

    real_python_bin: str = os.getenv("M4BBB_REAL_PYTHON", "python")
    real_code_dir: str = os.getenv("M4BBB_CODE_DIR", f"{DEFAULT_RUNTIME_ROOT}/code")
    real_infer_script: str = os.getenv(
        "M4BBB_INFER_SCRIPT",
        f"{DEFAULT_RUNTIME_ROOT}/code/infer.py",
    )
    real_ig_script: str = os.getenv(
        "M4BBB_IG_SCRIPT",
        "/app/scripts/live_graph_atom_ig.py",
    )
    real_weights_dir: str = os.getenv(
        "M4BBB_WEIGHTS_DIR",
        f"{DEFAULT_RUNTIME_ROOT}/weights",
    )
    real_smiles_encoder_path: str = os.getenv(
        "M4BBB_SMILES_ENCODER_PATH",
        f"{DEFAULT_RUNTIME_ROOT}/molformer",
    )
    real_descriptor_stats_path: str = os.getenv(
        "M4BBB_DESCRIPTOR_STATS_PATH",
        f"{DEFAULT_RUNTIME_ROOT}/descriptors/rdkit_descriptors_stats.pkl",
    )
    real_unimol_cache_path: str = os.getenv(
        "M4BBB_UNIMOL_CACHE_PATH",
        f"{DEFAULT_RUNTIME_ROOT}/unimol/unimolv2_84m_embeddings.pkl",
    )
    real_training_dataset_path: str = os.getenv("M4BBB_TRAINING_DATASET", f"{DEFAULT_RUNTIME_ROOT}/data/Dataset.csv")
    real_temperature_summary_path: str = os.getenv(
        "M4BBB_TEMPERATURE_SUMMARY",
        f"{DEFAULT_RUNTIME_ROOT}/calibration/temperature_fit_summary.tsv",
    )
    real_oof_predictions_path: str = os.getenv(
        "M4BBB_OOF_PREDICTIONS",
        f"{DEFAULT_RUNTIME_ROOT}/weights/cv5_oof_predictions_with_meta_valid.tsv",
    )
    real_device: str = os.getenv("M4BBB_DEVICE", "cpu")
    real_batch_size: int = int(os.getenv("M4BBB_REAL_BATCH_SIZE", "32"))
    real_num_folds: int = int(os.getenv("M4BBB_REAL_NUM_FOLDS", "5"))
    real_fingerprint_input_dim: int = int(os.getenv("M4BBB_FINGERPRINT_INPUT_DIM", "4263"))
    real_timeout_seconds: int = int(os.getenv("M4BBB_INFER_TIMEOUT", "900"))
    real_ig_timeout_seconds: int = int(os.getenv("M4BBB_IG_TIMEOUT", "900"))
    real_ig_steps: int = int(os.getenv("M4BBB_IG_STEPS", "16"))
    real_keep_temp: bool = os.getenv("M4BBB_KEEP_TEMP", "0").lower() in {"1", "true", "yes"}
    real_save_generated_unimol_cache: bool = os.getenv("M4BBB_SAVE_GENERATED_UNIMOL_CACHE", "0").lower() in {
        "1",
        "true",
        "yes",
    }
    real_probability_output: str = os.getenv("M4BBB_PROBABILITY_OUTPUT", "raw").lower()
    umap_positive_coordinates_path: str = os.getenv(
        "M4BBB_UMAP_POSITIVE_COORDS",
        f"{DEFAULT_RUNTIME_ROOT}/umap/umap_positive_train_vs_external_coordinates.tsv",
    )
    umap_negative_coordinates_path: str = os.getenv(
        "M4BBB_UMAP_NEGATIVE_COORDS",
        f"{DEFAULT_RUNTIME_ROOT}/umap/umap_negative_train_vs_external_coordinates.tsv",
    )

    mw_high: float = 600.0
    tpsa_high: float = 140.0
    logp_low: float = -1.0
    logp_high: float = 5.5
    hbd_high: int = 5
    hba_high: int = 10
    rotatable_bonds_high: int = 12


CONFIG = AppConfig()


TRAINING_PROPERTY_RANGES: Dict[str, PropertyRange] = {
    "MW": PropertyRange(core=(159.2, 581.1), extended=(99.0, 839.8)),
    "TPSA": PropertyRange(core=(9.2, 190.6), extended=(0.0, 283.6)),
    "LogP": PropertyRange(core=(-0.86, 5.27), extended=(-3.58, 6.74)),
}


REAL_MODEL_LIMITATIONS = [
    "BBB+ probability is a learned binary classification score, not a direct estimate of logBB, logPS, Kp,uu,brain, passive diffusion, or transporter-mediated exposure.",
    "Confidence should be interpreted together with applicability-domain status, five-fold prediction variance, and medicinal-chemistry review.",
    "Predictions should be used for first-pass ranking and triage, not standalone go/no-go decisions.",
]


def model_limitations(model_mode: str) -> list[str]:
    return REAL_MODEL_LIMITATIONS
