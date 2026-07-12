from __future__ import annotations

import argparse
import csv
import os
import random
from math import cos, pi
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader
from transformers import AutoTokenizer

from metric import accuracy, ap_score, bacc_score, f1_score, kappa, mcc_score, precision, recall, roc_auc
from model import (
    BrainPenetrationNet,
    DEFAULT_CHEMBERTA3_PATH,
    DEFAULT_DESCRIPTOR_DIM,
    DEFAULT_FINGERPRINT_DIM,
    DEFAULT_MOLFORMER_PATH,
    DEFAULT_ROBERTA_ZINC_480M_PATH,
)
from smiles2graph import GRAPH_MODE_CHOICES, get_graph_feature_dims
from trainer import evaluate_test_scores, evaluate_test_scores_with_gates, training_classing

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed_pre_new_full_d7_500_smarts_fp_sorted")
DEFAULT_RESULTS_DIR = os.path.join(BASE_DIR, "results")
BASE_GATE_MODALITY_NAMES = ("smiles", "graph", "descriptor")
BASE_HIER_DIAGNOSTIC_NAMES = (
    "a_3",
    "a_f",
    "norm_h_struct",
    "norm_h_cond",
    "norm_h_f",
    "norm_h_3",
)


def get_gate_modality_names(args) -> tuple[str, ...]:
    names = list(BASE_GATE_MODALITY_NAMES)
    if getattr(args, "use_unimol_branch", True):
        names.insert(2, "unimol")
    if getattr(args, "use_secondary_graph_branch", False):
        names.append("graph_secondary")
    if getattr(args, "use_fingerprint_branch", False):
        if getattr(args, "fingerprint_branch_mode", "combined") == "split":
            names.extend(["fingerprint_ecfp", "fingerprint_maccs", "fingerprint_rdk"])
        else:
            names.append("fingerprint")
    return tuple(names)


def get_hier_diagnostic_names(args) -> tuple[str, ...]:
    names = list(BASE_HIER_DIAGNOSTIC_NAMES)
    if getattr(args, "cross_modal_mode", "vector_interaction") == "token_attention":
        names.append("attn_mean")
    return tuple(names)


class _LoadedDataset(InMemoryDataset):
    def __init__(
        self,
        root: str,
        filename: str,
        augment_smiles: bool = False,
        smiles_aug_seed: int = 42,
        smiles_mask_prob: float = 0.0,
        mask_token_id: int | None = None,
        vocab_size: int | None = None,
        special_token_ids: tuple[int, ...] = (),
        atom_mask_prob: float = 0.0,
        edge_mask_prob: float = 0.0,
        augment_unimol: bool = False,
        unimol_aug_seed: int = 42,
    ):
        self.filename = filename
        self.augment_smiles = augment_smiles
        self.smiles_aug_seed = smiles_aug_seed
        self.rng = np.random.default_rng(smiles_aug_seed)
        self.smiles_mask_prob = smiles_mask_prob
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.special_token_ids = tuple(int(token_id) for token_id in special_token_ids)
        self.atom_mask_prob = atom_mask_prob
        self.edge_mask_prob = edge_mask_prob
        self.augment_unimol = augment_unimol
        self.unimol_rng = np.random.default_rng(unimol_aug_seed)
        super().__init__(root)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_dir(self):
        return self.root

    @property
    def processed_file_names(self):
        return [self.filename]

    def _apply_smiles_masking(self, data):
        if self.smiles_mask_prob <= 0:
            return data
        if self.mask_token_id is None or self.vocab_size is None:
            raise RuntimeError("SMILES masking requested, but tokenizer metadata is missing.")

        input_ids = data.input_ids.clone()
        attention_mask = data.attention_mask.clone()
        candidate_mask = attention_mask.bool()
        for token_id in self.special_token_ids:
            candidate_mask &= input_ids != token_id

        candidate_positions = torch.nonzero(candidate_mask.view(-1), as_tuple=False).view(-1)
        if candidate_positions.numel() == 0:
            data.input_ids = input_ids
            data.attention_mask = attention_mask
            return data

        mask_selector = self.rng.random(candidate_positions.numel()) < self.smiles_mask_prob
        masked_positions = candidate_positions[torch.from_numpy(mask_selector).to(candidate_positions.device)]
        if masked_positions.numel() == 0:
            data.input_ids = input_ids
            data.attention_mask = attention_mask
            return data

        replacement_probs = self.rng.random(masked_positions.numel())
        mask_positions = masked_positions[torch.from_numpy(replacement_probs < 0.8).to(masked_positions.device)]
        random_positions = masked_positions[
            torch.from_numpy((replacement_probs >= 0.8) & (replacement_probs < 0.9)).to(masked_positions.device)
        ]

        if mask_positions.numel() > 0:
            input_ids.view(-1)[mask_positions] = self.mask_token_id

        if random_positions.numel() > 0:
            random_tokens = self.rng.integers(low=0, high=self.vocab_size, size=random_positions.numel())
            random_tokens = torch.tensor(random_tokens, dtype=input_ids.dtype, device=input_ids.device)
            if self.special_token_ids:
                for token_id in self.special_token_ids:
                    collision = random_tokens == token_id
                    while collision.any():
                        random_tokens[collision] = torch.tensor(
                            self.rng.integers(low=0, high=self.vocab_size, size=int(collision.sum().item())),
                            dtype=input_ids.dtype,
                            device=input_ids.device,
                        )
                        collision = random_tokens == token_id
            input_ids.view(-1)[random_positions] = random_tokens

        data.input_ids = input_ids
        data.attention_mask = attention_mask
        return data

    def _apply_graph_feature_masking(self, data):
        if self.atom_mask_prob > 0 and hasattr(data, "x") and data.x.numel() > 0:
            node_mask = self.rng.random(data.x.size(0)) < self.atom_mask_prob
            if node_mask.any():
                node_mask = torch.from_numpy(node_mask).to(device=data.x.device, dtype=torch.bool)
                x = data.x.clone()
                x[node_mask] = 0.0
                data.x = x

        if self.edge_mask_prob > 0 and hasattr(data, "edge_attr") and data.edge_attr.numel() > 0:
            edge_mask = self.rng.random(data.edge_attr.size(0)) < self.edge_mask_prob
            if edge_mask.any():
                edge_mask = torch.from_numpy(edge_mask).to(device=data.edge_attr.device, dtype=torch.bool)
                edge_attr = data.edge_attr.clone()
                edge_attr[edge_mask] = 0.0
                data.edge_attr = edge_attr

        if self.atom_mask_prob > 0 and hasattr(data, "secondary_x") and data.secondary_x.numel() > 0:
            node_mask = self.rng.random(data.secondary_x.size(0)) < self.atom_mask_prob
            if node_mask.any():
                node_mask = torch.from_numpy(node_mask).to(device=data.secondary_x.device, dtype=torch.bool)
                x = data.secondary_x.clone()
                x[node_mask] = 0.0
                data.secondary_x = x

        if self.edge_mask_prob > 0 and hasattr(data, "secondary_edge_attr") and data.secondary_edge_attr.numel() > 0:
            edge_mask = self.rng.random(data.secondary_edge_attr.size(0)) < self.edge_mask_prob
            if edge_mask.any():
                edge_mask = torch.from_numpy(edge_mask).to(device=data.secondary_edge_attr.device, dtype=torch.bool)
                edge_attr = data.secondary_edge_attr.clone()
                edge_attr[edge_mask] = 0.0
                data.secondary_edge_attr = edge_attr

        return data

    def _apply_unimol_conformer_sampling(self, data):
        if not self.augment_unimol or not hasattr(data, "unimol2_views"):
            return data

        num_views = int(data.unimol2_views.size(0))
        if num_views <= 1:
            return data

        view_idx = int(self.unimol_rng.integers(0, num_views))
        data.unimol2 = data.unimol2_views[view_idx].clone()
        return data

    def get(self, idx):
        data = super().get(idx)
        if not self.augment_smiles:
            data = self._apply_unimol_conformer_sampling(data)
            data = self._apply_smiles_masking(data)
            return self._apply_graph_feature_masking(data)

        if not hasattr(data, "input_ids_views") or not hasattr(data, "attention_mask_views"):
            raise RuntimeError(
                "Training requested SMILES augmentation, but processed data does not contain tokenized SMILES views. "
                "Re-run `python code/preprocess.py --smiles_aug_views <N>` to cache augmented SMILES views."
            )

        num_views = int(data.input_ids_views.size(0))
        if num_views <= 1:
            return data

        view_idx = int(self.rng.integers(0, num_views))
        data.input_ids = data.input_ids_views[view_idx].view(1, -1)
        data.attention_mask = data.attention_mask_views[view_idx].view(1, -1)
        data = self._apply_unimol_conformer_sampling(data)
        data = self._apply_smiles_masking(data)
        return self._apply_graph_feature_masking(data)


def validate_processed_dataset(
    dataset: InMemoryDataset,
    split_name: str,
    require_unimol: bool = True,
    expected_smiles_vocab_size: int | None = None,
    smiles_encoder_label: str = "current SMILES encoder",
    expected_node_dim: int | None = None,
    expected_edge_dim: int | None = None,
    require_secondary_graph: bool = False,
    expected_secondary_node_dim: int | None = None,
    expected_secondary_edge_dim: int | None = None,
    require_fingerprint: bool = False,
    expected_fingerprint_dim: int | None = None,
):
    if len(dataset) == 0:
        raise RuntimeError(f"Processed split '{split_name}' is empty. Run `python code/preprocess.py` again.")

    sample = dataset[0]
    required_fields = ("input_ids", "attention_mask", "edge_attr", "pipeline_version", "descriptor")
    if require_unimol:
        required_fields = required_fields + ("unimol2",)
    if require_secondary_graph:
        required_fields = required_fields + ("secondary_x", "secondary_edge_index", "secondary_edge_attr")
    if require_fingerprint:
        required_fields = required_fields + ("fingerprint",)
    missing = [field for field in required_fields if not hasattr(sample, field)]
    if missing:
        raise RuntimeError(
            f"Processed split '{split_name}' is missing required fields {missing}. "
            "The file likely comes from the old preprocessing pipeline. Re-run `python code/preprocess.py`."
        )

    if expected_smiles_vocab_size is not None:
        token_source = getattr(getattr(dataset, "_data", None), "input_ids", None)
        if token_source is None:
            token_source = sample.input_ids
        max_token_id = int(token_source.max().item())
        if max_token_id >= expected_smiles_vocab_size:
            raise RuntimeError(
                f"Processed split '{split_name}' contains token id {max_token_id}, but "
                f"{smiles_encoder_label} only supports ids < {expected_smiles_vocab_size}. "
                "This usually means the processed data was tokenized with a different SMILES tokenizer. "
                "Re-run preprocessing with a matching `--smiles_encoder_type`, "
                "or train with the encoder that matches the current processed data."
            )

    pipeline_version = int(sample.pipeline_version.view(-1)[0].item())
    if pipeline_version < 4:
        raise RuntimeError(
            f"Processed split '{split_name}' has pipeline_version={pipeline_version}, but version 4 is required. "
            "Re-run `python code/preprocess.py` to regenerate the processed datasets."
        )
    if require_secondary_graph and pipeline_version < 5:
        raise RuntimeError(
            f"Processed split '{split_name}' has pipeline_version={pipeline_version}, but version 5 is required "
            "for dual-graph training. Re-run the preprocessing pipeline with the secondary graph enabled."
        )

    descriptor_width = int(sample.descriptor.view(-1).numel())
    if descriptor_width != DEFAULT_DESCRIPTOR_DIM:
        raise RuntimeError(
            f"Processed split '{split_name}' has descriptor width {descriptor_width}, "
            f"but the current model expects {DEFAULT_DESCRIPTOR_DIM}. "
            "Delete stale descriptor caches / processed splits and re-run `python code/preprocess.py --require_descriptors`."
        )
    if require_fingerprint:
        fingerprint_width = int(sample.fingerprint.view(-1).numel())
        if expected_fingerprint_dim is not None and fingerprint_width != expected_fingerprint_dim:
            raise RuntimeError(
                f"Processed split '{split_name}' has fingerprint width {fingerprint_width}, "
                f"but the current model expects {expected_fingerprint_dim}. "
                "Regenerate the processed data with fingerprint features or update --fingerprint_input_dim."
            )
    if expected_node_dim is not None:
        node_width = int(sample.x.size(-1))
        if node_width != expected_node_dim:
            raise RuntimeError(
                f"Processed split '{split_name}' has node width {node_width}, "
                f"but the current training config expects {expected_node_dim}. "
                "Regenerate the processed data with the intended graph mode or update --node_input_dim."
            )
    if expected_edge_dim is not None:
        edge_width = int(sample.edge_attr.size(-1)) if sample.edge_attr.dim() > 1 else expected_edge_dim
        if sample.edge_attr.numel() > 0 and edge_width != expected_edge_dim:
            raise RuntimeError(
                f"Processed split '{split_name}' has edge width {edge_width}, "
                f"but the current training config expects {expected_edge_dim}. "
                "Regenerate the processed data with the intended graph mode or update --edge_input_dim."
            )
    if require_secondary_graph and expected_secondary_node_dim is not None:
        node_width = int(sample.secondary_x.size(-1))
        if node_width != expected_secondary_node_dim:
            raise RuntimeError(
                f"Processed split '{split_name}' has secondary node width {node_width}, "
                f"but the current training config expects {expected_secondary_node_dim}. "
                "Regenerate the processed data with the intended secondary graph mode or update --secondary_node_input_dim."
            )
    if require_secondary_graph and expected_secondary_edge_dim is not None:
        edge_width = (
            int(sample.secondary_edge_attr.size(-1))
            if sample.secondary_edge_attr.dim() > 1
            else expected_secondary_edge_dim
        )
        if sample.secondary_edge_attr.numel() > 0 and edge_width != expected_secondary_edge_dim:
            raise RuntimeError(
                f"Processed split '{split_name}' has secondary edge width {edge_width}, "
                f"but the current training config expects {expected_secondary_edge_dim}. "
                "Regenerate the processed data with the intended secondary graph mode or update --secondary_edge_input_dim."
            )


def load_processed(
    split_name: str,
    processed_dir: str,
    require_unimol: bool = True,
    expected_smiles_vocab_size: int | None = None,
    smiles_encoder_label: str = "current SMILES encoder",
    augment_smiles: bool = False,
    smiles_aug_seed: int = 42,
    smiles_mask_prob: float = 0.0,
    mask_token_id: int | None = None,
    vocab_size: int | None = None,
    special_token_ids: tuple[int, ...] = (),
    atom_mask_prob: float = 0.0,
    edge_mask_prob: float = 0.0,
    augment_unimol: bool = False,
    unimol_aug_seed: int = 42,
    expected_node_dim: int | None = None,
    expected_edge_dim: int | None = None,
    require_secondary_graph: bool = False,
    expected_secondary_node_dim: int | None = None,
    expected_secondary_edge_dim: int | None = None,
    require_fingerprint: bool = False,
    expected_fingerprint_dim: int | None = None,
) -> InMemoryDataset:
    filename = f"{split_name}.pt"
    path = os.path.join(processed_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing processed split: {path}. Run `python code/preprocess.py` before training."
        )
    dataset = _LoadedDataset(
        processed_dir,
        filename,
        augment_smiles=augment_smiles,
        smiles_aug_seed=smiles_aug_seed,
        smiles_mask_prob=smiles_mask_prob,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        special_token_ids=special_token_ids,
        atom_mask_prob=atom_mask_prob,
        edge_mask_prob=edge_mask_prob,
        augment_unimol=augment_unimol,
        unimol_aug_seed=unimol_aug_seed,
    )
    validate_processed_dataset(
        dataset,
        split_name,
        require_unimol=require_unimol,
        expected_smiles_vocab_size=expected_smiles_vocab_size,
        smiles_encoder_label=smiles_encoder_label,
        expected_node_dim=expected_node_dim,
        expected_edge_dim=expected_edge_dim,
        require_secondary_graph=require_secondary_graph,
        expected_secondary_node_dim=expected_secondary_node_dim,
        expected_secondary_edge_dim=expected_secondary_edge_dim,
        require_fingerprint=require_fingerprint,
        expected_fingerprint_dim=expected_fingerprint_dim,
    )
    return dataset


def create_loader(
    split_name: str,
    batch_size: int,
    shuffle: bool,
    processed_dir: str,
    require_unimol: bool = True,
    expected_smiles_vocab_size: int | None = None,
    smiles_encoder_label: str = "current SMILES encoder",
    augment_smiles: bool = False,
    smiles_aug_seed: int = 42,
    smiles_mask_prob: float = 0.0,
    mask_token_id: int | None = None,
    vocab_size: int | None = None,
    special_token_ids: tuple[int, ...] = (),
    atom_mask_prob: float = 0.0,
    edge_mask_prob: float = 0.0,
    augment_unimol: bool = False,
    unimol_aug_seed: int = 42,
    expected_node_dim: int | None = None,
    expected_edge_dim: int | None = None,
    require_secondary_graph: bool = False,
    expected_secondary_node_dim: int | None = None,
    expected_secondary_edge_dim: int | None = None,
    require_fingerprint: bool = False,
    expected_fingerprint_dim: int | None = None,
):
    dataset = load_processed(
        split_name,
        processed_dir=processed_dir,
        require_unimol=require_unimol,
        expected_smiles_vocab_size=expected_smiles_vocab_size,
        smiles_encoder_label=smiles_encoder_label,
        augment_smiles=augment_smiles,
        smiles_aug_seed=smiles_aug_seed,
        smiles_mask_prob=smiles_mask_prob,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        special_token_ids=special_token_ids,
        atom_mask_prob=atom_mask_prob,
        edge_mask_prob=edge_mask_prob,
        augment_unimol=augment_unimol,
        unimol_aug_seed=unimol_aug_seed,
        expected_node_dim=expected_node_dim,
        expected_edge_dim=expected_edge_dim,
        require_secondary_graph=require_secondary_graph,
        expected_secondary_node_dim=expected_secondary_node_dim,
        expected_secondary_edge_dim=expected_secondary_edge_dim,
        require_fingerprint=require_fingerprint,
        expected_fingerprint_dim=expected_fingerprint_dim,
    )
    follow_batch = ["secondary_x"] if require_secondary_graph else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, follow_batch=follow_batch)


def get_tokenizer_masking_config(smiles_encoder_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        smiles_encoder_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    special_ids = []
    for token_id in (
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.pad_token_id,
    ):
        if token_id is not None:
            special_ids.append(int(token_id))
    return {
        "mask_token_id": int(tokenizer.mask_token_id) if tokenizer.mask_token_id is not None else None,
        "vocab_size": int(tokenizer.vocab_size),
        "special_token_ids": tuple(sorted(set(special_ids))),
    }


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metric_df(tp, y_pred, y_true):
    acc = accuracy(y_pred, y_true)
    prec = precision(y_pred, y_true)
    rec = recall(y_pred, y_true)
    f1 = f1_score(y_pred, y_true)
    bacc = bacc_score(y_pred, y_true)
    auc = roc_auc(y_pred, y_true)
    mcc = mcc_score(y_pred, y_true)
    kap = kappa(y_pred, y_true)
    ap = ap_score(y_pred, y_true)
    return [tp, acc, prec, rec, f1, bacc, auc, mcc, kap, ap]


def save_prediction_table(path: str, y_true, y_score):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["index", "y_true", "y_score", "y_pred"])
        for idx, (label, score) in enumerate(zip(y_true, y_score)):
            writer.writerow([idx, float(label), float(score), int(round(float(score)))])


def save_gate_table(path: str, y_true, y_score, gate_weights, modality_names):
    fieldnames = ["index", "y_true", "y_score", "y_pred"] + [f"gate_{name}" for name in modality_names]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for idx, (label, score, gates) in enumerate(zip(y_true, y_score, gate_weights)):
            row = {
                "index": idx,
                "y_true": float(label),
                "y_score": float(score),
                "y_pred": int(round(float(score))),
            }
            for name, gate in zip(modality_names, gates):
                row[f"gate_{name}"] = float(gate)
            writer.writerow(row)


def save_hier_diagnostic_table(path: str, y_true, y_score, diagnostics, diagnostic_names):
    fieldnames = ["index", "y_true", "y_score", "y_pred"] + [f"diag_{name}" for name in diagnostic_names]
    row_count = len(y_true)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for idx in range(row_count):
            row = {
                "index": idx,
                "y_true": float(y_true[idx]),
                "y_score": float(y_score[idx]),
                "y_pred": int(round(float(y_score[idx]))),
            }
            for name in diagnostic_names:
                values = diagnostics.get(name)
                if values is None:
                    row[f"diag_{name}"] = ""
                else:
                    row[f"diag_{name}"] = float(values[idx])
            writer.writerow(row)


def _mean_gate_row(rows, split: str, fold: str, scope: str, modality_names):
    if not rows:
        return None
    output = {
        "split": split,
        "fold": fold,
        "scope": scope,
        "count": len(rows),
        "mean_y_true": float(np.mean([float(row["y_true"]) for row in rows])),
        "mean_y_score": float(np.mean([float(row["y_score"]) for row in rows])),
    }
    for name in modality_names:
        output[f"mean_gate_{name}"] = float(np.mean([float(row[f"gate_{name}"]) for row in rows]))
    return output


def summarize_gate_rows(rows, split: str, fold: str, modality_names):
    summaries = []
    groups = {
        "overall": rows,
        "label_0": [row for row in rows if float(row["y_true"]) < 0.5],
        "label_1": [row for row in rows if float(row["y_true"]) >= 0.5],
        "correct": [row for row in rows if int(row["y_pred"]) == int(round(float(row["y_true"])))],
        "incorrect": [row for row in rows if int(row["y_pred"]) != int(round(float(row["y_true"])))],
    }
    for scope, subset in groups.items():
        summary = _mean_gate_row(subset, split=split, fold=fold, scope=scope, modality_names=modality_names)
        if summary is not None:
            summaries.append(summary)
    return summaries


def _mean_hier_row(rows, split: str, fold: str, scope: str, diagnostic_names):
    if not rows:
        return None
    output = {
        "split": split,
        "fold": fold,
        "scope": scope,
        "count": len(rows),
        "mean_y_true": float(np.mean([float(row["y_true"]) for row in rows])),
        "mean_y_score": float(np.mean([float(row["y_score"]) for row in rows])),
    }
    for name in diagnostic_names:
        key = f"diag_{name}"
        values = [float(row[key]) for row in rows if row.get(key, "") != ""]
        output[f"mean_{name}"] = float(np.mean(values)) if values else float("nan")
    return output


def summarize_hier_rows(rows, split: str, fold: str, diagnostic_names):
    summaries = []
    groups = {
        "overall": rows,
        "label_0": [row for row in rows if float(row["y_true"]) < 0.5],
        "label_1": [row for row in rows if float(row["y_true"]) >= 0.5],
        "correct": [row for row in rows if int(row["y_pred"]) == int(round(float(row["y_true"])))],
        "incorrect": [row for row in rows if int(row["y_pred"]) != int(round(float(row["y_true"])))],
    }
    for scope, subset in groups.items():
        summary = _mean_hier_row(subset, split=split, fold=fold, scope=scope, diagnostic_names=diagnostic_names)
        if summary is not None:
            summaries.append(summary)
    return summaries


def model_exposes_gates(args) -> bool:
    return getattr(args, "fusion_type", "hierarchical") in {"gated", "gated_sum"}


def model_exposes_hier_diagnostics(args) -> bool:
    return (
        getattr(args, "fusion_type", "hierarchical") == "hierarchical"
        and getattr(args, "return_fusion_diagnostics", True)
    )


class ModelEma:
    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup = {}

    def update(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def apply_shadow(self, model):
        self.backup = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.backup[name] = param.detach().clone()
            param.data.copy_(self.shadow[name].data)

    def restore(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.backup:
                continue
            param.data.copy_(self.backup[name].data)
        self.backup = {}


def build_model(args):
    return BrainPenetrationNet(
        smiles_encoder_type=args.smiles_encoder_type,
        smiles_encoder_path=args.smiles_encoder_path,
        smiles_pool=args.smiles_pool,
        smiles_trainable=not args.freeze_smiles_encoder,
        smiles_modality_dropout=getattr(args, "smiles_modality_dropout", 0.0),
        node_input_dim=args.node_input_dim,
        edge_input_dim=args.edge_input_dim,
        graph_backbone=args.graph_backbone,
        graph_hidden_dim=args.graph_hidden_dim,
        graph_layers=args.graph_layers,
        graph_readout=args.graph_readout,
        use_secondary_graph_branch=args.use_secondary_graph_branch,
        secondary_node_input_dim=args.secondary_node_input_dim,
        secondary_edge_input_dim=args.secondary_edge_input_dim,
        secondary_graph_backbone=args.secondary_graph_backbone,
        secondary_graph_hidden_dim=args.secondary_graph_hidden_dim,
        secondary_graph_layers=args.secondary_graph_layers,
        secondary_graph_readout=args.secondary_graph_readout,
        virtual_node_dropout=args.virtual_node_dropout,
        use_unimol_branch=args.use_unimol_branch,
        unimol_input_dim=args.unimol_input_dim,
        descriptor_input_dim=args.descriptor_input_dim,
        descriptor_hidden_dim=args.descriptor_hidden_dim,
        descriptor_out_dim=args.descriptor_out_dim,
        use_smiles_branch=getattr(args, "use_smiles_branch", True),
        use_graph_branch=getattr(args, "use_graph_branch", True),
        use_descriptor_branch=getattr(args, "use_descriptor_branch", True),
        use_descriptor_encoder=getattr(args, "use_descriptor_encoder", True),
        use_fingerprint_branch=args.use_fingerprint_branch,
        fingerprint_branch_mode=args.fingerprint_branch_mode,
        fingerprint_input_dim=args.fingerprint_input_dim,
        fingerprint_hidden_dim=args.fingerprint_hidden_dim,
        fingerprint_out_dim=args.fingerprint_out_dim,
        fingerprint_representation=getattr(args, "fingerprint_representation", "encoder"),
        fingerprint_feature_set=getattr(args, "fingerprint_feature_set", "combined"),
        shared_dim=args.shared_dim,
        fusion_type=args.fusion_type,
        fusion_hidden_dim=args.fusion_hidden_dim,
        use_relational_unimol_pairs=args.use_relational_unimol_pairs,
        use_3d=getattr(args, "use_3d", True),
        use_prior_conditioning=getattr(args, "use_prior_conditioning", True),
        use_fp_residual=getattr(args, "use_fp_residual", True),
        fingerprint_hier_mode=getattr(args, "fingerprint_hier_mode", "conditioning"),
        fp_modality_dropout_p=getattr(args, "fp_modality_dropout_p", 0.20),
        desc_raw_to_head=getattr(args, "desc_raw_to_head", True),
        cross_modal_mode=getattr(args, "cross_modal_mode", "vector_interaction"),
        three_d_fusion_mode=getattr(args, "three_d_fusion_mode", "gated"),
        return_fusion_diagnostics=getattr(args, "return_fusion_diagnostics", True),
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
    )


def build_optimizer(model, args):
    encoder_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("smiles_encoder."):
            encoder_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if encoder_params:
        param_groups.append(
            {
                "params": encoder_params,
                "lr": args.encoder_lr,
                "weight_decay": args.weight_decay,
            }
        )
    if other_params:
        param_groups.append(
            {
                "params": other_params,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            }
        )
    return torch.optim.Adam(param_groups)


def build_scheduler(optimizer, steps_per_epoch: int, args):
    total_steps = max(steps_per_epoch * args.num_epoch, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(current_step: int):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + cos(pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def evaluate_with_optional_ema(model, ema, data_loader, criterion, device):
    if ema is None:
        return evaluate_test_scores(model, data_loader, criterion, device)
    ema.apply_shadow(model)
    try:
        return evaluate_test_scores(model, data_loader, criterion, device)
    finally:
        ema.restore(model)


def append_fold_result(path: str, row: dict):
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()), delimiter="\t")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def aggregate_cv_predictions(results_dir: str):
    per_fold_path = os.path.join(results_dir, "cv5_fold_summary.tsv")
    if not os.path.exists(per_fold_path):
        return

    test_pred_paths = [
        os.path.join(results_dir, f"predictions_fold_{fold_idx}_test.tsv")
        for fold_idx in range(5)
    ]
    if not all(os.path.exists(path) for path in test_pred_paths):
        return

    combined_rows = []
    for fold_idx, path in enumerate(test_pred_paths):
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                combined_rows.append(
                    {
                        "fold": fold_idx,
                        "index": int(row["index"]),
                        "y_true": float(row["y_true"]),
                        "y_score": float(row["y_score"]),
                        "y_pred": int(row["y_pred"]),
                    }
                )

    combined_path = os.path.join(results_dir, "cv5_oof_predictions.tsv")
    with open(combined_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "index", "y_true", "y_score", "y_pred"], delimiter="\t")
        writer.writeheader()
        writer.writerows(combined_rows)

    y_true = np.array([row["y_true"] for row in combined_rows], dtype=float)
    y_score = np.array([row["y_score"] for row in combined_rows], dtype=float)
    metrics_row = {
        "scope": "cv5_oof",
        "ACC": accuracy(y_score, y_true),
        "Prec": precision(y_score, y_true),
        "Rec": recall(y_score, y_true),
        "F1": f1_score(y_score, y_true),
        "BACC": bacc_score(y_score, y_true),
        "roc_auc": roc_auc(y_score, y_true),
        "mcc": mcc_score(y_score, y_true),
        "kappa": kappa(y_score, y_true),
        "ap": ap_score(y_score, y_true),
    }
    metrics_path = os.path.join(results_dir, "cv5_oof_metrics.tsv")
    with open(metrics_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics_row.keys()), delimiter="\t")
        writer.writeheader()
        writer.writerow(metrics_row)


def aggregate_cv_gate_summary(results_dir: str, modality_names):
    summary_rows = []
    for split in ("val", "test"):
        all_rows = []
        for fold_idx in range(5):
            path = os.path.join(results_dir, f"gates_fold_{fold_idx}_{split}.tsv")
            if not os.path.exists(path):
                continue
            with open(path, newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            summary_rows.extend(summarize_gate_rows(rows, split=split, fold=str(fold_idx), modality_names=modality_names))
            all_rows.extend(rows)

        if all_rows:
            summary_rows.extend(summarize_gate_rows(all_rows, split=split, fold="all", modality_names=modality_names))

    if not summary_rows:
        return

    path = os.path.join(results_dir, "cv5_gate_summary.tsv")
    fieldnames = [
        "split",
        "fold",
        "scope",
        "count",
        "mean_y_true",
        "mean_y_score",
    ] + [f"mean_gate_{name}" for name in modality_names]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)


def aggregate_cv_hier_summary(results_dir: str, diagnostic_names):
    summary_rows = []
    for split in ("val", "test"):
        all_rows = []
        for fold_idx in range(5):
            path = os.path.join(results_dir, f"hier_fusion_fold_{fold_idx}_{split}.tsv")
            if not os.path.exists(path):
                continue
            with open(path, newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            summary_rows.extend(summarize_hier_rows(rows, split=split, fold=str(fold_idx), diagnostic_names=diagnostic_names))
            all_rows.extend(rows)

        if all_rows:
            summary_rows.extend(summarize_hier_rows(all_rows, split=split, fold="all", diagnostic_names=diagnostic_names))

    if not summary_rows:
        return

    path = os.path.join(results_dir, "cv5_hier_fusion_summary.tsv")
    fieldnames = [
        "split",
        "fold",
        "scope",
        "count",
        "mean_y_true",
        "mean_y_score",
    ] + [f"mean_{name}" for name in diagnostic_names]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)


def train_fold(fold_idx, args):
    os.makedirs(args.output_dir, exist_ok=True)
    modality_names = get_gate_modality_names(args)
    hier_diagnostic_names = get_hier_diagnostic_names(args)
    tokenizer_mask_cfg = get_tokenizer_masking_config(args.smiles_encoder_path)
    train_loader = create_loader(
        f"train_set_{fold_idx}",
        args.train_batch,
        shuffle=True,
        processed_dir=args.processed_dir,
        require_unimol=args.use_unimol_branch,
        expected_smiles_vocab_size=tokenizer_mask_cfg["vocab_size"],
        smiles_encoder_label=args.smiles_encoder_type,
        augment_smiles=args.smiles_aug_views > 1,
        smiles_aug_seed=args.seed + fold_idx,
        smiles_mask_prob=args.smiles_mask_prob,
        atom_mask_prob=args.atom_mask_prob,
        edge_mask_prob=args.edge_mask_prob,
        augment_unimol=args.use_unimol_branch and args.unimol_num_conformers > 1,
        unimol_aug_seed=args.seed + 1000 + fold_idx,
        expected_node_dim=args.node_input_dim,
        expected_edge_dim=args.edge_input_dim,
        require_secondary_graph=args.use_secondary_graph_branch,
        expected_secondary_node_dim=args.secondary_node_input_dim,
        expected_secondary_edge_dim=args.secondary_edge_input_dim,
        require_fingerprint=args.use_fingerprint_branch,
        expected_fingerprint_dim=args.fingerprint_input_dim,
        **tokenizer_mask_cfg,
    )
    val_loader = create_loader(
        f"val_set_{fold_idx}",
        args.val_batch,
        shuffle=False,
        processed_dir=args.processed_dir,
        require_unimol=args.use_unimol_branch,
        expected_smiles_vocab_size=tokenizer_mask_cfg["vocab_size"],
        smiles_encoder_label=args.smiles_encoder_type,
        expected_node_dim=args.node_input_dim,
        expected_edge_dim=args.edge_input_dim,
        require_secondary_graph=args.use_secondary_graph_branch,
        expected_secondary_node_dim=args.secondary_node_input_dim,
        expected_secondary_edge_dim=args.secondary_edge_input_dim,
        require_fingerprint=args.use_fingerprint_branch,
        expected_fingerprint_dim=args.fingerprint_input_dim,
    )
    test_loader = create_loader(
        f"test_set_{fold_idx}",
        args.test_batch,
        shuffle=False,
        processed_dir=args.processed_dir,
        require_unimol=args.use_unimol_branch,
        expected_smiles_vocab_size=tokenizer_mask_cfg["vocab_size"],
        smiles_encoder_label=args.smiles_encoder_type,
        expected_node_dim=args.node_input_dim,
        expected_edge_dim=args.edge_input_dim,
        require_secondary_graph=args.use_secondary_graph_branch,
        expected_secondary_node_dim=args.secondary_node_input_dim,
        expected_secondary_edge_dim=args.secondary_edge_input_dim,
        require_fingerprint=args.use_fingerprint_branch,
        expected_fingerprint_dim=args.fingerprint_input_dim,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, len(train_loader), args)
    criterion = nn.BCEWithLogitsLoss()
    ema = ModelEma(model, decay=args.ema_decay) if args.ema_decay is not None else None

    results_file = os.path.join(args.output_dir, f"metrics_fold_{fold_idx}.tsv")
    with open(results_file, "w") as handle:
        handle.write("split\tACC\tPrec\tRec\tF1\tBACC\troc_auc\tmcc\tkappa\tap\n")

    best_auc = float("-inf")
    best_epoch = None
    best_val_loss = None
    patience = 0
    weights_path = os.path.join(args.output_dir, f"brainpen_fold_{fold_idx}.pt")

    for epoch in range(args.num_epoch):
        train_loss = training_classing(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scheduler=scheduler,
            grad_clip_norm=args.grad_clip_norm,
            ema=ema,
        )
        val_loss, y_true, y_pred = evaluate_with_optional_ema(model, ema, val_loader, criterion, device)
        current_auc = roc_auc(y_pred, y_true)

        if current_auc > best_auc:
            best_auc = current_auc
            best_epoch = epoch
            best_val_loss = val_loss
            patience = 0
            if ema is not None:
                ema.apply_shadow(model)
                torch.save(model.state_dict(), weights_path)
                ema.restore(model)
            else:
                torch.save(model.state_dict(), weights_path)
        else:
            patience += 1

        with open(results_file, "a") as handle:
            metrics = metric_df(epoch, y_pred, y_true)
            handle.write("\t".join(map(str, metrics)) + "\n")

        print(
            f"fold={fold_idx} epoch={epoch} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_auc={current_auc:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.6e} patience={patience}"
        )

        if patience > args.patience:
            break

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=False))
    model.eval()
    if model_exposes_gates(args):
        best_val_loss, best_val_y_true, best_val_y_pred, best_val_gates = evaluate_test_scores_with_gates(
            model, val_loader, criterion, device
        )
        test_loss, y_true, y_pred, test_gates = evaluate_test_scores_with_gates(model, test_loader, criterion, device)
        best_val_diag = None
        test_diag = None
    elif model_exposes_hier_diagnostics(args):
        best_val_loss, best_val_y_true, best_val_y_pred, best_val_diag = evaluate_test_scores_with_gates(
            model, val_loader, criterion, device
        )
        test_loss, y_true, y_pred, test_diag = evaluate_test_scores_with_gates(model, test_loader, criterion, device)
        best_val_gates = None
        test_gates = None
    else:
        best_val_loss, best_val_y_true, best_val_y_pred = evaluate_test_scores(model, val_loader, criterion, device)
        test_loss, y_true, y_pred = evaluate_test_scores(model, test_loader, criterion, device)
        best_val_gates = None
        test_gates = None
        best_val_diag = None
        test_diag = None

    val_pred_path = os.path.join(args.output_dir, f"predictions_fold_{fold_idx}_val.tsv")
    test_pred_path = os.path.join(args.output_dir, f"predictions_fold_{fold_idx}_test.tsv")
    save_prediction_table(val_pred_path, best_val_y_true, best_val_y_pred)
    save_prediction_table(test_pred_path, y_true, y_pred)
    if best_val_gates is not None and test_gates is not None:
        val_gate_path = os.path.join(args.output_dir, f"gates_fold_{fold_idx}_val.tsv")
        test_gate_path = os.path.join(args.output_dir, f"gates_fold_{fold_idx}_test.tsv")
        save_gate_table(val_gate_path, best_val_y_true, best_val_y_pred, best_val_gates, modality_names)
        save_gate_table(test_gate_path, y_true, y_pred, test_gates, modality_names)
    if best_val_diag is not None and test_diag is not None:
        val_diag_path = os.path.join(args.output_dir, f"hier_fusion_fold_{fold_idx}_val.tsv")
        test_diag_path = os.path.join(args.output_dir, f"hier_fusion_fold_{fold_idx}_test.tsv")
        save_hier_diagnostic_table(val_diag_path, best_val_y_true, best_val_y_pred, best_val_diag, hier_diagnostic_names)
        save_hier_diagnostic_table(test_diag_path, y_true, y_pred, test_diag, hier_diagnostic_names)

    with open(results_file, "a") as handle:
        handle.write("\t".join(map(str, metric_df("test", y_pred, y_true))) + "\n")

    append_fold_result(
        os.path.join(args.output_dir, "cv5_fold_summary.tsv"),
        {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_auc": best_auc,
            "test_ACC": accuracy(y_pred, y_true),
            "test_Prec": precision(y_pred, y_true),
            "test_Rec": recall(y_pred, y_true),
            "test_F1": f1_score(y_pred, y_true),
            "test_BACC": bacc_score(y_pred, y_true),
            "test_roc_auc": roc_auc(y_pred, y_true),
            "test_mcc": mcc_score(y_pred, y_true),
            "test_kappa": kappa(y_pred, y_true),
            "test_ap": ap_score(y_pred, y_true),
            "weights_path": weights_path,
            "val_predictions_path": val_pred_path,
            "test_predictions_path": test_pred_path,
        },
    )

    print(
        f"fold={fold_idx} best_epoch={best_epoch} best_val_auc={best_auc:.4f} "
        f"best_val_loss={best_val_loss:.4f} test_loss={test_loss:.4f} test_auc={roc_auc(y_pred, y_true):.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Train the BrainPenetrationNet")
    parser.add_argument("--train_batch", type=int, default=32)
    parser.add_argument("--val_batch", type=int, default=32)
    parser.add_argument("--test_batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder_lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_epoch", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--processed_dir", type=str, default=PROCESSED_DIR)

    parser.add_argument("--graph_mode", type=str, default="atom", choices=GRAPH_MODE_CHOICES)
    parser.add_argument("--smiles_encoder_type", type=str, default="molformer", choices=["molformer", "chemberta3", "roberta_zinc_480m"])
    parser.add_argument("--smiles_encoder_path", type=str, default=DEFAULT_MOLFORMER_PATH)
    parser.add_argument("--smiles_pool", type=str, default="cls", choices=["cls", "mean", "pooler"])
    parser.add_argument("--freeze_smiles_encoder", action="store_true")
    parser.add_argument("--smiles_aug_views", type=int, default=1)
    parser.add_argument("--smiles_mask_prob", type=float, default=0.0)
    parser.add_argument(
        "--smiles_modality_dropout",
        type=float,
        default=0.0,
        help="Drop the entire SMILES branch for a random subset of training samples before fusion.",
    )
    parser.add_argument("--atom_mask_prob", type=float, default=0.0)
    parser.add_argument("--edge_mask_prob", type=float, default=0.0)

    parser.add_argument("--node_input_dim", type=int, default=None)
    parser.add_argument("--edge_input_dim", type=int, default=None)
    parser.add_argument("--graph_backbone", type=str, default="coatgin", choices=["gine", "gine-vn", "graphgps-gine", "coatgin"])
    parser.add_argument("--graph_hidden_dim", type=int, default=192)
    parser.add_argument("--graph_layers", type=int, default=4)
    parser.add_argument("--graph_readout", type=str, default="attn+mean+max", choices=["attn", "mean", "max", "attn+mean", "attn+max", "mean+max", "attn+mean+max"])
    parser.add_argument("--use_secondary_graph_branch", action="store_true")
    parser.add_argument("--secondary_graph_mode", type=str, default="smarts_fragments", choices=GRAPH_MODE_CHOICES)
    parser.add_argument("--secondary_node_input_dim", type=int, default=None)
    parser.add_argument("--secondary_edge_input_dim", type=int, default=None)
    parser.add_argument("--secondary_graph_backbone", type=str, default=None, choices=["gine", "gine-vn", "graphgps-gine", "coatgin", None])
    parser.add_argument("--secondary_graph_hidden_dim", type=int, default=None)
    parser.add_argument("--secondary_graph_layers", type=int, default=None)
    parser.add_argument("--secondary_graph_readout", type=str, default=None, choices=["attn", "mean", "max", "attn+mean", "attn+max", "mean+max", "attn+mean+max", None])
    parser.add_argument("--virtual_node_dropout", type=float, default=None)

    parser.add_argument("--use_unimol_branch", action="store_true", default=True)
    parser.add_argument("--disable_unimol_branch", action="store_false", dest="use_unimol_branch")
    parser.add_argument("--unimol_input_dim", type=int, default=768)
    parser.add_argument("--unimol_num_conformers", type=int, default=1)
    parser.add_argument("--descriptor_input_dim", type=int, default=DEFAULT_DESCRIPTOR_DIM)
    parser.add_argument("--descriptor_hidden_dim", type=int, default=128)
    parser.add_argument("--descriptor_out_dim", type=int, default=128)
    parser.add_argument("--use_smiles_branch", action="store_true", default=True)
    parser.add_argument("--disable_smiles_branch", action="store_false", dest="use_smiles_branch")
    parser.add_argument("--use_graph_branch", action="store_true", default=True)
    parser.add_argument("--disable_graph_branch", action="store_false", dest="use_graph_branch")
    parser.add_argument("--use_descriptor_branch", action="store_true", default=True)
    parser.add_argument("--disable_descriptor_branch", action="store_false", dest="use_descriptor_branch")
    parser.add_argument("--use_descriptor_encoder", action="store_true", default=True)
    parser.add_argument("--disable_descriptor_encoder", action="store_false", dest="use_descriptor_encoder")
    parser.add_argument("--use_fingerprint_branch", action="store_true")
    parser.add_argument("--fingerprint_branch_mode", type=str, default="combined", choices=["combined", "split"])
    parser.add_argument("--fingerprint_input_dim", type=int, default=DEFAULT_FINGERPRINT_DIM)
    parser.add_argument("--fingerprint_hidden_dim", type=int, default=512)
    parser.add_argument("--fingerprint_out_dim", type=int, default=128)
    parser.add_argument("--fingerprint_representation", type=str, default="encoder", choices=["encoder", "raw"])
    parser.add_argument(
        "--fingerprint_feature_set",
        type=str,
        default="combined",
        choices=["combined", "ecfp", "maccs", "rdk", "ecfp_maccs", "ecfp_rdk", "maccs_rdk"],
    )
    parser.add_argument("--shared_dim", type=int, default=256)
    parser.add_argument("--fusion_type", type=str, default="hierarchical", choices=["hierarchical", "gated", "gated_sum", "relational", "flat_concat"])
    parser.add_argument("--fusion_hidden_dim", type=int, default=None)
    parser.add_argument("--use_relational_unimol_pairs", action="store_true")
    parser.add_argument("--use_3d", action="store_true", default=True)
    parser.add_argument("--disable_3d", action="store_false", dest="use_3d")
    parser.add_argument("--use_prior_conditioning", action="store_true", default=True)
    parser.add_argument("--disable_prior_conditioning", action="store_false", dest="use_prior_conditioning")
    parser.add_argument("--use_fp_residual", action="store_true", default=True)
    parser.add_argument("--disable_fp_residual", action="store_false", dest="use_fp_residual")
    parser.add_argument("--fingerprint_hier_mode", type=str, default="conditioning", choices=["conditioning", "late_concat"])
    parser.add_argument("--fp_modality_dropout_p", type=float, default=0.20)
    parser.add_argument("--desc_raw_to_head", action="store_true", default=True)
    parser.add_argument("--disable_desc_raw_to_head", action="store_false", dest="desc_raw_to_head")
    parser.add_argument("--cross_modal_mode", type=str, default="vector_interaction", choices=["token_attention", "vector_interaction"])
    parser.add_argument("--three_d_fusion_mode", type=str, default="gated", choices=["gated", "concat"])
    parser.add_argument("--return_fusion_diagnostics", action="store_true", default=True)
    parser.add_argument("--disable_fusion_diagnostics", action="store_false", dest="return_fusion_diagnostics")
    parser.add_argument("--head_hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)

    args = parser.parse_args()
    if args.smiles_encoder_type == "molformer" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        pass
    elif args.smiles_encoder_type == "chemberta3" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_CHEMBERTA3_PATH
    elif args.smiles_encoder_type == "roberta_zinc_480m" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_ROBERTA_ZINC_480M_PATH
    args.use_3d = bool(args.use_3d and args.use_unimol_branch)
    default_node_dim, default_edge_dim = get_graph_feature_dims(args.graph_mode)
    if args.node_input_dim is None:
        args.node_input_dim = default_node_dim
    if args.edge_input_dim is None:
        args.edge_input_dim = default_edge_dim
    if args.use_secondary_graph_branch:
        secondary_node_dim, secondary_edge_dim = get_graph_feature_dims(args.secondary_graph_mode)
        if args.secondary_node_input_dim is None:
            args.secondary_node_input_dim = secondary_node_dim
        if args.secondary_edge_input_dim is None:
            args.secondary_edge_input_dim = secondary_edge_dim
        if args.secondary_graph_backbone is None:
            args.secondary_graph_backbone = args.graph_backbone
        if args.secondary_graph_hidden_dim is None:
            args.secondary_graph_hidden_dim = args.graph_hidden_dim
        if args.secondary_graph_layers is None:
            args.secondary_graph_layers = args.graph_layers
        if args.secondary_graph_readout is None:
            args.secondary_graph_readout = args.graph_readout

    setup_seed(args.seed)
    summary_path = os.path.join(args.output_dir, "cv5_fold_summary.tsv")
    if os.path.exists(summary_path):
        os.remove(summary_path)
    for fold in range(5):
        train_fold(fold, args)
    aggregate_cv_predictions(args.output_dir)
    if model_exposes_gates(args):
        aggregate_cv_gate_summary(args.output_dir, get_gate_modality_names(args))
    if model_exposes_hier_diagnostics(args):
        aggregate_cv_hier_summary(args.output_dir, get_hier_diagnostic_names(args))


if __name__ == "__main__":
    main()
