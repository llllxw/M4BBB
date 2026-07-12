from __future__ import annotations

import argparse
import csv
import os
import pickle
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from transformers import AutoTokenizer

from descriptor_features import (
    DESCRIPTOR_NAMES,
    apply_standardizer,
    compute_descriptor_vector,
    load_descriptor_stats,
)
from fingerprint_features import DEFAULT_FINGERPRINT_DIM, generate_fingerprint_features
from metric import accuracy, ap_score, bacc_score, f1_score, kappa, mcc_score, precision, recall, roc_auc
from model import DEFAULT_CHEMBERTA3_PATH, DEFAULT_DESCRIPTOR_DIM, DEFAULT_MOLFORMER_PATH, DEFAULT_ROBERTA_ZINC_480M_PATH
from preprocess import DEFAULT_MAX_LENGTH
from real_unimol_features import (
    generate_real_unimol_embeddings,
    load_real_unimol_embeddings,
    read_csv_with_fallback,
)
from smiles2graph import GRAPH_MODE_CHOICES, build_graph_from_smile, get_graph_feature_dims
from train import build_model, get_gate_modality_names, setup_seed
from unimol2_features import generate_unimol2_proxy_embeddings, load_unimol2_embeddings


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_EMBED_DIR = os.path.join(BASE_DIR, "data", "embeddings_pre_new36")
DEFAULT_DESCRIPTOR_STATS = os.path.join(DEFAULT_EMBED_DIR, "rdkit_descriptors_stats.pkl")
LEGACY_DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "FormalCharge",
    "NumAromaticRings",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run 5-fold ensemble inference for BrainPenetrationNet.")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument("--id_col", type=str, default="ID")
    parser.add_argument("--smiles_col", type=str, default="SMILES")
    parser.add_argument("--label_col", type=str, default="Label")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--smiles_tta_views", type=int, default=1)
    parser.add_argument("--smiles_tta_seed", type=int, default=42)

    parser.add_argument("--smiles_encoder_type", type=str, default="molformer", choices=["molformer", "chemberta3", "roberta_zinc_480m"])
    parser.add_argument("--smiles_encoder_path", type=str, default=DEFAULT_MOLFORMER_PATH)
    parser.add_argument("--smiles_pool", type=str, default="cls", choices=["cls", "mean", "pooler"])
    parser.add_argument("--freeze_smiles_encoder", action="store_true")

    parser.add_argument("--graph_mode", type=str, default="atom", choices=GRAPH_MODE_CHOICES)
    parser.add_argument("--node_input_dim", type=int, default=None)
    parser.add_argument("--edge_input_dim", type=int, default=None)
    parser.add_argument("--graph_backbone", type=str, default="coatgin", choices=["gine", "gine-vn", "graphgps-gine", "coatgin"])
    parser.add_argument("--graph_hidden_dim", type=int, default=192)
    parser.add_argument("--graph_layers", type=int, default=4)
    parser.add_argument(
        "--graph_readout",
        type=str,
        default="attn+mean+max",
        choices=["attn", "mean", "max", "attn+mean", "attn+max", "mean+max", "attn+mean+max"],
    )
    parser.add_argument("--virtual_node_dropout", type=float, default=None)

    parser.add_argument("--unimol_input_dim", type=int, default=768)
    parser.add_argument("--descriptor_input_dim", type=int, default=DEFAULT_DESCRIPTOR_DIM)
    parser.add_argument("--descriptor_hidden_dim", type=int, default=128)
    parser.add_argument("--descriptor_out_dim", type=int, default=128)
    parser.add_argument("--shared_dim", type=int, default=256)
    parser.add_argument(
        "--fusion_type",
        type=str,
        default="hierarchical",
        choices=["hierarchical", "gated", "gated_sum", "relational", "flat_concat"],
    )
    parser.add_argument("--fusion_hidden_dim", type=int, default=None)
    parser.add_argument("--use_relational_unimol_pairs", action="store_true")
    parser.add_argument("--use_secondary_graph_branch", action="store_true")
    parser.add_argument("--secondary_graph_mode", type=str, default="smarts_fragments", choices=GRAPH_MODE_CHOICES)
    parser.add_argument("--secondary_node_input_dim", type=int, default=None)
    parser.add_argument("--secondary_edge_input_dim", type=int, default=None)
    parser.add_argument("--secondary_graph_backbone", type=str, default=None, choices=["gine", "gine-vn", "graphgps-gine", "coatgin", None])
    parser.add_argument("--secondary_graph_hidden_dim", type=int, default=None)
    parser.add_argument("--secondary_graph_layers", type=int, default=None)
    parser.add_argument("--secondary_graph_readout", type=str, default=None, choices=["attn", "mean", "max", "attn+mean", "attn+max", "mean+max", "attn+mean+max", None])
    parser.add_argument("--use_unimol_branch", action="store_true", default=True)
    parser.add_argument("--disable_unimol_branch", action="store_false", dest="use_unimol_branch")
    parser.add_argument("--use_smiles_branch", action="store_true", default=True)
    parser.add_argument("--disable_smiles_branch", action="store_false", dest="use_smiles_branch")
    parser.add_argument("--use_graph_branch", action="store_true", default=True)
    parser.add_argument("--disable_graph_branch", action="store_false", dest="use_graph_branch")
    parser.add_argument("--use_descriptor_branch", action="store_true", default=True)
    parser.add_argument("--disable_descriptor_branch", action="store_false", dest="use_descriptor_branch")
    parser.add_argument("--use_descriptor_encoder", action="store_true", default=True)
    parser.add_argument("--disable_descriptor_encoder", action="store_false", dest="use_descriptor_encoder")
    parser.add_argument("--use_3d", action="store_true", default=True)
    parser.add_argument("--disable_3d", action="store_false", dest="use_3d")
    parser.add_argument("--use_prior_conditioning", action="store_true", default=True)
    parser.add_argument("--disable_prior_conditioning", action="store_false", dest="use_prior_conditioning")
    parser.add_argument("--use_fp_residual", action="store_true", default=True)
    parser.add_argument("--disable_fp_residual", action="store_false", dest="use_fp_residual")
    parser.add_argument("--fp_modality_dropout_p", type=float, default=0.20)
    parser.add_argument("--desc_raw_to_head", action="store_true", default=True)
    parser.add_argument("--disable_desc_raw_to_head", action="store_false", dest="desc_raw_to_head")
    parser.add_argument("--cross_modal_mode", type=str, default="vector_interaction", choices=["token_attention", "vector_interaction"])
    parser.add_argument("--return_fusion_diagnostics", action="store_true", default=True)
    parser.add_argument("--disable_fusion_diagnostics", action="store_false", dest="return_fusion_diagnostics")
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
    parser.add_argument("--fingerprint_hier_mode", type=str, default="conditioning", choices=["conditioning", "late_concat"])
    parser.add_argument("--three_d_fusion_mode", type=str, default="gated", choices=["gated", "concat"])
    parser.add_argument("--head_hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)

    parser.add_argument("--use_proxy_unimol", action="store_true")
    parser.add_argument("--unimol_model_name", type=str, default="unimolv2", choices=["unimolv1", "unimolv2"])
    parser.add_argument("--unimol_model_size", type=str, default="84m", choices=["84m", "164m", "310m", "570m", "1.1B"])
    parser.add_argument("--unimol_batch_size", type=int, default=32)
    parser.add_argument("--unimol_chunk_size", type=int, default=256)
    parser.add_argument("--unimol_num_conformers", type=int, default=1)
    parser.add_argument("--unimol_conformer_seed", type=int, default=42)
    parser.add_argument("--unimol_use_gpu", type=str, default=None)
    parser.add_argument("--unimol_use_ddp", action="store_true")
    parser.add_argument("--unimol_remove_hs", action="store_true")
    parser.add_argument("--unimol_cache_path", type=str, default=None)
    parser.add_argument("--save_generated_unimol_cache", action="store_true")

    parser.add_argument("--descriptor_stats_path", type=str, default=DEFAULT_DESCRIPTOR_STATS)
    return parser.parse_args()


def model_exposes_gates(args) -> bool:
    return getattr(args, "fusion_type", "hierarchical") in {"gated", "gated_sum"}


def canonicalize_smiles_list(smiles_list: Iterable[str]) -> List[str]:
    seen = set()
    unique_smiles = []
    for smile in smiles_list:
        if smile in seen:
            continue
        seen.add(smile)
        unique_smiles.append(smile)
    return unique_smiles


def generate_smiles_views(smile: str, num_views: int, seed: int) -> List[str]:
    if num_views <= 1:
        return [smile]

    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return [smile]

    views = [smile]
    seen = {smile}
    rng = np.random.default_rng(seed)
    max_attempts = max(num_views * 8, 16)
    for offset in range(max_attempts):
        try:
            atom_order = [int(idx) for idx in rng.permutation(mol.GetNumAtoms()).tolist()]
            randomized_mol = Chem.RenumberAtoms(mol, atom_order)
            randomized = Chem.MolToSmiles(
                randomized_mol,
                canonical=False,
                isomericSmiles=True,
            )
        except Exception:
            randomized = smile
        if randomized not in seen:
            seen.add(randomized)
            views.append(randomized)
        if len(views) >= num_views:
            break

    return views


def tokenize_smiles(smiles_list: Iterable[str], model_name_or_path: str, max_length: int) -> Dict[str, Dict[str, List[int]]]:
    unique_smiles = canonicalize_smiles_list(smiles_list)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    encoded = tokenizer(
        unique_smiles,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
    )
    return {
        smile: {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        for smile, input_ids, attention_mask in zip(
            unique_smiles,
            encoded["input_ids"],
            encoded["attention_mask"],
        )
    }


def tokenize_smiles_views(
    sample_to_views: Dict[int, List[str]],
    model_name_or_path: str,
    max_length: int,
) -> Dict[str, Dict[str, List[int]]]:
    all_views = []
    for views in sample_to_views.values():
        all_views.extend(views)
    return tokenize_smiles(all_views, model_name_or_path, max_length)


def build_graph_map(smiles_list: Iterable[str], graph_mode: str) -> Tuple[Dict[str, tuple], List[Tuple[int, str, str]]]:
    graph_map = {}
    skipped = []
    for row_idx, smile in enumerate(smiles_list):
        if smile in graph_map:
            continue
        try:
            graph_map[smile] = build_graph_from_smile(smile, graph_mode=graph_mode)
        except Exception as error:
            skipped.append((row_idx, smile, f"graph: {error}"))
    return graph_map, skipped


def build_descriptor_map(
    smiles_list: Iterable[str],
    stats_path: str,
    descriptor_names: List[str],
) -> Tuple[Dict[str, np.ndarray], List[Tuple[int, str, str]]]:
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Missing descriptor stats file: {stats_path}. "
            "Use the stats generated by training preprocessing so inference uses the same scaling."
        )

    stats = load_descriptor_stats(stats_path)
    name_to_index = {name: idx for idx, name in enumerate(DESCRIPTOR_NAMES)}
    target_indices = [name_to_index[name] for name in descriptor_names]
    raw_feature_map = {}
    skipped = []
    for row_idx, smile in enumerate(smiles_list):
        if smile in raw_feature_map:
            continue
        try:
            full_vector = compute_descriptor_vector(smile)
            raw_feature_map[smile] = full_vector[target_indices]
        except Exception as error:
            skipped.append((row_idx, smile, f"descriptor: {error}"))

    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if len(mean) == len(DESCRIPTOR_NAMES):
        selected_stats = {
            "mean": mean[target_indices],
            "std": std[target_indices],
        }
    elif len(mean) == len(descriptor_names):
        selected_stats = {
            "mean": mean,
            "std": std,
        }
    else:
        raise ValueError(
            f"Descriptor stats width {len(mean)} is incompatible with the requested descriptor profile "
            f"of width {len(descriptor_names)}."
        )

    return apply_standardizer(raw_feature_map, selected_stats), skipped


def infer_descriptor_profile(weights_path: str) -> List[str]:
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    layernorm_weight = state_dict.get("descriptor_encoder.net.0.weight")
    if layernorm_weight is None:
        raise KeyError(
            f"Checkpoint {weights_path} is missing `descriptor_encoder.net.0.weight`; "
            "cannot infer descriptor width."
        )

    descriptor_dim = int(layernorm_weight.shape[0])
    if descriptor_dim == len(DESCRIPTOR_NAMES):
        return list(DESCRIPTOR_NAMES)
    if descriptor_dim == len(LEGACY_DESCRIPTOR_NAMES):
        return list(LEGACY_DESCRIPTOR_NAMES)
    raise ValueError(
        f"Unsupported descriptor width inferred from checkpoint: {descriptor_dim}. "
        f"Known widths are {len(LEGACY_DESCRIPTOR_NAMES)} and {len(DESCRIPTOR_NAMES)}."
    )


def validate_descriptor_profiles(weight_paths: List[str]) -> List[str]:
    profiles = [infer_descriptor_profile(path) for path in weight_paths]
    widths = {len(profile) for profile in profiles}
    if len(widths) != 1:
        raise ValueError(
            f"Found inconsistent descriptor widths across checkpoints: {sorted(widths)}. "
            "Use a weights directory where all fold checkpoints come from the same experiment."
        )
    return profiles[0]


def _default_unimol_cache_path(args) -> str:
    if args.use_proxy_unimol:
        return os.path.join(DEFAULT_EMBED_DIR, "unimol2_proxy_embeddings.pkl")
    suffix = f"_conf{args.unimol_num_conformers}" if args.unimol_num_conformers > 1 else ""
    return os.path.join(
        DEFAULT_EMBED_DIR,
        f"{args.unimol_model_name}_{args.unimol_model_size}_embeddings{suffix}.pkl",
    )


def _load_unimol_cache(path: str, use_proxy: bool) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        return {}
    return load_unimol2_embeddings(path) if use_proxy else load_real_unimol_embeddings(path)


def _save_unimol_cache(path: str, embedding_map: Dict[str, np.ndarray]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(embedding_map, handle)


def build_unimol_map(smiles_list: Iterable[str], args) -> Tuple[Dict[str, np.ndarray], List[Tuple[int, str, str]]]:
    unique_smiles = canonicalize_smiles_list(smiles_list)
    cache_path = args.unimol_cache_path or _default_unimol_cache_path(args)
    embedding_map = _load_unimol_cache(cache_path, args.use_proxy_unimol)
    pending_smiles = [smile for smile in unique_smiles if smile not in embedding_map]

    if pending_smiles:
        if args.use_proxy_unimol:
            generated = generate_unimol2_proxy_embeddings(pending_smiles, output_dim=args.unimol_input_dim)
        else:
            generated = generate_real_unimol_embeddings(
                pending_smiles,
                model_name=args.unimol_model_name,
                model_size=args.unimol_model_size,
                batch_size=args.unimol_batch_size,
                chunk_size=args.unimol_chunk_size,
                remove_hs=args.unimol_remove_hs,
                use_gpu=args.unimol_use_gpu,
                use_ddp=args.unimol_use_ddp,
                num_conformers=args.unimol_num_conformers,
                conformer_seed=args.unimol_conformer_seed,
            )
        embedding_map.update(generated)
        if args.save_generated_unimol_cache:
            save_path = cache_path if args.unimol_cache_path else os.path.join(args.output_dir, os.path.basename(cache_path))
            _save_unimol_cache(save_path, embedding_map)

    missing = [(row_idx, smile, "unimol: missing embedding") for row_idx, smile in enumerate(smiles_list) if smile not in embedding_map]
    return embedding_map, missing


def _to_edge_index_tensor(edge_index):
    edge_index = np.array(edge_index, dtype=np.int64)
    if edge_index.size == 0:
        edge_index = edge_index.reshape(0, 2)
    return torch.tensor(edge_index, dtype=torch.long).t().contiguous()


def _to_edge_attr_tensor(edge_attr, edge_dim: int):
    if edge_attr is None:
        return torch.zeros((0, edge_dim), dtype=torch.float)
    edge_attr = np.array(edge_attr, dtype=np.float32)
    if edge_attr.size == 0:
        edge_attr = edge_attr.reshape(0, edge_dim)
    return torch.tensor(edge_attr, dtype=torch.float)


def _token_tensors(tokenized_smiles):
    input_ids = torch.tensor(np.array(tokenized_smiles["input_ids"], dtype=np.int64), dtype=torch.long).view(1, -1)
    attention_mask = torch.tensor(np.array(tokenized_smiles["attention_mask"], dtype=np.int64), dtype=torch.long).view(1, -1)
    return input_ids, attention_mask


def build_data_list(df, args):
    smiles_list = df[args.smiles_col].astype(str).tolist()
    sample_to_smiles_views = {
        sample_idx: generate_smiles_views(smile, args.smiles_tta_views, args.smiles_tta_seed + sample_idx)
        for sample_idx, smile in enumerate(smiles_list)
    }
    token_map = tokenize_smiles_views(sample_to_smiles_views, args.smiles_encoder_path, args.max_length)
    graph_map, graph_skipped = build_graph_map(smiles_list, graph_mode=args.graph_mode)
    descriptor_map, descriptor_skipped = build_descriptor_map(
        smiles_list,
        args.descriptor_stats_path,
        args.descriptor_profile_names,
    )
    if args.use_unimol_branch and args.use_3d:
        unimol_map, unimol_skipped = build_unimol_map(smiles_list, args)
    else:
        unimol_map, unimol_skipped = {}, []
    fingerprint_map = generate_fingerprint_features(smiles_list) if args.use_fingerprint_branch else {}

    skipped_by_smile = {}
    for row_idx, smile, reason in graph_skipped + descriptor_skipped + unimol_skipped:
        skipped_by_smile.setdefault(smile, set()).add(reason)

    data_list = []
    kept_rows = []
    skipped_rows = []
    has_label = args.label_col in df.columns

    for sample_idx, row in df.reset_index(drop=True).iterrows():
        smile = str(row[args.smiles_col])
        graph = graph_map.get(smile)
        smiles_views = sample_to_smiles_views.get(sample_idx, [smile])
        descriptor = descriptor_map.get(smile)
        unimol = unimol_map.get(smile)
        fingerprint = fingerprint_map.get(smile) if args.use_fingerprint_branch else None

        missing = []
        if graph is None:
            missing.append("graph")
        if descriptor is None:
            missing.append("descriptor")
        if args.use_unimol_branch and args.use_3d and unimol is None:
            missing.append("unimol")
        if args.use_fingerprint_branch and fingerprint is None:
            missing.append("fingerprint")
        if not smiles_views:
            missing.append("smiles_tta_views")

        if missing:
            skipped_rows.append(
                {
                    "sample_idx": sample_idx,
                    "input_id": row[args.id_col] if args.id_col in df.columns else sample_idx,
                    "smiles": smile,
                    "reason": "; ".join(sorted(skipped_by_smile.get(smile, set()) | set(missing))),
                }
            )
            continue

        if args.use_unimol_branch and args.use_3d:
            if isinstance(unimol, (list, tuple)):
                unimol_views = [np.asarray(view, dtype=np.float32) for view in unimol]
            else:
                unimol_array = np.asarray(unimol, dtype=np.float32)
                if unimol_array.ndim == 2:
                    unimol_views = [np.asarray(view, dtype=np.float32) for view in unimol_array]
                else:
                    unimol_views = [unimol_array]
        else:
            unimol_views = [None]

        c_size, features, edge_index, edge_attr, pos2d = graph
        row_dict = row.to_dict()
        row_dict["_sample_idx"] = sample_idx
        row_dict["_num_views"] = len(smiles_views) * len(unimol_views)
        row_dict["_num_smiles_views"] = len(smiles_views)
        row_dict["_num_unimol_views"] = len(unimol_views)
        kept_rows.append(row_dict)
        for smiles_view_idx, view_smile in enumerate(smiles_views):
            tokens = token_map.get(view_smile)
            if tokens is None:
                continue
            input_ids, attention_mask = _token_tensors(tokens)
            for conformer_idx, unimol_view in enumerate(unimol_views):
                data = Data(
                    x=torch.tensor(np.array(features, dtype=np.float32), dtype=torch.float),
                    edge_index=_to_edge_index_tensor(edge_index),
                    edge_attr=_to_edge_attr_tensor(edge_attr, args.edge_input_dim),
                    pos=torch.tensor(np.array(pos2d, dtype=np.float32), dtype=torch.float),
                    descriptor=torch.tensor(np.array(descriptor, dtype=np.float32), dtype=torch.float),
                    c_size=torch.LongTensor([c_size]),
                    sample_idx=torch.LongTensor([sample_idx]),
                    view_idx=torch.LongTensor([smiles_view_idx]),
                    conformer_idx=torch.LongTensor([conformer_idx]),
                )
                if unimol_view is not None:
                    data.unimol2 = torch.tensor(np.array(unimol_view, dtype=np.float32), dtype=torch.float)
                if fingerprint is not None:
                    data.fingerprint = torch.tensor(np.array(fingerprint, dtype=np.float32), dtype=torch.float)
                data.input_ids = input_ids.clone()
                data.attention_mask = attention_mask.clone()
                if has_label:
                    data.y = torch.FloatTensor([float(row[args.label_col])])
                data_list.append(data)

    return data_list, kept_rows, skipped_rows, has_label


def predict_scores(model, data_loader, device, collect_gates: bool = True) -> Tuple[Dict[int, List[float]], Optional[Dict[int, List[np.ndarray]]]]:
    model.eval()
    score_map = defaultdict(list)
    gate_map = defaultdict(list) if collect_gates else None
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            logits, _ = model(batch)
            probs = torch.sigmoid(logits).view(-1).cpu().numpy()
            sample_idx = batch.sample_idx.view(-1).cpu().numpy()
            if collect_gates:
                gate_weights = getattr(model, "last_gate_weights", None)
                if gate_weights is None:
                    raise RuntimeError("Model did not expose gate weights during inference.")
                gates = gate_weights.detach().cpu().numpy()
                for idx, prob, gate in zip(sample_idx, probs, gates):
                    score_map[int(idx)].append(float(prob))
                    gate_map[int(idx)].append(np.asarray(gate, dtype=float))
            else:
                for idx, prob in zip(sample_idx, probs):
                    score_map[int(idx)].append(float(prob))
    return dict(score_map), (dict(gate_map) if gate_map is not None else None)


def average_view_scores(score_map: Dict[int, List[float]]) -> Dict[int, float]:
    return {
        sample_idx: float(np.mean(scores))
        for sample_idx, scores in score_map.items()
    }


def average_view_gates(gate_map: Dict[int, List[np.ndarray]]) -> Dict[int, np.ndarray]:
    return {
        sample_idx: np.mean(np.stack(gates, axis=0), axis=0)
        for sample_idx, gates in gate_map.items()
    }


def summarize_view_counts(rows: List[dict], per_fold_view_scores: List[Dict[int, List[float]]]) -> List[dict]:
    summary = []
    for row in rows:
        sample_idx = int(row["_sample_idx"])
        counts = [len(score_map.get(sample_idx, [])) for score_map in per_fold_view_scores]
        summary.append(
            {
                "sample_idx": sample_idx,
                "input_id": row.get("ID", sample_idx),
                "smiles": row.get("SMILES", ""),
                "requested_views": int(row.get("_num_views", 1)),
                "min_views_used": int(min(counts)) if counts else 0,
                "max_views_used": int(max(counts)) if counts else 0,
            }
        )
    return summary


def write_tta_summary(path: str, rows: List[dict], per_fold_view_scores: List[Dict[int, List[float]]], id_col: str, smiles_col: str):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_idx",
                "input_id",
                "smiles",
                "requested_views",
                "requested_smiles_views",
                "requested_unimol_views",
                "min_views_used",
                "max_views_used",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for row in rows:
            sample_idx = int(row["_sample_idx"])
            counts = [len(score_map.get(sample_idx, [])) for score_map in per_fold_view_scores]
            writer.writerow(
                {
                    "sample_idx": sample_idx,
                    "input_id": row.get(id_col, sample_idx),
                    "smiles": row.get(smiles_col, ""),
                    "requested_views": int(row.get("_num_views", 1)),
                    "requested_smiles_views": int(row.get("_num_smiles_views", 1)),
                    "requested_unimol_views": int(row.get("_num_unimol_views", 1)),
                    "min_views_used": int(min(counts)) if counts else 0,
                    "max_views_used": int(max(counts)) if counts else 0,
                }
            )


def write_skipped_rows(path: str, rows: List[dict]):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_idx", "input_id", "smiles", "reason"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_prediction_table(
    path: str,
    rows: List[dict],
    per_fold_scores: List[Dict[int, float]],
    per_fold_gates: Optional[List[Dict[int, np.ndarray]]],
    modality_names: Optional[Tuple[str, ...]],
    threshold: float,
    id_col: str,
    smiles_col: str,
    label_col: Optional[str] = None,
):
    fieldnames = ["sample_idx", "input_id", "smiles"]
    if label_col is not None:
        fieldnames.append("y_true")
    fieldnames.extend([f"fold{idx}_prob" for idx in range(len(per_fold_scores))])
    fieldnames.extend(["mean_prob", "std_prob", "pred_label"])
    if per_fold_gates is not None and modality_names is not None:
        fieldnames.extend([f"gate_{name}" for name in modality_names])

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            sample_idx = int(row["_sample_idx"])
            fold_probs = [float(score_map[sample_idx]) for score_map in per_fold_scores]
            mean_prob = float(np.mean(fold_probs))
            std_prob = float(np.std(fold_probs))
            output_row = {
                "sample_idx": sample_idx,
                "input_id": row.get(id_col, sample_idx),
                "smiles": row.get(smiles_col, ""),
                "mean_prob": mean_prob,
                "std_prob": std_prob,
                "pred_label": int(mean_prob >= threshold),
            }
            if label_col is not None:
                output_row["y_true"] = float(row[label_col])
            for fold_idx, prob in enumerate(fold_probs):
                output_row[f"fold{fold_idx}_prob"] = prob
            if per_fold_gates is not None and modality_names is not None:
                fold_gates = [np.asarray(gate_map[sample_idx], dtype=float) for gate_map in per_fold_gates]
                mean_gate = np.mean(np.stack(fold_gates, axis=0), axis=0)
                for name, gate in zip(modality_names, mean_gate):
                    output_row[f"gate_{name}"] = float(gate)
            writer.writerow(output_row)


def write_gate_summary(path: str, rows: List[dict], per_fold_scores: List[Dict[int, float]], per_fold_gates: List[Dict[int, np.ndarray]], modality_names: Tuple[str, ...], label_col: Optional[str] = None):
    summary_rows = []
    merged_rows = []
    for row in rows:
        sample_idx = int(row["_sample_idx"])
        fold_probs = [float(score_map[sample_idx]) for score_map in per_fold_scores]
        fold_gates = [np.asarray(gate_map[sample_idx], dtype=float) for gate_map in per_fold_gates]
        merged = {
            "y_score": float(np.mean(fold_probs)),
            "y_pred": int(np.mean(fold_probs) >= 0.5),
        }
        if label_col is not None:
            merged["y_true"] = float(row[label_col])
        mean_gate = np.mean(np.stack(fold_gates, axis=0), axis=0)
        for name, gate in zip(modality_names, mean_gate):
            merged[f"gate_{name}"] = float(gate)
        merged_rows.append(merged)

    groups = {"overall": merged_rows}
    if label_col is not None:
        groups["label_0"] = [row for row in merged_rows if row["y_true"] < 0.5]
        groups["label_1"] = [row for row in merged_rows if row["y_true"] >= 0.5]
        groups["correct"] = [row for row in merged_rows if row["y_pred"] == int(round(row["y_true"]))]
        groups["incorrect"] = [row for row in merged_rows if row["y_pred"] != int(round(row["y_true"]))]

    for scope, subset in groups.items():
        if not subset:
            continue
        summary = {
            "scope": scope,
            "count": len(subset),
            "mean_y_score": float(np.mean([row["y_score"] for row in subset])),
        }
        if label_col is not None:
            summary["mean_y_true"] = float(np.mean([row["y_true"] for row in subset]))
        for name in modality_names:
            summary[f"mean_gate_{name}"] = float(np.mean([row[f"gate_{name}"] for row in subset]))
        summary_rows.append(summary)

    fieldnames = ["scope", "count", "mean_y_score"]
    if label_col is not None:
        fieldnames.append("mean_y_true")
    fieldnames.extend([f"mean_gate_{name}" for name in modality_names])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)


def write_metrics(path: str, rows: List[dict], per_fold_scores: List[Dict[int, float]], label_col: str):
    y_true = np.array([float(row[label_col]) for row in rows], dtype=float)
    metric_rows = []

    for fold_idx, score_map in enumerate(per_fold_scores):
        y_score = np.array([float(score_map[int(row["_sample_idx"])]) for row in rows], dtype=float)
        metric_rows.append(
            {
                "scope": f"fold{fold_idx}",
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
        )

    ensemble_score = np.array(
        [
            np.mean([float(score_map[int(row["_sample_idx"])]) for score_map in per_fold_scores])
            for row in rows
        ],
        dtype=float,
    )
    metric_rows.append(
        {
            "scope": "ensemble_mean",
            "ACC": accuracy(ensemble_score, y_true),
            "Prec": precision(ensemble_score, y_true),
            "Rec": recall(ensemble_score, y_true),
            "F1": f1_score(ensemble_score, y_true),
            "BACC": bacc_score(ensemble_score, y_true),
            "roc_auc": roc_auc(ensemble_score, y_true),
            "mcc": mcc_score(ensemble_score, y_true),
            "kappa": kappa(ensemble_score, y_true),
            "ap": ap_score(ensemble_score, y_true),
        }
    )

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scope", "ACC", "Prec", "Rec", "F1", "BACC", "roc_auc", "mcc", "kappa", "ap"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(metric_rows)


def resolve_weight_paths(weights_dir: str, num_folds: int) -> List[str]:
    paths = [os.path.join(weights_dir, f"brainpen_fold_{fold_idx}.pt") for fold_idx in range(num_folds)]
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing fold checkpoint(s): " + ", ".join(missing)
        )
    return paths


def main():
    args = parse_args()
    if args.smiles_encoder_type == "chemberta3" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_CHEMBERTA3_PATH
    elif args.smiles_encoder_type == "roberta_zinc_480m" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_ROBERTA_ZINC_480M_PATH
    args.use_3d = bool(args.use_3d and args.use_unimol_branch)
    os.makedirs(args.output_dir, exist_ok=True)
    setup_seed(args.seed)
    default_node_dim, default_edge_dim = get_graph_feature_dims(args.graph_mode)
    if args.node_input_dim is None:
        args.node_input_dim = default_node_dim
    if args.edge_input_dim is None:
        args.edge_input_dim = default_edge_dim
    weight_paths = resolve_weight_paths(args.weights_dir, args.num_folds)
    if args.use_descriptor_branch and args.use_descriptor_encoder:
        args.descriptor_profile_names = validate_descriptor_profiles(weight_paths)
    else:
        args.descriptor_profile_names = list(DESCRIPTOR_NAMES)
    args.descriptor_input_dim = len(args.descriptor_profile_names)
    print(f"Using descriptor profile width {args.descriptor_input_dim} for inference")

    df = read_csv_with_fallback(args.input_csv)
    if args.smiles_col not in df.columns:
        raise KeyError(f"Input CSV is missing required column: {args.smiles_col}")

    if args.id_col not in df.columns:
        df = df.copy()
        df[args.id_col] = np.arange(len(df))

    data_list, kept_rows, skipped_rows, has_label = build_data_list(df, args)
    if not data_list:
        raise RuntimeError("No valid inference samples were built. Check the skipped rows report for details.")

    write_skipped_rows(os.path.join(args.output_dir, "inference_skipped.tsv"), skipped_rows)
    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    per_fold_view_scores = []
    per_fold_view_gates = []
    per_fold_scores = []
    per_fold_gates = []
    collect_gates = model_exposes_gates(args)
    gate_modality_names = get_gate_modality_names(args) if collect_gates else None
    for fold_idx, weights_path in enumerate(weight_paths):
        model = build_model(args).to(device)
        try:
            model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=False))
        except RuntimeError as error:
            raise RuntimeError(
                f"Failed to load checkpoint {weights_path}. "
                f"The checkpoint may be incompatible with fusion_type={args.fusion_type!r} "
                "or the active branch flags. For legacy checkpoints, try "
                "`--fusion_type gated_sum` and match the original modality settings."
            ) from error
        view_score_map, view_gate_map = predict_scores(model, loader, device, collect_gates=collect_gates)
        score_map = average_view_scores(view_score_map)
        gate_map = average_view_gates(view_gate_map) if view_gate_map is not None else None
        if len(score_map) != len(kept_rows):
            raise RuntimeError(
                f"Fold {fold_idx} produced {len(score_map)} predictions for {len(kept_rows)} samples."
            )
        per_fold_view_scores.append(view_score_map)
        if view_gate_map is not None:
            per_fold_view_gates.append(view_gate_map)
        per_fold_scores.append(score_map)
        if gate_map is not None:
            per_fold_gates.append(gate_map)

    predictions_path = os.path.join(args.output_dir, "ensemble_predictions.tsv")
    if collect_gates:
        write_prediction_table(
            predictions_path,
            kept_rows,
            per_fold_scores,
            per_fold_gates,
            gate_modality_names,
            threshold=args.threshold,
            id_col=args.id_col,
            smiles_col=args.smiles_col,
            label_col=args.label_col if has_label else None,
        )
    else:
        write_prediction_table(
            predictions_path,
            kept_rows,
            per_fold_scores,
            None,
            None,
            threshold=args.threshold,
            id_col=args.id_col,
            smiles_col=args.smiles_col,
            label_col=args.label_col if has_label else None,
        )
    if args.smiles_tta_views > 1 or args.unimol_num_conformers > 1:
        tta_summary_path = os.path.join(args.output_dir, "smiles_tta_summary.tsv")
        write_tta_summary(tta_summary_path, kept_rows, per_fold_view_scores, args.id_col, args.smiles_col)
        print(f"Saved SMILES TTA summary to {tta_summary_path}")

    if collect_gates:
        gate_summary_path = os.path.join(args.output_dir, "ensemble_gate_summary.tsv")
        write_gate_summary(gate_summary_path, kept_rows, per_fold_scores, per_fold_gates, gate_modality_names, args.label_col if has_label else None)
        print(f"Saved ensemble gate summary to {gate_summary_path}")

    if has_label:
        metrics_path = os.path.join(args.output_dir, "ensemble_metrics.tsv")
        write_metrics(metrics_path, kept_rows, per_fold_scores, args.label_col)
        print(f"Saved ensemble metrics to {metrics_path}")

    print(f"Saved ensemble predictions to {predictions_path}")
    if skipped_rows:
        print(f"Skipped {len(skipped_rows)} rows. See {os.path.join(args.output_dir, 'inference_skipped.tsv')}")


if __name__ == "__main__":
    main()
