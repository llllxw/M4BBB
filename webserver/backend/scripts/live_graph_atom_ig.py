from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Batch, Data
from transformers import AutoTokenizer

from descriptor_features import DESCRIPTOR_NAMES
from fingerprint_features import generate_fingerprint_features
from infer import build_descriptor_map, build_graph_map, build_unimol_map
from smiles2graph import _collect_smarts_fragments, get_graph_feature_dims
from train import build_model, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Live M4BBB graph IG attribution mapped to atoms.")
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--weights_dir", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--target_sign", type=float, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ig_steps", type=int, default=24)
    parser.add_argument("--graph_mode", default="smarts_fragments")
    parser.add_argument("--graph_backbone", default="gine-vn")
    parser.add_argument("--smiles_encoder_path", required=True)
    parser.add_argument("--descriptor_stats_path", required=True)
    parser.add_argument("--unimol_cache_path", required=True)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _edge_index_tensor(edge_index):
    edge_index = np.asarray(edge_index, dtype=np.int64)
    if edge_index.size == 0:
        edge_index = edge_index.reshape(0, 2)
    return torch.tensor(edge_index, dtype=torch.long).t().contiguous()


def _edge_attr_tensor(edge_attr, edge_dim: int):
    edge_attr = np.asarray(edge_attr, dtype=np.float32)
    if edge_attr.size == 0:
        edge_attr = edge_attr.reshape(0, edge_dim)
    return torch.tensor(edge_attr, dtype=torch.float)


def build_model_args(args):
    node_input_dim, edge_input_dim = get_graph_feature_dims(args.graph_mode)
    return SimpleNamespace(
        smiles_encoder_type="molformer",
        smiles_encoder_path=args.smiles_encoder_path,
        smiles_pool="cls",
        freeze_smiles_encoder=False,
        smiles_modality_dropout=0.0,
        node_input_dim=node_input_dim,
        edge_input_dim=edge_input_dim,
        graph_backbone=args.graph_backbone,
        graph_hidden_dim=192,
        graph_layers=4,
        graph_readout="attn+mean+max",
        use_secondary_graph_branch=False,
        secondary_node_input_dim=None,
        secondary_edge_input_dim=None,
        secondary_graph_backbone=None,
        secondary_graph_hidden_dim=None,
        secondary_graph_layers=None,
        secondary_graph_readout=None,
        virtual_node_dropout=None,
        use_unimol_branch=True,
        unimol_input_dim=768,
        descriptor_input_dim=26,
        descriptor_hidden_dim=128,
        descriptor_out_dim=128,
        use_smiles_branch=True,
        use_graph_branch=True,
        use_descriptor_branch=False,
        use_descriptor_encoder=False,
        use_fingerprint_branch=True,
        fingerprint_branch_mode="combined",
        fingerprint_input_dim=4263,
        fingerprint_hidden_dim=512,
        fingerprint_out_dim=128,
        fingerprint_representation="encoder",
        fingerprint_feature_set="combined",
        shared_dim=256,
        fusion_type="flat_concat",
        fusion_hidden_dim=None,
        use_relational_unimol_pairs=False,
        use_3d=True,
        use_prior_conditioning=True,
        use_fp_residual=True,
        fingerprint_hier_mode="conditioning",
        fp_modality_dropout_p=0.20,
        desc_raw_to_head=True,
        cross_modal_mode="vector_interaction",
        three_d_fusion_mode="gated",
        return_fusion_diagnostics=False,
        head_hidden_dim=256,
        dropout=0.15,
    )


def make_data(smiles: str, tokenizer, graph_map, descriptor_map, unimol_map, fingerprint_map, args) -> Batch:
    graph = graph_map[smiles]
    descriptor = descriptor_map[smiles]
    unimol = unimol_map[smiles]
    fingerprint = fingerprint_map[smiles]
    encoded = tokenizer(
        smiles,
        padding="max_length",
        truncation=True,
        max_length=args.max_length,
        return_attention_mask=True,
    )
    c_size, features, edge_index, edge_attr, pos2d = graph
    _, edge_dim = get_graph_feature_dims(args.graph_mode)
    data = Data(
        x=torch.tensor(np.asarray(features, dtype=np.float32), dtype=torch.float),
        edge_index=_edge_index_tensor(edge_index),
        edge_attr=_edge_attr_tensor(edge_attr, edge_dim),
        pos=torch.tensor(np.asarray(pos2d, dtype=np.float32), dtype=torch.float),
        descriptor=torch.tensor(np.asarray(descriptor, dtype=np.float32), dtype=torch.float),
        unimol2=torch.tensor(np.asarray(unimol, dtype=np.float32), dtype=torch.float),
        fingerprint=torch.tensor(np.asarray(fingerprint, dtype=np.float32), dtype=torch.float),
        input_ids=torch.tensor(np.asarray(encoded["input_ids"], dtype=np.int64), dtype=torch.long).view(1, -1),
        attention_mask=torch.tensor(np.asarray(encoded["attention_mask"], dtype=np.int64), dtype=torch.long).view(1, -1),
        y=torch.FloatTensor([1.0]),
        c_size=torch.LongTensor([c_size]),
        sample_idx=torch.LongTensor([0]),
    )
    return Batch.from_data_list([data])


def forward_target_with_custom_x(model, batch, custom_x: torch.Tensor, target_sign: float) -> torch.Tensor:
    batch_step = batch.clone()
    batch_step.x = custom_x
    logits, _ = model(batch_step)
    return logits.view(-1) * target_sign


def integrated_gradients_for_graph_nodes(model, batch, target_sign: float, steps: int) -> np.ndarray:
    model.eval()
    actual_x = batch.x.detach()
    baseline_x = torch.zeros_like(actual_x)
    total_grads = torch.zeros_like(actual_x)

    for alpha in torch.linspace(0.0, 1.0, int(steps), device=actual_x.device):
        interp_x = baseline_x + alpha * (actual_x - baseline_x)
        interp_x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        target = forward_target_with_custom_x(model, batch, interp_x, target_sign=target_sign)
        grad = torch.autograd.grad(target.sum(), interp_x, retain_graph=False, create_graph=False)[0]
        total_grads += grad

    avg_grads = total_grads / float(steps)
    attrs = (actual_x - baseline_x) * avg_grads
    return attrs.sum(dim=1).detach().cpu().numpy()


def fragment_scores_to_atom_scores(smiles: str, fragment_scores: np.ndarray):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [], []
    fragments = _collect_smarts_fragments(mol)
    atom_scores = np.zeros(mol.GetNumAtoms(), dtype=float)
    atom_weights = np.zeros(mol.GetNumAtoms(), dtype=float)
    fragment_rows = []

    for node_idx, fragment in enumerate(fragments[: len(fragment_scores)]):
        score = float(fragment_scores[node_idx])
        atom_indices = [int(idx) for idx in fragment["atom_indices"]]
        if not atom_indices:
            continue
        share = score / float(len(atom_indices))
        for atom_idx in atom_indices:
            atom_scores[atom_idx] += share
            atom_weights[atom_idx] += 1.0
        fragment_rows.append(
            {
                "node_index": int(node_idx),
                "pattern_name": str(fragment["pattern_name"]),
                "atom_indices": atom_indices,
                "score": score,
            }
        )

    nonzero = atom_weights > 0
    atom_scores[nonzero] = atom_scores[nonzero] / atom_weights[nonzero]
    max_abs = max(float(np.max(np.abs(atom_scores))) if atom_scores.size else 0.0, 1e-8)
    normalized = atom_scores / max_abs
    return [
        {"atom_index": int(idx), "score": float(score)}
        for idx, score in enumerate(normalized.tolist())
    ], fragment_rows


def main():
    args = parse_args()
    setup_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.smiles_encoder_path, trust_remote_code=True, local_files_only=True)
    graph_map, graph_skipped = build_graph_map([args.smiles], args.graph_mode)
    if graph_skipped:
        raise RuntimeError(f"Failed to build graph: {graph_skipped}")
    descriptor_map, descriptor_skipped = build_descriptor_map([args.smiles], args.descriptor_stats_path, list(DESCRIPTOR_NAMES))
    if descriptor_skipped:
        raise RuntimeError(f"Failed to build descriptor: {descriptor_skipped}")
    unimol_args = SimpleNamespace(
        output_dir=str(Path(args.output_json).parent),
        use_proxy_unimol=False,
        unimol_cache_path=args.unimol_cache_path,
        unimol_model_name="unimolv2",
        unimol_model_size="84m",
        unimol_batch_size=32,
        unimol_chunk_size=256,
        unimol_remove_hs=False,
        unimol_use_gpu=None,
        unimol_use_ddp=False,
        unimol_num_conformers=1,
        unimol_conformer_seed=42,
        save_generated_unimol_cache=False,
        unimol_input_dim=768,
    )
    unimol_map, unimol_skipped = build_unimol_map([args.smiles], unimol_args)
    if unimol_skipped:
        raise RuntimeError(f"Failed to build UniMol embedding: {unimol_skipped}")
    fingerprint_map = generate_fingerprint_features([args.smiles])

    batch = make_data(args.smiles, tokenizer, graph_map, descriptor_map, unimol_map, fingerprint_map, args).to(device)
    model = build_model(build_model_args(args)).to(device)
    checkpoint_path = os.path.join(args.weights_dir, f"brainpen_fold_{int(args.fold)}.pt")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
    model.eval()

    fragment_scores = integrated_gradients_for_graph_nodes(
        model=model,
        batch=batch,
        target_sign=float(args.target_sign),
        steps=int(args.ig_steps),
    )
    atom_scores, fragment_rows = fragment_scores_to_atom_scores(args.smiles, fragment_scores)

    output = {
        "smiles": args.smiles,
        "fold": int(args.fold),
        "target_sign": float(args.target_sign),
        "ig_steps": int(args.ig_steps),
        "atom_scores": atom_scores,
        "fragment_scores": fragment_rows,
        "note": "Final model uses SMARTS-fragment graph nodes; graph IG scores are mapped to atoms by fragment atom coverage.",
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False)


if __name__ == "__main__":
    main()
