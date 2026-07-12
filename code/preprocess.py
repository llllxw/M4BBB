from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from transformers import AutoTokenizer

from descriptor_features import DESCRIPTOR_NAMES, load_descriptor_features, load_descriptor_stats, save_descriptor_features
from dataset import BrainPenDataset
from model import DEFAULT_CHEMBERTA3_PATH, DEFAULT_MOLFORMER_PATH, DEFAULT_ROBERTA_ZINC_480M_PATH
from real_unimol_features import load_real_unimol_embeddings, save_real_unimol_embeddings
from smiles_augment import generate_smiles_views
from smiles2graph import GRAPH_MODE_CHOICES, build_graph_from_smile
from unimol2_features import load_unimol2_embeddings, save_unimol2_proxy_embeddings


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
EMBED_DIR = os.path.join(DATA_DIR, "embeddings")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
DEFAULT_MAX_LENGTH = 202
DEFAULT_INPUT_CSV = os.path.join(DATA_DIR, "dataset.csv")


def build_smile_graphs(id_to_smile: dict[int, str], graph_mode: str) -> dict[int, tuple]:
    graph_map = {}
    for compound_id, smile in id_to_smile.items():
        try:
            graph_map[compound_id] = build_graph_from_smile(smile, graph_mode=graph_mode)
        except Exception as error:
            print(f"Warning: could not build graph for {compound_id} ({smile}): {error}")
    return graph_map


def align_by_smiles(feature_map: dict[str, object], id_to_smile: dict[int, str], modality_name: str) -> dict[int, object]:
    aligned = {}
    for compound_id, smile in id_to_smile.items():
        value = feature_map.get(smile)
        if value is not None:
            aligned[compound_id] = value

    missing = set(id_to_smile) - set(aligned)
    if missing:
        print(f"{len(missing)} molecules are missing {modality_name} ({len(id_to_smile)} total).")
    return aligned


def write_missing_report(report_name: str, missing_ids, id_to_smile: dict[int, str]):
    report_path = os.path.join(EMBED_DIR, report_name)
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("ID\tSMILES\n")
        for compound_id in sorted(missing_ids):
            smile = id_to_smile.get(compound_id, "")
            safe_smile = str(smile).replace("\t", " ").replace("\n", " ")
            handle.write(f"{compound_id}\t{safe_smile}\n")
    print(f"Wrote missing-modality report to {report_path}")


def collect_valid_ids(
    ids,
    id_to_smile: dict[int, str],
    graph_map: dict[int, object],
    token_map: dict[int, object],
    unimol_map: dict[int, object],
    min_unimol_coverage: float,
    descriptor_map: dict[int, object] | None = None,
    require_descriptors: bool = False,
):
    all_ids = set(ids.tolist())
    graph_ids = set(graph_map)
    token_ids = set(token_map)
    unimol_ids = set(unimol_map)
    descriptor_ids = set(descriptor_map) if descriptor_map is not None else all_ids

    graph_missing = all_ids - graph_ids
    token_missing = all_ids - token_ids
    unimol_missing = all_ids - unimol_ids
    descriptor_missing = all_ids - descriptor_ids
    base_valid_ids = all_ids & graph_ids & token_ids & unimol_ids
    descriptor_missing_on_base = base_valid_ids - descriptor_ids

    if graph_missing:
        write_missing_report("missing_graph_ids.tsv", graph_missing, id_to_smile)
    if token_missing:
        write_missing_report("missing_token_ids.tsv", token_missing, id_to_smile)
    if unimol_missing:
        write_missing_report("missing_unimol_ids.tsv", unimol_missing, id_to_smile)
    if require_descriptors and descriptor_missing:
        write_missing_report("missing_descriptor_ids.tsv", descriptor_missing, id_to_smile)
    if require_descriptors and descriptor_missing_on_base:
        write_missing_report("missing_descriptor_on_valid_ids.tsv", descriptor_missing_on_base, id_to_smile)

    unimol_coverage = len(unimol_ids & all_ids) / max(len(all_ids), 1)
    descriptor_coverage = len(descriptor_ids & all_ids) / max(len(all_ids), 1)
    descriptor_coverage_on_base = len(descriptor_ids & base_valid_ids) / max(len(base_valid_ids), 1)
    print(
        f"Coverage summary: graph={len(graph_ids & all_ids)}/{len(all_ids)}, "
        f"tokens={len(token_ids & all_ids)}/{len(all_ids)}, "
        f"3d={len(unimol_ids & all_ids)}/{len(all_ids)} ({unimol_coverage:.2%}), "
        f"descriptor={len(descriptor_ids & all_ids)}/{len(all_ids)} ({descriptor_coverage:.2%}), "
        f"descriptor_on_valid={len(descriptor_ids & base_valid_ids)}/{len(base_valid_ids)} ({descriptor_coverage_on_base:.2%})"
    )
    if unimol_coverage < min_unimol_coverage:
        raise RuntimeError(
            f"3D coverage is too low ({unimol_coverage:.2%}). "
            f"Minimum required coverage is {min_unimol_coverage:.2%}. "
            "Fix Uni-Mol extraction or lower --min_unimol_coverage if this dropout is acceptable."
        )
    if require_descriptors and descriptor_coverage_on_base < 1.0:
        raise RuntimeError(
            f"Descriptor coverage on trainable compounds is incomplete ({descriptor_coverage_on_base:.2%}) "
            "while descriptors are required. Fix descriptor extraction before continuing."
        )

    if require_descriptors:
        valid_ids = np.array(sorted(all_ids & graph_ids & token_ids & unimol_ids & descriptor_ids))
    else:
        valid_ids = np.array(sorted(all_ids & graph_ids & token_ids & unimol_ids))
    if len(valid_ids) == 0:
        raise RuntimeError("No compounds have all required modalities after preprocessing.")
    print(f"Using {len(valid_ids)}/{len(all_ids)} compounds with complete modalities.")
    return valid_ids


def save_smiles_tokens(
    smiles,
    output_file,
    model_name_or_path=DEFAULT_MOLFORMER_PATH,
    max_length=DEFAULT_MAX_LENGTH,
    num_views: int = 1,
    aug_seed: int = 42,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    unique_smiles = list(dict.fromkeys(smiles))

    if num_views <= 1:
        encoded = tokenizer(
            unique_smiles,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )
        token_map = {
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
    else:
        smiles_to_views = {
            smile: generate_smiles_views(smile, num_views=num_views, seed=aug_seed + idx, ensure_count=True)
            for idx, smile in enumerate(unique_smiles)
        }
        all_views = list(dict.fromkeys(view for views in smiles_to_views.values() for view in views))
        encoded = tokenizer(
            all_views,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )
        tokenized_views = {
            smile: {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            for smile, input_ids, attention_mask in zip(
                all_views,
                encoded["input_ids"],
                encoded["attention_mask"],
            )
        }
        token_map = {}
        for smile, views in smiles_to_views.items():
            canonical = tokenized_views[views[0]]
            token_map[smile] = {
                "input_ids": canonical["input_ids"],
                "attention_mask": canonical["attention_mask"],
                "view_input_ids": [tokenized_views[view]["input_ids"] for view in views],
                "view_attention_mask": [tokenized_views[view]["attention_mask"] for view in views],
            }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "wb") as handle:
        pickle.dump(token_map, handle)
    print(f"Saved tokenized SMILES ({len(token_map)}) to {output_file}")


def load_smiles_tokens(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _resolve_smiles_encoder_cache_name(smiles_encoder_type: str, model_name_or_path: str) -> str:
    if smiles_encoder_type == "molformer":
        return "molformer"
    if smiles_encoder_type == "chemberta3":
        return "chemberta3"
    if smiles_encoder_type == "roberta_zinc_480m":
        return "roberta_zinc_480m"
    safe_name = os.path.basename(os.path.normpath(model_name_or_path))
    return safe_name.lower().replace("-", "_")


def ensure_smiles_tokens(
    smiles,
    max_length=DEFAULT_MAX_LENGTH,
    num_views: int = 1,
    aug_seed: int = 42,
    smiles_encoder_type: str = "molformer",
    model_name_or_path: str = DEFAULT_MOLFORMER_PATH,
):
    cache_prefix = _resolve_smiles_encoder_cache_name(smiles_encoder_type, model_name_or_path)
    if num_views <= 1:
        token_path = os.path.join(EMBED_DIR, f"{cache_prefix}_tokens_maxlen_{max_length}.pkl")
    else:
        token_path = os.path.join(EMBED_DIR, f"{cache_prefix}_tokens_views_{num_views}_maxlen_{max_length}.pkl")

    regenerate = not os.path.exists(token_path)
    if not regenerate:
        try:
            token_map = load_smiles_tokens(token_path)
            if token_map:
                sample = next(iter(token_map.values()))
                cached_views = len(sample.get("view_input_ids", [])) if isinstance(sample, dict) else 0
                if num_views <= 1:
                    regenerate = "input_ids" not in sample or "attention_mask" not in sample
                else:
                    regenerate = cached_views != num_views
                    if regenerate:
                        print(
                            f"SMILES token cache view mismatch: found {cached_views}, expected {num_views}. "
                            "Regenerating token cache."
                        )
            else:
                regenerate = True
        except Exception as error:
            print(f"Warning: could not read token cache ({error}). Regenerating.")
            regenerate = True

    if regenerate:
        print(f"Token cache missing or stale. Generating {smiles_encoder_type} tokenizer inputs from local weights.")
        save_smiles_tokens(
            smiles,
            token_path,
            model_name_or_path=model_name_or_path,
            max_length=max_length,
            num_views=num_views,
            aug_seed=aug_seed,
        )
    return load_smiles_tokens(token_path)


def ensure_proxy_unimol_embeddings(smiles):
    embedding_path = os.path.join(EMBED_DIR, "unimol2_proxy_embeddings.pkl")
    if not os.path.exists(embedding_path):
        print("Proxy UniMol embedding file missing. Generating RDKit 3D proxy embeddings.")
        save_unimol2_proxy_embeddings(smiles, embedding_path, output_dim=1024)
    return load_unimol2_embeddings(embedding_path)


def ensure_real_unimol_embeddings(
    smiles,
    model_name="unimolv2",
    model_size="84m",
    batch_size=32,
    chunk_size=256,
    remove_hs=False,
    use_gpu=None,
    use_ddp=False,
    num_conformers: int = 1,
    conformer_seed: int = 42,
):
    suffix = f"_conf{num_conformers}" if num_conformers > 1 else ""
    embedding_path = os.path.join(EMBED_DIR, f"{model_name}_{model_size}_embeddings{suffix}.pkl")
    if not os.path.exists(embedding_path):
        print("Real Uni-Mol embedding file missing. Extracting embeddings with official Uni-Mol tools.")
        save_real_unimol_embeddings(
            smiles_list=smiles,
            output_file=embedding_path,
            model_name=model_name,
            model_size=model_size,
            batch_size=batch_size,
            chunk_size=chunk_size,
            remove_hs=remove_hs,
            use_gpu=use_gpu,
            use_ddp=use_ddp,
            num_conformers=num_conformers,
            conformer_seed=conformer_seed,
        )
    return load_real_unimol_embeddings(embedding_path)


def ensure_descriptor_embeddings(smiles):
    feature_path = os.path.join(EMBED_DIR, "rdkit_descriptors.pkl")
    stats_path = os.path.join(EMBED_DIR, "rdkit_descriptors_stats.pkl")
    expected_dim = len(DESCRIPTOR_NAMES)
    regenerate = not os.path.exists(feature_path)
    if not regenerate:
        try:
            feature_map = load_descriptor_features(feature_path)
            if not feature_map:
                regenerate = True
            else:
                sample_vector = next(iter(feature_map.values()))
                if len(sample_vector) != expected_dim:
                    print(
                        f"Descriptor cache width mismatch: found {len(sample_vector)}, "
                        f"expected {expected_dim}. Regenerating descriptor cache."
                    )
                    regenerate = True
        except Exception as error:
            print(f"Warning: could not read descriptor cache ({error}). Regenerating.")
            regenerate = True

    if not regenerate and os.path.exists(stats_path):
        try:
            stats = load_descriptor_stats(stats_path)
            if len(stats["mean"]) != expected_dim or len(stats["std"]) != expected_dim:
                print(
                    f"Descriptor stats width mismatch: expected {expected_dim}. "
                    "Regenerating descriptor cache and stats."
                )
                regenerate = True
        except Exception as error:
            print(f"Warning: could not read descriptor stats ({error}). Regenerating.")
            regenerate = True

    if regenerate:
        print("Descriptor cache missing or stale. Generating RDKit descriptor features.")
        save_descriptor_features(smiles, feature_path, stats_file=stats_path)
    return load_descriptor_features(feature_path)


def make_splits(compound_ids, labels, folds=5, seed=42):
    outer_splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold_idx, (train_val_idx, test_idx) in enumerate(outer_splitter.split(compound_ids, labels)):
        train_val_ids = compound_ids[train_val_idx]
        train_val_labels = labels[train_val_idx]
        test_ids = compound_ids[test_idx]

        inner_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=seed + fold_idx)
        train_idx, val_idx = next(inner_splitter.split(train_val_ids, train_val_labels))

        train_ids = train_val_ids[train_idx]
        val_ids = train_val_ids[val_idx]
        yield fold_idx, train_ids, val_ids, test_ids


def select_labels(selected_ids, id_to_index, labels):
    return np.array([labels[id_to_index[cid]] for cid in selected_ids])


def create_split(name, ids, label_subset, graph_map, token_map, unimol_map, descriptor_map):
    processed_path = os.path.join(PROCESSED_DIR, f"{name}.pt")
    if os.path.exists(processed_path):
        os.remove(processed_path)
    BrainPenDataset(
        root=PROCESSED_DIR,
        dataset=name,
        compound_ids=ids,
        labels=label_subset,
        smile_graph=graph_map,
        smiles_tokens=token_map,
        unimol2_embeddings=unimol_map,
        descriptor_features=descriptor_map,
    )


def read_csv_with_fallback(csv_path):
    for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030", "latin1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(csv_path)


def read_compound_info(csv_path: str):
    data = read_csv_with_fallback(csv_path)
    ids = data["ID"].to_numpy()
    smiles = data["SMILES"].to_numpy()
    labels = data["Label"].to_numpy()
    id_to_smile = dict(zip(ids, smiles))
    return ids, labels, id_to_smile


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess brain-penetration data for multimodal training.")
    parser.add_argument("--input_csv", type=str, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--embed_dir", type=str, default=EMBED_DIR)
    parser.add_argument("--processed_dir", type=str, default=PROCESSED_DIR)
    parser.add_argument("--graph_mode", type=str, default="atom", choices=GRAPH_MODE_CHOICES)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--smiles_encoder_type", type=str, default="molformer", choices=["molformer", "chemberta3", "roberta_zinc_480m"])
    parser.add_argument("--smiles_encoder_path", type=str, default=DEFAULT_MOLFORMER_PATH)
    parser.add_argument("--smiles_aug_views", type=int, default=1)
    parser.add_argument("--smiles_aug_seed", type=int, default=42)
    parser.add_argument("--use_proxy_unimol", action="store_true")
    parser.add_argument("--min_unimol_coverage", type=float, default=0.90)
    parser.add_argument("--require_descriptors", action="store_true")
    parser.add_argument("--unimol_model_name", type=str, default="unimolv2", choices=["unimolv1", "unimolv2"])
    parser.add_argument("--unimol_model_size", type=str, default="84m", choices=["84m", "164m", "310m", "570m", "1.1B"])
    parser.add_argument("--unimol_batch_size", type=int, default=32)
    parser.add_argument("--unimol_chunk_size", type=int, default=256)
    parser.add_argument("--unimol_num_conformers", type=int, default=1)
    parser.add_argument("--unimol_conformer_seed", type=int, default=42)
    parser.add_argument("--unimol_use_gpu", type=str, default=None)
    parser.add_argument("--unimol_use_ddp", action="store_true")
    parser.add_argument("--unimol_remove_hs", action="store_true")
    return parser.parse_args()


def main():
    global EMBED_DIR, PROCESSED_DIR
    args = parse_args()
    if args.smiles_encoder_type == "chemberta3" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_CHEMBERTA3_PATH
    elif args.smiles_encoder_type == "roberta_zinc_480m" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_ROBERTA_ZINC_480M_PATH
    EMBED_DIR = os.path.abspath(args.embed_dir)
    PROCESSED_DIR = os.path.abspath(args.processed_dir)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(EMBED_DIR, exist_ok=True)
    ids, labels, id_to_smile = read_compound_info(os.path.abspath(args.input_csv))
    id_to_index = {cid: idx for idx, cid in enumerate(ids)}
    print(f"Building graphs with graph_mode={args.graph_mode}")
    smiles_graph = build_smile_graphs(id_to_smile, graph_mode=args.graph_mode)
    smiles = list(id_to_smile.values())

    smiles_tokens = align_by_smiles(
        ensure_smiles_tokens(
            smiles,
            max_length=args.max_length,
            num_views=args.smiles_aug_views,
            aug_seed=args.smiles_aug_seed,
            smiles_encoder_type=args.smiles_encoder_type,
            model_name_or_path=args.smiles_encoder_path,
        ),
        id_to_smile,
        f"{args.smiles_encoder_type} tokenized SMILES inputs",
    )
    if args.use_proxy_unimol:
        unimol_source = ensure_proxy_unimol_embeddings(smiles)
        unimol_name = "proxy 3D embeddings"
    else:
        unimol_source = ensure_real_unimol_embeddings(
            smiles,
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
        unimol_name = f"{args.unimol_model_name} {args.unimol_model_size} embeddings"

    unimol_embeddings = align_by_smiles(unimol_source, id_to_smile, unimol_name)
    descriptor_embeddings = align_by_smiles(
        ensure_descriptor_embeddings(smiles),
        id_to_smile,
        "descriptor features",
    )
    valid_ids = collect_valid_ids(
        ids=ids,
        id_to_smile=id_to_smile,
        graph_map=smiles_graph,
        token_map=smiles_tokens,
        unimol_map=unimol_embeddings,
        min_unimol_coverage=args.min_unimol_coverage,
        descriptor_map=descriptor_embeddings,
        require_descriptors=args.require_descriptors,
    )
    valid_id_set = set(valid_ids.tolist())
    valid_labels = np.array([labels[id_to_index[cid]] for cid in valid_ids])
    valid_id_to_index = {cid: idx for idx, cid in enumerate(valid_ids)}

    for fold_idx, train_ids, val_ids, test_ids in make_splits(valid_ids, valid_labels):
        train_ids = np.array([cid for cid in train_ids if cid in valid_id_set])
        val_ids = np.array([cid for cid in val_ids if cid in valid_id_set])
        test_ids = np.array([cid for cid in test_ids if cid in valid_id_set])

        train_labels = select_labels(train_ids, valid_id_to_index, valid_labels)
        val_labels = select_labels(val_ids, valid_id_to_index, valid_labels)
        test_labels = select_labels(test_ids, valid_id_to_index, valid_labels)

        create_split(
            f"train_set_{fold_idx}",
            train_ids,
            train_labels,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
        )
        create_split(
            f"val_set_{fold_idx}",
            val_ids,
            val_labels,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
        )
        create_split(
            f"test_set_{fold_idx}",
            test_ids,
            test_labels,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
        )


if __name__ == "__main__":
    main()
