from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import preprocess as pre
from dataset import BrainPenDataset
from fingerprint_features import DEFAULT_FINGERPRINT_DIM, load_fingerprint_features, save_fingerprint_features
from model import DEFAULT_CHEMBERTA3_PATH, DEFAULT_MOLFORMER_PATH, DEFAULT_ROBERTA_ZINC_480M_PATH
from preprocess_possplit import (
    apply_duplicate_policy,
    detect_conflicting_smiles,
    derive_report_prefix,
    load_excluded_ids,
    summarize_duplicate_groups,
    write_conflict_report,
    write_duplicate_report,
    write_exclusion_report,
    write_split_summary,
)
from smiles2graph import GRAPH_MODE_CHOICES


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_INPUT_CSV = os.path.join(DATA_DIR, "dataset.csv")
DEFAULT_EMBED_DIR = os.path.join(DATA_DIR, "embeddings_pre_new36")
DEFAULT_PROCESSED_DIR = os.path.join(DATA_DIR, "processed_pre_new_full_d7_500_smarts_fp_sorted")
DEFAULT_FINGERPRINT_CACHE = os.path.join(DEFAULT_EMBED_DIR, "combined_fingerprints.pkl")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a single full-data processed dataset after optional cleaning, without positive A/B split."
    )
    parser.add_argument("--input_csv", type=str, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--embed_dir", type=str, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--processed_dir", type=str, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--fingerprint_cache", type=str, default=DEFAULT_FINGERPRINT_CACHE)
    parser.add_argument("--graph_mode", type=str, default="atom", choices=GRAPH_MODE_CHOICES)
    parser.add_argument("--secondary_graph_mode", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=pre.DEFAULT_MAX_LENGTH)
    parser.add_argument("--smiles_encoder_type", type=str, default="molformer", choices=["molformer", "chemberta3", "roberta_zinc_480m"])
    parser.add_argument("--smiles_encoder_path", type=str, default=DEFAULT_MOLFORMER_PATH)
    parser.add_argument("--smiles_aug_views", type=int, default=1)
    parser.add_argument("--smiles_aug_seed", type=int, default=42)
    parser.add_argument("--use_proxy_unimol", action="store_true")
    parser.add_argument("--min_unimol_coverage", type=float, default=0.90)
    parser.add_argument("--require_descriptors", action="store_true", default=True)
    parser.add_argument("--unimol_model_name", type=str, default="unimolv2", choices=["unimolv1", "unimolv2"])
    parser.add_argument("--unimol_model_size", type=str, default="84m", choices=["84m", "164m", "310m", "570m", "1.1B"])
    parser.add_argument("--unimol_batch_size", type=int, default=32)
    parser.add_argument("--unimol_chunk_size", type=int, default=256)
    parser.add_argument("--unimol_num_conformers", type=int, default=1)
    parser.add_argument("--unimol_conformer_seed", type=int, default=42)
    parser.add_argument("--unimol_use_gpu", type=str, default=None)
    parser.add_argument("--unimol_use_ddp", action="store_true")
    parser.add_argument("--unimol_remove_hs", action="store_true")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--split_strategy",
        type=str,
        default="random",
        choices=["random"],
    )
    parser.add_argument(
        "--duplicate_mode",
        type=str,
        default="keep_all",
        choices=["keep_all", "dedupe_unique", "cap_repeats"],
    )
    parser.add_argument("--max_repeats_per_smiles", type=int, default=2)
    parser.add_argument("--exclude_ids_tsv", type=str, default=None)
    parser.add_argument("--exclude_id_col", type=str, default="sample_id")
    parser.add_argument("--exclude_top_k", type=int, default=None)
    return parser.parse_args()


def ensure_fingerprint_embeddings(smiles, cache_path: str):
    regenerate = not os.path.exists(cache_path)
    if not regenerate:
        try:
            feature_map = load_fingerprint_features(cache_path)
            if not feature_map:
                regenerate = True
            else:
                sample_vector = next(iter(feature_map.values()))
                if len(sample_vector) != DEFAULT_FINGERPRINT_DIM:
                    print(
                        f"Fingerprint cache width mismatch: found {len(sample_vector)}, "
                        f"expected {DEFAULT_FINGERPRINT_DIM}. Regenerating fingerprint cache."
                    )
                    regenerate = True
        except Exception as error:
            print(f"Warning: could not read fingerprint cache ({error}). Regenerating.")
            regenerate = True
    if regenerate:
        print("Fingerprint cache missing or stale. Generating ECFP+MACCS+RDKit fingerprint features.")
        save_fingerprint_features(smiles, cache_path)
    return load_fingerprint_features(cache_path)


def create_split(
    output_dir,
    name,
    ids,
    label_subset,
    graph_map,
    token_map,
    unimol_map,
    descriptor_map,
    fingerprint_map,
    secondary_graph_map=None,
):
    processed_path = os.path.join(output_dir, f"{name}.pt")
    if os.path.exists(processed_path):
        os.remove(processed_path)
    BrainPenDataset(
        root=output_dir,
        dataset=name,
        compound_ids=ids,
        labels=label_subset,
        smile_graph=graph_map,
        secondary_smile_graph=secondary_graph_map,
        smiles_tokens=token_map,
        unimol2_embeddings=unimol_map,
        descriptor_features=descriptor_map,
        fingerprint_features=fingerprint_map,
    )


def summarize_ids(ids, valid_id_to_index, valid_labels):
    labels = np.array([valid_labels[valid_id_to_index[cid]] for cid in ids], dtype=int)
    return {
        "count": int(len(ids)),
        "positive": int(labels.sum()),
        "negative": int(len(labels) - labels.sum()),
        "positive_ratio": float(labels.mean()) if len(labels) else float("nan"),
    }


def main():
    args = parse_args()
    if args.secondary_graph_mode is not None and args.secondary_graph_mode not in GRAPH_MODE_CHOICES:
        raise ValueError(
            f"Unsupported secondary_graph_mode: {args.secondary_graph_mode}. "
            f"Choose from {GRAPH_MODE_CHOICES}."
        )
    if args.smiles_encoder_type == "chemberta3" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_CHEMBERTA3_PATH
    elif args.smiles_encoder_type == "roberta_zinc_480m" and args.smiles_encoder_path == DEFAULT_MOLFORMER_PATH:
        args.smiles_encoder_path = DEFAULT_ROBERTA_ZINC_480M_PATH

    pre.EMBED_DIR = os.path.abspath(args.embed_dir)
    os.makedirs(pre.EMBED_DIR, exist_ok=True)
    processed_dir = os.path.abspath(args.processed_dir)
    report_prefix = derive_report_prefix(processed_dir)
    os.makedirs(processed_dir, exist_ok=True)

    df = pre.read_csv_with_fallback(os.path.abspath(args.input_csv))
    rows = df.to_dict("records")
    conflicting_smiles = detect_conflicting_smiles(rows)
    conflict_report_path = os.path.join(os.path.dirname(processed_dir), f"{report_prefix}_conflicting_smiles.tsv")
    write_conflict_report(conflict_report_path, rows, conflicting_smiles)
    print(f"Detected {len(conflicting_smiles)} conflicting SMILES. Report saved to {conflict_report_path}")

    clean_df = df[~df["SMILES"].isin(conflicting_smiles)].copy().sort_values("ID").reset_index(drop=True)
    if args.exclude_ids_tsv is not None:
        excluded_ids = load_excluded_ids(
            os.path.abspath(args.exclude_ids_tsv),
            id_col=args.exclude_id_col,
            top_k=args.exclude_top_k,
        )
        before_exclusion = len(clean_df)
        clean_df = clean_df[~clean_df["ID"].isin(excluded_ids)].copy().sort_values("ID").reset_index(drop=True)
        exclusion_report_path = os.path.join(os.path.dirname(processed_dir), f"{report_prefix}_excluded_ids_meta.tsv")
        write_exclusion_report(
            exclusion_report_path,
            excluded_ids=excluded_ids,
            before_count=before_exclusion,
            after_count=len(clean_df),
        )
        print(
            f"Excluded {len(excluded_ids)} IDs via {args.exclude_ids_tsv}; "
            f"rows {before_exclusion} -> {len(clean_df)}. Report saved to {exclusion_report_path}"
        )

    before_dup = summarize_duplicate_groups(clean_df)
    deduped_df, duplicate_mode_info = apply_duplicate_policy(
        clean_df,
        mode=args.duplicate_mode,
        max_repeats_per_smiles=args.max_repeats_per_smiles,
    )
    deduped_df = deduped_df.sort_values("ID").reset_index(drop=True)
    after_dup = summarize_duplicate_groups(deduped_df)
    duplicate_report_path = os.path.join(
        os.path.dirname(processed_dir),
        f"{report_prefix}_duplicates_{args.duplicate_mode}.tsv",
    )
    write_duplicate_report(
        duplicate_report_path,
        before_dup["duplicate_table"],
        {
            "duplicate_mode": args.duplicate_mode,
            "rows_before": int(len(clean_df)),
            "rows_after": int(len(deduped_df)),
            "rows_removed": duplicate_mode_info.get("rows_removed", 0),
            "duplicate_groups_before": before_dup["duplicate_groups"],
            "duplicate_groups_after": after_dup["duplicate_groups"],
            "extra_rows_before": before_dup["extra_rows"],
            "extra_rows_after": after_dup["extra_rows"],
            "max_count_before": before_dup["max_count"],
            "max_count_after": after_dup["max_count"],
            "max_repeats_per_smiles": duplicate_mode_info.get("max_repeats_per_smiles", ""),
        },
    )
    print(
        f"Duplicate mode={args.duplicate_mode}: rows {len(clean_df)} -> {len(deduped_df)}, "
        f"duplicate groups {before_dup['duplicate_groups']} -> {after_dup['duplicate_groups']}, "
        f"extra rows {before_dup['extra_rows']} -> {after_dup['extra_rows']}. "
        f"Report saved to {duplicate_report_path}"
    )

    clean_df = deduped_df
    ids = clean_df["ID"].to_numpy()
    labels = clean_df["Label"].to_numpy()
    id_to_smile = dict(zip(clean_df["ID"], clean_df["SMILES"]))
    id_to_index = {cid: idx for idx, cid in enumerate(ids)}

    print(f"Building graphs with graph_mode={args.graph_mode}")
    smiles_graph = pre.build_smile_graphs(id_to_smile, graph_mode=args.graph_mode)
    secondary_smiles_graph = None
    if args.secondary_graph_mode is not None:
        print(f"Building secondary graphs with graph_mode={args.secondary_graph_mode}")
        secondary_smiles_graph = pre.build_smile_graphs(id_to_smile, graph_mode=args.secondary_graph_mode)

    smiles = list(id_to_smile.values())
    smiles_tokens = pre.align_by_smiles(
        pre.ensure_smiles_tokens(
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
        unimol_source = pre.ensure_proxy_unimol_embeddings(smiles)
        unimol_name = "proxy 3D embeddings"
    else:
        unimol_source = pre.ensure_real_unimol_embeddings(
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
    unimol_embeddings = pre.align_by_smiles(unimol_source, id_to_smile, unimol_name)
    descriptor_embeddings = pre.align_by_smiles(
        pre.ensure_descriptor_embeddings(smiles),
        id_to_smile,
        "descriptor features",
    )
    fingerprint_embeddings = pre.align_by_smiles(
        ensure_fingerprint_embeddings(smiles, os.path.abspath(args.fingerprint_cache)),
        id_to_smile,
        "combined fingerprint features",
    )

    valid_ids = pre.collect_valid_ids(
        ids=ids,
        id_to_smile=id_to_smile,
        graph_map=smiles_graph,
        token_map=smiles_tokens,
        unimol_map=unimol_embeddings,
        min_unimol_coverage=args.min_unimol_coverage,
        descriptor_map=descriptor_embeddings,
        require_descriptors=args.require_descriptors,
    )
    if secondary_smiles_graph is not None:
        secondary_graph_ids = set(secondary_smiles_graph)
        secondary_graph_missing = set(valid_ids.tolist()) - secondary_graph_ids
        if secondary_graph_missing:
            pre.write_missing_report("missing_secondary_graph_ids.tsv", secondary_graph_missing, id_to_smile)
        valid_ids = np.array(sorted(set(valid_ids.tolist()) & secondary_graph_ids))

    fingerprint_ids = set(fingerprint_embeddings)
    fingerprint_missing = set(valid_ids.tolist()) - fingerprint_ids
    if fingerprint_missing:
        pre.write_missing_report("missing_fingerprint_ids.tsv", fingerprint_missing, id_to_smile)
        raise RuntimeError(
            f"Fingerprint coverage on trainable compounds is incomplete ({len(fingerprint_ids & set(valid_ids.tolist()))}/{len(valid_ids)}). "
            "Fix fingerprint extraction before continuing."
        )

    valid_id_set = set(valid_ids.tolist())
    valid_labels = np.array([labels[id_to_index[cid]] for cid in valid_ids])
    valid_id_to_index = {cid: idx for idx, cid in enumerate(valid_ids)}

    summary_rows = []
    split_meta_rows = []
    for fold_idx, train_ids, val_ids, test_ids in pre.make_splits(
        valid_ids,
        valid_labels,
        folds=args.folds,
        seed=args.split_seed,
    ):
        train_ids = np.array([cid for cid in train_ids if cid in valid_id_set])
        val_ids = np.array([cid for cid in val_ids if cid in valid_id_set])
        test_ids = np.array([cid for cid in test_ids if cid in valid_id_set])

        train_labels = pre.select_labels(train_ids, valid_id_to_index, valid_labels)
        val_labels = pre.select_labels(val_ids, valid_id_to_index, valid_labels)
        test_labels = pre.select_labels(test_ids, valid_id_to_index, valid_labels)

        create_split(
            processed_dir,
            f"train_set_{fold_idx}",
            train_ids,
            train_labels,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
            fingerprint_embeddings,
            secondary_smiles_graph,
        )
        create_split(
            processed_dir,
            f"val_set_{fold_idx}",
            val_ids,
            val_labels,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
            fingerprint_embeddings,
            secondary_smiles_graph,
        )
        create_split(
            processed_dir,
            f"test_set_{fold_idx}",
            test_ids,
            test_labels,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
            fingerprint_embeddings,
            secondary_smiles_graph,
        )

        for split_name, split_ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
            summary_rows.append(
                {
                    "fold": fold_idx,
                    "dataset": "full",
                    "split": split_name,
                    **summarize_ids(split_ids, valid_id_to_index, valid_labels),
                }
            )

        split_meta_rows.append({"fold": fold_idx, "strategy": args.split_strategy})

        print(
            f"strategy={args.split_strategy} fold={fold_idx} train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}"
        )

    summary_path = os.path.join(os.path.dirname(processed_dir), f"{report_prefix}_summary.tsv")
    write_split_summary(summary_path, summary_rows)
    print(f"Saved split summary to {summary_path}")
    split_meta_path = os.path.join(os.path.dirname(processed_dir), f"{report_prefix}_split_meta.tsv")
    if split_meta_rows:
        pd.DataFrame(split_meta_rows).to_csv(split_meta_path, sep="\t", index=False)
        print(f"Saved split metadata to {split_meta_path}")
    print(f"Processed dataset: {processed_dir}")


if __name__ == "__main__":
    main()
