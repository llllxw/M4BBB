from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

import preprocess as pre
from dataset import BrainPenDataset
from fingerprint_features import DEFAULT_FINGERPRINT_DIM, load_fingerprint_features, save_fingerprint_features
from model import DEFAULT_CHEMBERTA3_PATH, DEFAULT_MOLFORMER_PATH, DEFAULT_ROBERTA_ZINC_480M_PATH
from smiles2graph import GRAPH_MODE_CHOICES


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_INPUT_CSV = os.path.join(DATA_DIR, "dataset.csv")
DEFAULT_EMBED_DIR = os.path.join(DATA_DIR, "embeddings_pre_new36")
DEFAULT_PROCESSED_DIR_A = os.path.join(DATA_DIR, "processed_pre_new_possplit_a")
DEFAULT_PROCESSED_DIR_B = os.path.join(DATA_DIR, "processed_pre_new_possplit_b")
DEFAULT_FINGERPRINT_CACHE = os.path.join(DEFAULT_EMBED_DIR, "combined_fingerprints.pkl")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build two processed datasets after removing conflicting SMILES and splitting train positives in half."
    )
    parser.add_argument("--input_csv", type=str, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--embed_dir", type=str, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--processed_dir_a", type=str, default=DEFAULT_PROCESSED_DIR_A)
    parser.add_argument("--processed_dir_b", type=str, default=DEFAULT_PROCESSED_DIR_B)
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
    parser.add_argument("--positive_split_seed", type=int, default=20260403)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--duplicate_mode",
        type=str,
        default="keep_all",
        choices=["keep_all", "dedupe_unique", "cap_repeats"],
        help="How to handle same-label duplicate SMILES after removing conflicting SMILES.",
    )
    parser.add_argument(
        "--max_repeats_per_smiles",
        type=int,
        default=2,
        help="Used when duplicate_mode=cap_repeats. Keep at most this many rows per (SMILES, Label).",
    )
    parser.add_argument(
        "--exclude_ids_tsv",
        type=str,
        default=None,
        help="Optional TSV file containing suspicious sample IDs to exclude before split building.",
    )
    parser.add_argument(
        "--exclude_id_col",
        type=str,
        default="sample_id",
        help="Column name inside --exclude_ids_tsv that stores sample IDs.",
    )
    parser.add_argument(
        "--exclude_top_k",
        type=int,
        default=None,
        help="If set, only exclude the top-k rows from --exclude_ids_tsv.",
    )
    return parser.parse_args()


def detect_conflicting_smiles(rows):
    smiles_to_labels = {}
    for row in rows:
        smiles = row["SMILES"]
        label = int(row["Label"])
        smiles_to_labels.setdefault(smiles, set()).add(label)
    return {smiles for smiles, labels in smiles_to_labels.items() if len(labels) > 1}


def write_conflict_report(path: str, rows, conflicting_smiles: set[str]):
    fieldnames = ["ID", "Name", "SMILES", "Label"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            if row["SMILES"] in conflicting_smiles:
                writer.writerow({key: row.get(key, "") for key in fieldnames})


def summarize_duplicate_groups(df):
    counts = df.groupby(["SMILES", "Label"]).size().reset_index(name="count")
    duplicate_groups = counts[counts["count"] > 1].copy()
    extra_rows = int((duplicate_groups["count"] - 1).sum()) if not duplicate_groups.empty else 0
    max_count = int(duplicate_groups["count"].max()) if not duplicate_groups.empty else 1
    return {
        "duplicate_groups": int(len(duplicate_groups)),
        "extra_rows": extra_rows,
        "max_count": max_count,
        "duplicate_table": duplicate_groups,
    }


def apply_duplicate_policy(df, mode: str, max_repeats_per_smiles: int):
    if mode == "keep_all":
        return df.copy(), {
            "duplicate_mode": mode,
            "rows_removed": 0,
        }
    if mode == "dedupe_unique":
        deduped = (
            df.sort_values("ID")
            .drop_duplicates(subset=["SMILES", "Label"], keep="first")
            .reset_index(drop=True)
        )
        return deduped, {
            "duplicate_mode": mode,
            "rows_removed": int(len(df) - len(deduped)),
        }
    if mode == "cap_repeats":
        if max_repeats_per_smiles < 1:
            raise ValueError(f"max_repeats_per_smiles must be >= 1, got {max_repeats_per_smiles}")
        capped = (
            df.sort_values("ID")
            .groupby(["SMILES", "Label"], group_keys=False)
            .head(max_repeats_per_smiles)
            .reset_index(drop=True)
        )
        return capped, {
            "duplicate_mode": mode,
            "max_repeats_per_smiles": int(max_repeats_per_smiles),
            "rows_removed": int(len(df) - len(capped)),
        }
    raise ValueError(f"Unsupported duplicate_mode: {mode}")


def write_duplicate_report(path: str, duplicate_table, mode_info: dict):
    fieldnames = ["SMILES", "Label", "count"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in duplicate_table.to_dict("records"):
            writer.writerow(
                {
                    "SMILES": row["SMILES"],
                    "Label": int(row["Label"]),
                    "count": int(row["count"]),
                }
            )
    meta_path = os.path.splitext(path)[0] + "_meta.tsv"
    meta_fields = ["key", "value"]
    with open(meta_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=meta_fields, delimiter="\t")
        writer.writeheader()
        for key, value in mode_info.items():
            writer.writerow({"key": key, "value": value})


def load_excluded_ids(path: str, id_col: str, top_k: int | None):
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows.append(row)
    if top_k is not None:
        rows = rows[:top_k]
    excluded_ids = set()
    for row in rows:
        if id_col not in row:
            raise KeyError(f"Column {id_col!r} not found in exclude file: {path}")
        excluded_ids.add(int(row[id_col]))
    return excluded_ids


def write_exclusion_report(path: str, excluded_ids: set[int], before_count: int, after_count: int):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "value"], delimiter="\t")
        writer.writeheader()
        writer.writerow({"key": "excluded_id_count", "value": len(excluded_ids)})
        writer.writerow({"key": "rows_before", "value": before_count})
        writer.writerow({"key": "rows_after", "value": after_count})
        writer.writerow({"key": "rows_removed", "value": before_count - after_count})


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
    os.makedirs(output_dir, exist_ok=True)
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


def write_split_summary(path: str, rows: list[dict]):
    fieldnames = [
        "fold",
        "dataset",
        "split",
        "count",
        "positive",
        "negative",
        "positive_ratio",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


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


def derive_report_prefix(processed_dir_a: str):
    base = os.path.basename(os.path.abspath(processed_dir_a))
    if base.endswith("_a"):
        base = base[:-2]
    return base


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
    fingerprint_cache = os.path.abspath(args.fingerprint_cache)
    processed_dir_a = os.path.abspath(args.processed_dir_a)
    processed_dir_b = os.path.abspath(args.processed_dir_b)
    report_prefix = derive_report_prefix(processed_dir_a)
    os.makedirs(processed_dir_a, exist_ok=True)
    os.makedirs(processed_dir_b, exist_ok=True)

    df = pre.read_csv_with_fallback(os.path.abspath(args.input_csv))
    rows = df.to_dict("records")
    conflicting_smiles = detect_conflicting_smiles(rows)

    conflict_report_path = os.path.join(os.path.dirname(processed_dir_a), "pre_new_conflicting_smiles.tsv")
    write_conflict_report(conflict_report_path, rows, conflicting_smiles)
    print(f"Detected {len(conflicting_smiles)} conflicting SMILES. Report saved to {conflict_report_path}")

    clean_df = df[~df["SMILES"].isin(conflicting_smiles)].copy()
    clean_df = clean_df.sort_values("ID").reset_index(drop=True)
    if args.exclude_ids_tsv is not None:
        excluded_ids = load_excluded_ids(
            os.path.abspath(args.exclude_ids_tsv),
            id_col=args.exclude_id_col,
            top_k=args.exclude_top_k,
        )
        before_exclusion = len(clean_df)
        clean_df = clean_df[~clean_df["ID"].isin(excluded_ids)].copy().sort_values("ID").reset_index(drop=True)
        exclusion_report_path = os.path.join(
            os.path.dirname(processed_dir_a),
            f"{report_prefix}_excluded_ids_meta.tsv",
        )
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
        os.path.dirname(processed_dir_a),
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
        ensure_fingerprint_embeddings(smiles, fingerprint_cache),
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
    for fold_idx, train_ids, val_ids, test_ids in pre.make_splits(valid_ids, valid_labels, folds=args.folds, seed=args.split_seed):
        train_ids = np.array([cid for cid in train_ids if cid in valid_id_set])
        val_ids = np.array([cid for cid in val_ids if cid in valid_id_set])
        test_ids = np.array([cid for cid in test_ids if cid in valid_id_set])

        train_labels = pre.select_labels(train_ids, valid_id_to_index, valid_labels)
        val_labels = pre.select_labels(val_ids, valid_id_to_index, valid_labels)
        test_labels = pre.select_labels(test_ids, valid_id_to_index, valid_labels)

        train_pos_ids = train_ids[train_labels == 1]
        train_neg_ids = train_ids[train_labels == 0]
        rng = np.random.default_rng(args.positive_split_seed + fold_idx)
        shuffled_pos_ids = train_pos_ids.copy()
        rng.shuffle(shuffled_pos_ids)
        pos_part_a, pos_part_b = np.array_split(shuffled_pos_ids, 2)

        train_ids_a = np.sort(np.concatenate([train_neg_ids, pos_part_a]))
        train_ids_b = np.sort(np.concatenate([train_neg_ids, pos_part_b]))
        train_labels_a = pre.select_labels(train_ids_a, valid_id_to_index, valid_labels)
        train_labels_b = pre.select_labels(train_ids_b, valid_id_to_index, valid_labels)

        create_split(
            processed_dir_a,
            f"train_set_{fold_idx}",
            train_ids_a,
            train_labels_a,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
            fingerprint_embeddings,
            secondary_smiles_graph,
        )
        create_split(
            processed_dir_b,
            f"train_set_{fold_idx}",
            train_ids_b,
            train_labels_b,
            smiles_graph,
            smiles_tokens,
            unimol_embeddings,
            descriptor_embeddings,
            fingerprint_embeddings,
            secondary_smiles_graph,
        )
        for output_dir in (processed_dir_a, processed_dir_b):
            create_split(
                output_dir,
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
                output_dir,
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

        summary_rows.append(
            {
                "fold": fold_idx,
                "dataset": "a",
                "split": "train",
                **summarize_ids(train_ids_a, valid_id_to_index, valid_labels),
            }
        )
        summary_rows.append(
            {
                "fold": fold_idx,
                "dataset": "b",
                "split": "train",
                **summarize_ids(train_ids_b, valid_id_to_index, valid_labels),
            }
        )
        for dataset_name in ("a", "b"):
            summary_rows.append(
                {
                    "fold": fold_idx,
                    "dataset": dataset_name,
                    "split": "val",
                    **summarize_ids(val_ids, valid_id_to_index, valid_labels),
                }
            )
            summary_rows.append(
                {
                    "fold": fold_idx,
                    "dataset": dataset_name,
                    "split": "test",
                    **summarize_ids(test_ids, valid_id_to_index, valid_labels),
                }
            )

        print(
            f"fold={fold_idx} "
            f"train_a={len(train_ids_a)} (pos={int(train_labels_a.sum())}, neg={int((train_labels_a == 0).sum())}) "
            f"train_b={len(train_ids_b)} (pos={int(train_labels_b.sum())}, neg={int((train_labels_b == 0).sum())}) "
            f"val={len(val_ids)} test={len(test_ids)}"
        )

    summary_path = os.path.join(os.path.dirname(processed_dir_a), f"{report_prefix}_summary.tsv")
    write_split_summary(summary_path, summary_rows)
    print(f"Saved split summary to {summary_path}")
    print(f"Processed dataset A: {processed_dir_a}")
    print(f"Processed dataset B: {processed_dir_b}")


if __name__ == "__main__":
    main()
