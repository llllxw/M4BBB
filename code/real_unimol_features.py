from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from unimol_tools import UniMolRepr
    from unimol_tools.data.conformer import inner_smi2coords
except ImportError:  # pragma: no cover - depends on optional runtime dependency.
    UniMolRepr = None
    inner_smi2coords = None


MODEL_SIZE_CHOICES = ("84m", "164m", "310m", "570m", "1.1B")
MODEL_NAME_CHOICES = ("unimolv1", "unimolv2")


def _require_unimol_tools():
    if UniMolRepr is None:
        raise ImportError(
            "The official `unimol_tools` package is required for real Uni-Mol embeddings. "
            "Install it in your training environment with `pip install unimol-tools`."
        )


def read_csv_with_fallback(csv_path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030", "latin1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(csv_path)


def canonicalize_smiles_list(smiles_list: Iterable[str]) -> List[str]:
    seen = set()
    unique_smiles = []
    for smile in smiles_list:
        if smile in seen:
            continue
        seen.add(smile)
        unique_smiles.append(smile)
    return unique_smiles


def _atomic_pickle_dump(obj, path: str):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as handle:
        pickle.dump(obj, handle)
    os.replace(tmp_path, path)


def _write_lines(lines: Iterable[str], path: str):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{line}\n")
    os.replace(tmp_path, path)


def _default_failed_path(output_file: str) -> str:
    root, ext = os.path.splitext(output_file)
    return f"{root}_failed.txt" if ext else f"{output_file}_failed.txt"


def _default_error_path(output_file: str) -> str:
    root, ext = os.path.splitext(output_file)
    return f"{root}_errors.tsv" if ext else f"{output_file}_errors.tsv"


def build_repr_model(
    model_name: str = "unimolv2",
    model_size: str = "84m",
    batch_size: int = 32,
    remove_hs: bool = False,
    use_gpu: Optional[str] = None,
    use_ddp: bool = False,
):
    _require_unimol_tools()
    kwargs = {
        "data_type": "molecule",
        "batch_size": batch_size,
        "remove_hs": remove_hs,
        "model_name": model_name,
    }
    if model_name == "unimolv2":
        kwargs["model_size"] = model_size
    if use_gpu is not None:
        kwargs["use_gpu"] = use_gpu
        kwargs["use_ddp"] = use_ddp
    return UniMolRepr(**kwargs)


def _extract_batch_embeddings(repr_model, batch_smiles: List[str]) -> Dict[str, np.ndarray]:
    repr_output = repr_model.get_repr(batch_smiles, return_atomic_reprs=False)
    if "cls_repr" not in repr_output:
        raise KeyError("Uni-Mol output is missing the `cls_repr` field.")

    cls_repr = np.asarray(repr_output["cls_repr"], dtype=np.float32)
    if cls_repr.ndim != 2:
        raise ValueError(f"Expected `cls_repr` to be rank-2, got shape {cls_repr.shape}.")
    if cls_repr.shape[0] != len(batch_smiles):
        raise ValueError(
            f"Expected {len(batch_smiles)} embeddings, but Uni-Mol returned {cls_repr.shape[0]}."
        )

    return {
        smile: vector.astype(np.float32)
        for smile, vector in zip(batch_smiles, cls_repr)
    }


def _extract_conformer_embeddings(
    repr_model,
    smile: str,
    num_conformers: int,
    conformer_seed: int,
    remove_hs: bool,
) -> List[np.ndarray]:
    if inner_smi2coords is None:
        raise ImportError(
            "`inner_smi2coords` from `unimol_tools` is unavailable, cannot build multi-conformer inputs."
        )

    atoms_list = []
    coordinates_list = []
    for conf_idx in range(num_conformers):
        atoms, coordinates, _ = inner_smi2coords(
            smile,
            seed=conformer_seed + conf_idx,
            remove_hs=remove_hs,
        )
        atoms_list.append(atoms)
        coordinates_list.append(
            [tuple(float(value) for value in row) for row in np.asarray(coordinates, dtype=np.float32)]
        )

    repr_output = repr_model.get_repr(
        {
            "atoms": atoms_list,
            "coordinates": coordinates_list,
        },
        return_atomic_reprs=False,
    )
    if "cls_repr" not in repr_output:
        raise KeyError("Uni-Mol output is missing the `cls_repr` field for multi-conformer extraction.")

    cls_repr = np.asarray(repr_output["cls_repr"], dtype=np.float32)
    if cls_repr.ndim != 2 or cls_repr.shape[0] != num_conformers:
        raise ValueError(
            f"Expected {num_conformers} conformer embeddings for {smile}, got shape {cls_repr.shape}."
        )
    return [vector.astype(np.float32) for vector in cls_repr]


def _extract_with_fallback(
    repr_model,
    batch_smiles: List[str],
) -> Tuple[Dict[str, np.ndarray], List[str], List[Tuple[str, str]]]:
    try:
        return _extract_batch_embeddings(repr_model, batch_smiles), [], []
    except Exception as batch_error:
        print(
            f"Warning: batch extraction failed for chunk of {len(batch_smiles)} molecules. "
            "Falling back to per-molecule extraction."
        )
        recovered = {}
        failed = []
        errors = [("__batch__", repr(batch_error))]

        for smile in batch_smiles:
            try:
                recovered.update(_extract_batch_embeddings(repr_model, [smile]))
            except Exception as single_error:
                failed.append(smile)
                errors.append((smile, repr(single_error)))

        return recovered, failed, errors


def generate_real_unimol_embeddings(
    smiles_list: Iterable[str],
    model_name: str = "unimolv2",
    model_size: str = "84m",
    batch_size: int = 32,
    chunk_size: int = 256,
    remove_hs: bool = False,
    use_gpu: Optional[str] = None,
    use_ddp: bool = False,
    num_conformers: int = 1,
    conformer_seed: int = 42,
) -> Dict[str, np.ndarray]:
    unique_smiles = canonicalize_smiles_list(smiles_list)
    repr_model = build_repr_model(
        model_name=model_name,
        model_size=model_size,
        batch_size=batch_size,
        remove_hs=remove_hs,
        use_gpu=use_gpu,
        use_ddp=use_ddp,
    )

    embeddings = {}
    if num_conformers <= 1:
        for start in range(0, len(unique_smiles), chunk_size):
            batch_smiles = unique_smiles[start : start + chunk_size]
            batch_embeddings, _, _ = _extract_with_fallback(repr_model, batch_smiles)
            embeddings.update(batch_embeddings)
    else:
        for idx, smile in enumerate(unique_smiles):
            embeddings[smile] = _extract_conformer_embeddings(
                repr_model=repr_model,
                smile=smile,
                num_conformers=num_conformers,
                conformer_seed=conformer_seed + idx * num_conformers,
                remove_hs=remove_hs,
            )
    return embeddings


def save_real_unimol_embeddings(
    smiles_list: Iterable[str],
    output_file: str,
    model_name: str = "unimolv2",
    model_size: str = "84m",
    batch_size: int = 32,
    chunk_size: int = 256,
    remove_hs: bool = False,
    use_gpu: Optional[str] = None,
    use_ddp: bool = False,
    num_conformers: int = 1,
    conformer_seed: int = 42,
    failed_output_file: Optional[str] = None,
    error_output_file: Optional[str] = None,
    resume: bool = True,
):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    failed_output_file = failed_output_file or _default_failed_path(output_file)
    error_output_file = error_output_file or _default_error_path(output_file)

    unique_smiles = canonicalize_smiles_list(smiles_list)
    embeddings = {}
    if resume and os.path.exists(output_file):
        embeddings = load_real_unimol_embeddings(output_file)
        print(f"Loaded {len(embeddings)} existing Uni-Mol embeddings from {output_file}")

    pending_smiles = [smile for smile in unique_smiles if smile not in embeddings]
    failed_smiles = []
    error_records = []

    if pending_smiles:
        repr_model = build_repr_model(
            model_name=model_name,
            model_size=model_size,
            batch_size=batch_size,
            remove_hs=remove_hs,
            use_gpu=use_gpu,
            use_ddp=use_ddp,
        )

        if num_conformers <= 1:
            total_chunks = (len(pending_smiles) + chunk_size - 1) // chunk_size
            for chunk_idx, start in enumerate(range(0, len(pending_smiles), chunk_size), start=1):
                batch_smiles = pending_smiles[start : start + chunk_size]
                batch_embeddings, batch_failed, batch_errors = _extract_with_fallback(repr_model, batch_smiles)
                embeddings.update(batch_embeddings)
                failed_smiles.extend(batch_failed)
                error_records.extend(batch_errors)

                _atomic_pickle_dump(embeddings, output_file)
                _write_lines(sorted(set(failed_smiles)), failed_output_file)
                with open(error_output_file, "w", encoding="utf-8") as handle:
                    handle.write("smiles\terror\n")
                    for smile, error in error_records:
                        safe_smile = smile.replace("\t", " ")
                        safe_error = error.replace("\t", " ").replace("\n", " ")
                        handle.write(f"{safe_smile}\t{safe_error}\n")

                print(
                    f"Processed chunk {chunk_idx}/{total_chunks}: "
                    f"saved={len(embeddings)} failed={len(set(failed_smiles))} path={output_file}"
                )
        else:
            total_items = len(pending_smiles)
            for item_idx, smile in enumerate(pending_smiles, start=1):
                try:
                    embeddings[smile] = _extract_conformer_embeddings(
                        repr_model=repr_model,
                        smile=smile,
                        num_conformers=num_conformers,
                        conformer_seed=conformer_seed + (item_idx - 1) * num_conformers,
                        remove_hs=remove_hs,
                    )
                except Exception as error:
                    failed_smiles.append(smile)
                    error_records.append((smile, repr(error)))

                _atomic_pickle_dump(embeddings, output_file)
                _write_lines(sorted(set(failed_smiles)), failed_output_file)
                with open(error_output_file, "w", encoding="utf-8") as handle:
                    handle.write("smiles\terror\n")
                    for failed_smile, error in error_records:
                        safe_smile = failed_smile.replace("\t", " ")
                        safe_error = error.replace("\t", " ").replace("\n", " ")
                        handle.write(f"{safe_smile}\t{safe_error}\n")

                print(
                    f"Processed molecule {item_idx}/{total_items}: "
                    f"saved={len(embeddings)} failed={len(set(failed_smiles))} path={output_file}"
                )
    else:
        print("All requested SMILES already have cached Uni-Mol embeddings.")

    print(
        f"Saved real Uni-Mol embeddings ({len(embeddings)}) to {output_file}. "
        f"Failed molecules: {len(set(failed_smiles))}. Failed list: {failed_output_file}"
    )


def load_real_unimol_embeddings(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract real Uni-Mol / Uni-Mol2 embeddings for a SMILES CSV file.")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--smiles_col", type=str, default="SMILES")
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="unimolv2", choices=MODEL_NAME_CHOICES)
    parser.add_argument("--model_size", type=str, default="84m", choices=MODEL_SIZE_CHOICES)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--remove_hs", action="store_true")
    parser.add_argument("--num_conformers", type=int, default=1)
    parser.add_argument("--conformer_seed", type=int, default=42)
    parser.add_argument("--use_gpu", type=str, default=None, help="Examples: '0' or '0,1'. Omit to use package defaults.")
    parser.add_argument("--use_ddp", action="store_true")
    parser.add_argument("--failed_output_file", type=str, default=None)
    parser.add_argument("--error_output_file", type=str, default=None)
    parser.add_argument("--no_resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data = read_csv_with_fallback(args.input_csv)
    if args.smiles_col not in data.columns:
        raise KeyError(f"Column '{args.smiles_col}' was not found in {args.input_csv}. Available columns: {list(data.columns)}")

    smiles_list = data[args.smiles_col].dropna().astype(str).tolist()
    save_real_unimol_embeddings(
        smiles_list=smiles_list,
        output_file=args.output_file,
        model_name=args.model_name,
        model_size=args.model_size,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        remove_hs=args.remove_hs,
        use_gpu=args.use_gpu,
        use_ddp=args.use_ddp,
        num_conformers=args.num_conformers,
        conformer_seed=args.conformer_seed,
        failed_output_file=args.failed_output_file,
        error_output_file=args.error_output_file,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
