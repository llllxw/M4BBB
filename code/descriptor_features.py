from __future__ import annotations

import os
import pickle
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "MolMR",
    "LabuteASA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "NumHeteroatoms",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumValenceElectrons",
    "FormalCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge",
    "MaxPartialCharge",
    "MinPartialCharge",
    "NumAromaticRings",
    "BertzCT",
    "BalabanJ",
    "Kappa1",
    "Kappa2",
    "Kappa3",
]


def compute_descriptor_vector(smile: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f"Unable to parse SMILES: {smile}")

    values = np.array(
        [
            float(Descriptors.MolWt(mol)),
            float(Descriptors.MolLogP(mol)),
            float(rdMolDescriptors.CalcTPSA(mol)),
            float(Descriptors.MolMR(mol)),
            float(rdMolDescriptors.CalcLabuteASA(mol)),
            float(Lipinski.NumHDonors(mol)),
            float(Lipinski.NumHAcceptors(mol)),
            float(Lipinski.NumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            float(rdMolDescriptors.CalcNumSaturatedRings(mol)),
            float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(Descriptors.HeavyAtomCount(mol)),
            float(Descriptors.NumValenceElectrons(mol)),
            float(Chem.GetFormalCharge(mol)),
            float(Descriptors.MaxAbsPartialCharge(mol)),
            float(Descriptors.MinAbsPartialCharge(mol)),
            float(Descriptors.MaxPartialCharge(mol)),
            float(Descriptors.MinPartialCharge(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(Descriptors.BertzCT(mol)),
            float(Descriptors.BalabanJ(mol)),
            float(Descriptors.Kappa1(mol)),
            float(Descriptors.Kappa2(mol)),
            float(Descriptors.Kappa3(mol)),
        ],
        dtype=np.float32,
    )
    return values


def generate_descriptor_features(smiles_list: Iterable[str]) -> Dict[str, np.ndarray]:
    features = {}
    for smile in smiles_list:
        if smile in features:
            continue
        try:
            features[smile] = compute_descriptor_vector(smile)
        except Exception:
            continue
    return features


def _stack_feature_map(feature_map: Dict[str, np.ndarray]) -> np.ndarray:
    if not feature_map:
        raise RuntimeError("Descriptor feature map is empty.")
    return np.stack(list(feature_map.values()), axis=0).astype(np.float32)


def fit_standardizer(feature_map: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    stacked = _stack_feature_map(feature_map)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return {"mean": mean, "std": std}


def apply_standardizer(
    feature_map: Dict[str, np.ndarray],
    stats: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    normalized = {}
    for smile, vector in feature_map.items():
        normalized[smile] = ((np.asarray(vector, dtype=np.float32) - mean) / std).astype(np.float32)
    return normalized


def generate_standardized_descriptor_features(
    smiles_list: Iterable[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    raw_features = generate_descriptor_features(smiles_list)
    stats = fit_standardizer(raw_features)
    normalized_features = apply_standardizer(raw_features, stats)
    return normalized_features, stats


def save_descriptor_features(
    smiles_list: Iterable[str],
    output_file: str,
    stats_file: Optional[str] = None,
):
    features, stats = generate_standardized_descriptor_features(smiles_list)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "wb") as handle:
        pickle.dump(features, handle)

    if stats_file is not None:
        with open(stats_file, "wb") as handle:
            pickle.dump(stats, handle)

    print(f"Saved descriptor features ({len(features)}) to {output_file}")
    if stats_file is not None:
        print(f"Saved descriptor stats to {stats_file}")


def load_descriptor_features(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_descriptor_stats(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as handle:
        return pickle.load(handle)
