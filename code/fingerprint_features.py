from __future__ import annotations

import os
import pickle
from typing import Dict, Iterable

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdMolDescriptors


DEFAULT_ECFP_BITS = 2048
DEFAULT_MACCS_BITS = 167
DEFAULT_RDK_BITS = 2048
DEFAULT_FINGERPRINT_DIM = DEFAULT_ECFP_BITS + DEFAULT_MACCS_BITS + DEFAULT_RDK_BITS


def _bitvect_to_array(bitvect, num_bits: int) -> np.ndarray:
    array = np.zeros((num_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, array)
    return array.astype(np.float32)


def compute_combined_fingerprint_vector(
    smile: str,
    ecfp_bits: int = DEFAULT_ECFP_BITS,
    rdk_bits: int = DEFAULT_RDK_BITS,
) -> np.ndarray:
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f"Unable to parse SMILES: {smile}")

    ecfp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=ecfp_bits)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    rdk = Chem.RDKFingerprint(mol, fpSize=rdk_bits)

    ecfp_array = _bitvect_to_array(ecfp, ecfp_bits)
    maccs_array = _bitvect_to_array(maccs, DEFAULT_MACCS_BITS)
    rdk_array = _bitvect_to_array(rdk, rdk_bits)
    return np.concatenate([ecfp_array, maccs_array, rdk_array], axis=0).astype(np.float32)


def generate_fingerprint_features(
    smiles_list: Iterable[str],
    ecfp_bits: int = DEFAULT_ECFP_BITS,
    rdk_bits: int = DEFAULT_RDK_BITS,
) -> Dict[str, np.ndarray]:
    features = {}
    for smile in smiles_list:
        if smile in features:
            continue
        try:
            features[smile] = compute_combined_fingerprint_vector(smile, ecfp_bits=ecfp_bits, rdk_bits=rdk_bits)
        except Exception:
            continue
    return features


def save_fingerprint_features(
    smiles_list: Iterable[str],
    output_file: str,
    ecfp_bits: int = DEFAULT_ECFP_BITS,
    rdk_bits: int = DEFAULT_RDK_BITS,
):
    features = generate_fingerprint_features(smiles_list, ecfp_bits=ecfp_bits, rdk_bits=rdk_bits)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "wb") as handle:
        pickle.dump(features, handle)
    print(f"Saved combined fingerprint features ({len(features)}) to {output_file}")


def load_fingerprint_features(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as handle:
        return pickle.load(handle)
