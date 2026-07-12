from __future__ import annotations

import os
import pickle

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


def _fixed_projection(input_vector: np.ndarray, output_dim: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(20260316)
    projection = rng.standard_normal((input_vector.shape[0], output_dim), dtype=np.float32)
    projected = input_vector @ projection
    norm = np.linalg.norm(projected)
    if norm > 0:
        projected = projected / norm
    return projected.astype(np.float32)


def _distance_histogram(mol: Chem.Mol, bins: int = 32) -> np.ndarray:
    conf = mol.GetConformer()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())],
        dtype=np.float32,
    )
    if len(coords) <= 1:
        return np.zeros(bins, dtype=np.float32)
    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    tri = dists[np.triu_indices(len(coords), k=1)]
    hist, _ = np.histogram(tri, bins=bins, range=(0.0, 12.0))
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist


def _basic_3d_features(mol: Chem.Mol) -> np.ndarray:
    atom_count = mol.GetNumAtoms()
    bond_count = mol.GetNumBonds()
    heavy_atom_count = Descriptors.HeavyAtomCount(mol)
    mol_wt = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    ring_count = Descriptors.RingCount(mol)

    atom_numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    atom_stats = np.array(
        [
            float(np.mean(atom_numbers)) if atom_numbers else 0.0,
            float(np.std(atom_numbers)) if atom_numbers else 0.0,
            float(np.max(atom_numbers)) if atom_numbers else 0.0,
        ],
        dtype=np.float32,
    )

    base = np.array(
        [atom_count, bond_count, heavy_atom_count, mol_wt, logp, tpsa, rot_bonds, ring_count],
        dtype=np.float32,
    )
    hist = _distance_histogram(mol)
    feature = np.concatenate([base, atom_stats, hist], axis=0)
    return feature.astype(np.float32)


def generate_unimol2_proxy_embeddings(smiles_list, output_dim: int = 1024) -> dict[str, np.ndarray]:
    embeddings = {}
    for smile in smiles_list:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            continue
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 20260316
        status = AllChem.EmbedMolecule(mol, params)
        if status != 0:
            continue
        AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        feature = _basic_3d_features(mol)
        embeddings[smile] = _fixed_projection(feature, output_dim=output_dim)
    return embeddings


def save_unimol2_proxy_embeddings(smiles_list, output_file, output_dim: int = 1024):
    embeddings = generate_unimol2_proxy_embeddings(smiles_list, output_dim=output_dim)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "wb") as handle:
        pickle.dump(embeddings, handle)
    print(f"Saved UniMol2-compatible proxy embeddings ({len(embeddings)}) to {output_file}")


def load_unimol2_embeddings(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)
