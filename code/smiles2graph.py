from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor


GRAPH_MODE_ATOM = "atom"
GRAPH_MODE_SMARTS_FRAGMENTS = "smarts_fragments"
GRAPH_MODE_CHOICES = (GRAPH_MODE_ATOM, GRAPH_MODE_SMARTS_FRAGMENTS)

ATOM_SYMBOLS = [
    "C",
    "N",
    "O",
    "S",
    "F",
    "Si",
    "P",
    "Cl",
    "Br",
    "Mg",
    "Na",
    "Ca",
    "Fe",
    "As",
    "Al",
    "I",
    "B",
    "V",
    "K",
    "Tl",
    "Yb",
    "Sb",
    "Sn",
    "Ag",
    "Pd",
    "Co",
    "Se",
    "Ti",
    "Zn",
    "H",
    "Li",
    "Ge",
    "Cu",
    "Au",
    "Ni",
    "Cd",
    "In",
    "Mn",
    "Zr",
    "Cr",
    "Pt",
    "Hg",
    "Pb",
    "Unknown",
]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]

SMARTS_FRAGMENT_DEFS = [
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("carboxylate", "[CX3](=O)[O-]"),
    ("ester", "[CX3](=O)[OX2H0][#6]"),
    ("amide", "[NX3][CX3](=[OX1])[#6]"),
    ("urea", "[NX3][CX3](=[OX1])[NX3]"),
    ("carbamate", "[NX3][CX3](=[OX1])[OX2H0]"),
    ("anhydride", "[CX3](=[OX1])[OX2][CX3](=[OX1])"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("alcohol", "[OX2H][#6]"),
    ("phenol", "[OX2H][c]"),
    ("ether", "[OD2]([#6])[#6]"),
    ("thioether", "[SD2]([#6])[#6]"),
    ("sulfoxide", "[#6][SX3](=O)[#6]"),
    ("sulfone", "[#6][SX4](=O)(=O)[#6]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("sulfonate_ester", "[SX4](=O)(=O)[OX2][#6]"),
    ("nitrile", "[NX1]#[CX2]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("azo", "[NX2]=[NX2]"),
    ("hydrazine", "[NX3][NX3]"),
    ("hydrazone", "[NX3][NX2]=[#6]"),
    ("imine", "[CX3]=[NX2]"),
    ("oxime", "[CX3]=[NX2][OX2H0,OX1-]"),
    ("primary_amine", "[NX3;H2][#6]"),
    ("secondary_amine", "[NX3;H1]([#6])[#6]"),
    ("tertiary_amine", "[NX3;H0]([#6])([#6])[#6]"),
    ("quaternary_ammonium", "[NX4+]"),
    ("amidine", "[NX3][CX3]=[NX2]"),
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]"),
    ("phosphate", "[PX4](=O)([OX2H,OX1-])([OX2H,OX1-])[OX2H,OX1-]"),
    ("phosphonate", "[PX4](=O)([OX2][#6])([OX2][#6])[OX2][#6]"),
    ("alkene", "[CX3]=[CX3]"),
    ("alkyne", "[CX2]#[CX2]"),
    ("aromatic_ring", "c1ccccc1"),
    ("pyridine", "n1ccccc1"),
    ("pyrimidine", "n1cnccc1"),
    ("imidazole", "c1ncc[nH]1"),
    ("indole", "c1ccc2[nH]ccc2c1"),
    ("piperidine", "N1CCCCC1"),
    ("morpholine", "O1CCNCC1"),
    ("piperazine", "N1CCNCC1"),
    ("alkyl_halide", "[CX4][F,Cl,Br,I]"),
    ("aryl_halide", "[c][F,Cl,Br,I]"),
    ("trifluoromethyl", "[CX4](F)(F)F"),
    ("thiol", "[SX2H][#6]"),
    ("benzyl", "[c][CH2][#6]"),
    ("methoxy", "[OX2][CH3]"),
]

SMARTS_FRAGMENT_PATTERNS = []
for fragment_name, smarts in SMARTS_FRAGMENT_DEFS:
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern for {fragment_name}: {smarts}")
    SMARTS_FRAGMENT_PATTERNS.append((fragment_name, pattern))

SMARTS_FRAGMENT_STATS_DIM = 33
SMARTS_FRAGMENT_NODE_DIM = len(SMARTS_FRAGMENT_PATTERNS) + SMARTS_FRAGMENT_STATS_DIM
SMARTS_FRAGMENT_EDGE_DIM = 12
DEFAULT_MAX_SMARTS_NODES = 96


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set{allowable_set}:")
    return list(map(lambda s: x == s, allowable_set))


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def atom_features(atom):
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), ATOM_SYMBOLS)
        + one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + [atom.GetIsAromatic()]
    )


def bond_features(bond):
    return np.array(
        one_of_k_encoding_unk(bond.GetBondType(), BOND_TYPES)
        + one_of_k_encoding_unk(bond.GetStereo(), BOND_STEREO)
        + [bond.GetIsConjugated(), bond.IsInRing()],
        dtype=np.float32,
    )


def get_graph_feature_dims(graph_mode: str) -> tuple[int, int]:
    if graph_mode == GRAPH_MODE_ATOM:
        return 78, 12
    if graph_mode == GRAPH_MODE_SMARTS_FRAGMENTS:
        return SMARTS_FRAGMENT_NODE_DIM, SMARTS_FRAGMENT_EDGE_DIM
    raise ValueError(f"Unsupported graph mode: {graph_mode}")


def _ensure_2d_coords(mol: Chem.Mol):
    if mol.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(mol)
        return
    conf = mol.GetConformer()
    has_nonzero = False
    for atom_idx in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(atom_idx)
        if abs(float(pos.x)) > 1e-6 or abs(float(pos.y)) > 1e-6:
            has_nonzero = True
            break
    if not has_nonzero:
        rdDepictor.Compute2DCoords(mol)


def _atom_graph_from_mol(mol: Chem.Mol):
    _ensure_2d_coords(mol)
    c_size = mol.GetNumAtoms()

    features = []
    for atom in mol.GetAtoms():
        feature = atom_features(atom)
        norm = feature.sum()
        if norm == 0:
            norm = 1.0
        features.append((feature / norm).astype(np.float32))

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        feature = bond_features(bond)
        edge_index.append([begin_idx, end_idx])
        edge_index.append([end_idx, begin_idx])
        edge_attr.append(feature)
        edge_attr.append(feature.copy())

    conf = mol.GetConformer()
    pos = []
    for atom in mol.GetAtoms():
        position = conf.GetAtomPosition(atom.GetIdx())
        pos.append([float(position.x), float(position.y)])

    return c_size, features, edge_index, edge_attr, pos


def _sorted_unique_atoms(atom_indices: Iterable[int]) -> tuple[int, ...]:
    return tuple(sorted({int(atom_idx) for atom_idx in atom_indices}))


def _make_fragment_record(pattern_idx: int, atom_indices: tuple[int, ...], pattern_name: str):
    return {
        "pattern_idx": int(pattern_idx),
        "pattern_name": pattern_name,
        "atom_indices": tuple(atom_indices),
        "atom_set": set(atom_indices),
    }


def _collect_smarts_fragments(mol: Chem.Mol, max_nodes: int = DEFAULT_MAX_SMARTS_NODES):
    fragments = []
    for pattern_idx, (pattern_name, pattern) in enumerate(SMARTS_FRAGMENT_PATTERNS):
        matches = mol.GetSubstructMatches(pattern, uniquify=True)
        seen = set()
        for match in matches:
            atom_indices = _sorted_unique_atoms(match)
            if len(atom_indices) == 0:
                continue
            if atom_indices in seen:
                continue
            seen.add(atom_indices)
            fragments.append(_make_fragment_record(pattern_idx, atom_indices, pattern_name))

    if not fragments:
        whole_molecule = tuple(range(mol.GetNumAtoms()))
        fragments = [_make_fragment_record(-1, whole_molecule, "__whole_molecule__")]

    fragments.sort(
        key=lambda item: (
            -len(item["atom_indices"]),
            item["pattern_idx"],
            item["atom_indices"],
        )
    )
    if len(fragments) > max_nodes:
        fragments = fragments[:max_nodes]
    return fragments


def _atomic_numbers_and_degrees(mol: Chem.Mol, atom_indices: tuple[int, ...]):
    atomic_numbers = []
    degrees = []
    total_hs = []
    formal_charges = []
    valences = []
    aromatic_count = 0
    hetero_count = 0
    ring_count = 0
    element_counts = {"C": 0, "N": 0, "O": 0, "S": 0, "P": 0, "F": 0, "Cl": 0, "Br": 0, "I": 0}
    halogen_count = 0
    sp_count = 0
    sp2_count = 0
    sp3_count = 0
    donor_like_count = 0
    acceptor_like_count = 0

    for atom_idx in atom_indices:
        atom = mol.GetAtomWithIdx(int(atom_idx))
        symbol = atom.GetSymbol()
        atomic_numbers.append(float(atom.GetAtomicNum()))
        degrees.append(float(atom.GetDegree()))
        total_hs.append(float(atom.GetTotalNumHs()))
        formal_charges.append(float(atom.GetFormalCharge()))
        valences.append(float(atom.GetTotalValence()))
        aromatic_count += int(atom.GetIsAromatic())
        hetero_count += int(symbol not in {"C", "H"})
        ring_count += int(atom.IsInRing())
        if symbol in element_counts:
            element_counts[symbol] += 1
        if symbol in {"F", "Cl", "Br", "I"}:
            halogen_count += 1
        hybrid = atom.GetHybridization()
        if hybrid == Chem.rdchem.HybridizationType.SP:
            sp_count += 1
        elif hybrid == Chem.rdchem.HybridizationType.SP2:
            sp2_count += 1
        elif hybrid == Chem.rdchem.HybridizationType.SP3:
            sp3_count += 1
        if symbol in {"N", "O", "S"} and atom.GetTotalNumHs() > 0:
            donor_like_count += 1
        if symbol in {"N", "O", "S", "P"} and atom.GetFormalCharge() <= 0:
            acceptor_like_count += 1

    atomic_numbers = np.asarray(atomic_numbers, dtype=np.float32)
    degrees = np.asarray(degrees, dtype=np.float32)
    total_hs = np.asarray(total_hs, dtype=np.float32)
    formal_charges = np.asarray(formal_charges, dtype=np.float32)
    valences = np.asarray(valences, dtype=np.float32)
    atom_count = max(len(atom_indices), 1)
    heavy_atom_count = int(sum(1 for atom_idx in atom_indices if mol.GetAtomWithIdx(int(atom_idx)).GetAtomicNum() > 1))

    stats = np.array(
        [
            1.0 if atom_count == mol.GetNumAtoms() else 0.0,
            float(atom_count),
            float(heavy_atom_count),
            float(hetero_count),
            float(aromatic_count),
            float(ring_count),
            float(degrees.sum()),
            float(degrees.mean()),
            float(degrees.max()),
            float(total_hs.sum()),
            float(formal_charges.sum()),
            float(valences.sum()),
            float(atomic_numbers.mean()),
            float(atomic_numbers.std()),
            float(atomic_numbers.max()),
            float(element_counts["C"]),
            float(element_counts["N"]),
            float(element_counts["O"]),
            float(element_counts["S"]),
            float(element_counts["P"]),
            float(element_counts["F"]),
            float(element_counts["Cl"]),
            float(element_counts["Br"]),
            float(element_counts["I"]),
            float(halogen_count),
            float(sp_count),
            float(sp2_count),
            float(sp3_count),
            float(donor_like_count),
            float(acceptor_like_count),
            float(aromatic_count / atom_count),
            float(hetero_count / atom_count),
            float(ring_count / atom_count),
        ],
        dtype=np.float32,
    )
    return stats


def _fragment_node_feature(mol: Chem.Mol, fragment: dict) -> np.ndarray:
    one_hot = np.zeros(len(SMARTS_FRAGMENT_PATTERNS), dtype=np.float32)
    if fragment["pattern_idx"] >= 0:
        one_hot[int(fragment["pattern_idx"])] = 1.0
    stats = _atomic_numbers_and_degrees(mol, fragment["atom_indices"])
    return np.concatenate([one_hot, stats], axis=0).astype(np.float32)


def _fragment_centroid(mol: Chem.Mol, atom_indices: tuple[int, ...]) -> np.ndarray:
    conf = mol.GetConformer()
    coords = np.array(
        [[float(conf.GetAtomPosition(atom_idx).x), float(conf.GetAtomPosition(atom_idx).y)] for atom_idx in atom_indices],
        dtype=np.float32,
    )
    return coords.mean(axis=0)


def _bridge_bonds(mol: Chem.Mol, atoms_i: set[int], atoms_j: set[int]):
    bridges = []
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        if (begin_idx in atoms_i and end_idx in atoms_j) or (begin_idx in atoms_j and end_idx in atoms_i):
            bridges.append(bond)
    return bridges


def _fragment_edge_feature(
    mol: Chem.Mol,
    fragment_i: dict,
    fragment_j: dict,
    centroid_i: np.ndarray,
    centroid_j: np.ndarray,
) -> np.ndarray:
    shared_atoms = fragment_i["atom_set"] & fragment_j["atom_set"]
    bridges = _bridge_bonds(mol, fragment_i["atom_set"], fragment_j["atom_set"])
    same_pattern = float(fragment_i["pattern_idx"] == fragment_j["pattern_idx"] and fragment_i["pattern_idx"] >= 0)
    single_count = 0
    double_count = 0
    triple_count = 0
    aromatic_count = 0
    for bond in bridges:
        bond_type = bond.GetBondType()
        if bond_type == Chem.rdchem.BondType.SINGLE:
            single_count += 1
        elif bond_type == Chem.rdchem.BondType.DOUBLE:
            double_count += 1
        elif bond_type == Chem.rdchem.BondType.TRIPLE:
            triple_count += 1
        elif bond_type == Chem.rdchem.BondType.AROMATIC:
            aromatic_count += 1

    shared_count = len(shared_atoms)
    atom_count_i = max(len(fragment_i["atom_indices"]), 1)
    atom_count_j = max(len(fragment_j["atom_indices"]), 1)
    feature = np.array(
        [
            float(shared_count > 0),
            float(len(bridges) > 0),
            same_pattern,
            float(shared_count),
            float(shared_count / atom_count_i),
            float(shared_count / atom_count_j),
            float(len(bridges)),
            float(single_count),
            float(double_count),
            float(triple_count),
            float(aromatic_count),
            float(np.linalg.norm(centroid_i - centroid_j)),
        ],
        dtype=np.float32,
    )
    return feature


def _smarts_fragment_graph_from_mol(mol: Chem.Mol):
    _ensure_2d_coords(mol)
    fragments = _collect_smarts_fragments(mol)
    centroids = [_fragment_centroid(mol, fragment["atom_indices"]) for fragment in fragments]
    features = [_fragment_node_feature(mol, fragment) for fragment in fragments]
    pos = [centroid.astype(np.float32) for centroid in centroids]

    edge_index = []
    edge_attr = []
    for (idx_i, fragment_i), (idx_j, fragment_j) in itertools.combinations(enumerate(fragments), 2):
        feature = _fragment_edge_feature(mol, fragment_i, fragment_j, centroids[idx_i], centroids[idx_j])
        if feature[0] <= 0 and feature[1] <= 0:
            continue
        edge_index.append([idx_i, idx_j])
        edge_index.append([idx_j, idx_i])
        edge_attr.append(feature)
        edge_attr.append(feature.copy())

    return len(fragments), features, edge_index, edge_attr, pos


def build_graph_from_smile(smile: str, graph_mode: str = GRAPH_MODE_ATOM):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f"Unable to parse SMILES: {smile}")

    if graph_mode == GRAPH_MODE_ATOM:
        return _atom_graph_from_mol(mol)
    if graph_mode == GRAPH_MODE_SMARTS_FRAGMENTS:
        return _smarts_fragment_graph_from_mol(mol)
    raise ValueError(f"Unsupported graph mode: {graph_mode}")


def smile_to_graph(smile: str):
    return build_graph_from_smile(smile, graph_mode=GRAPH_MODE_ATOM)
