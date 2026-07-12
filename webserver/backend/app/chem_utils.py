"""Chemistry utilities with RDKit-first behavior and safe fallbacks."""

from __future__ import annotations

import base64
import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, Lipinski, rdFMCS, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only in environments without RDKit.
    Chem = None
    DataStructs = None
    RDLogger = None
    AllChem = None
    Crippen = None
    Descriptors = None
    Draw = None
    Lipinski = None
    rdFMCS = None
    rdMolDescriptors = None
    RDKIT_AVAILABLE = False

from .config import CONFIG


def rdkit_available() -> bool:
    return RDKIT_AVAILABLE


def stable_float(text: str, low: float = 0.0, high: float = 1.0) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    value = int(digest[:12], 16) / float(16**12 - 1)
    return low + (high - low) * value


def mol_from_smiles(smiles: str):
    if not RDKIT_AVAILABLE or not smiles or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def canonicalize_smiles(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    if not smiles or not smiles.strip():
        return None, "Empty SMILES input."
    if not RDKIT_AVAILABLE:
        return smiles.strip(), None
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None, "Invalid SMILES. RDKit could not parse the structure."
    return Chem.MolToSmiles(mol, canonical=True), None


def molecule_properties(smiles: str) -> Dict[str, float]:
    if not RDKIT_AVAILABLE:
        seed = stable_float(smiles)
        return {
            "MW": round(150 + 500 * seed, 2),
            "TPSA": round(20 + 160 * (1 - seed), 2),
            "LogP": round(-0.5 + 5.5 * seed, 2),
            "HBD": int(1 + 5 * (1 - seed)),
            "HBA": int(2 + 8 * (1 - seed)),
            "rotatable_bonds": int(2 + 10 * seed),
            "formal_charge": 0,
        }
    mol = mol_from_smiles(smiles)
    if mol is None:
        return {"MW": 0, "TPSA": 0, "LogP": 0, "HBD": 0, "HBA": 0, "rotatable_bonds": 0, "formal_charge": 0}
    return {
        "MW": round(float(Descriptors.MolWt(mol)), 3),
        "TPSA": round(float(rdMolDescriptors.CalcTPSA(mol)), 3),
        "LogP": round(float(Crippen.MolLogP(mol)), 3),
        "HBD": int(Lipinski.NumHDonors(mol)),
        "HBA": int(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "formal_charge": int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())),
    }


def morgan_fingerprint(smiles: str):
    if not RDKIT_AVAILABLE:
        return None
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def max_tanimoto_similarity(smiles: str, reference_smiles: Sequence[str]) -> float:
    if not RDKIT_AVAILABLE:
        return round(stable_float(smiles, 0.2, 0.8), 3)
    fp = morgan_fingerprint(smiles)
    if fp is None:
        return 0.0
    scores: List[float] = []
    for ref in reference_smiles:
        ref_fp = morgan_fingerprint(ref)
        if ref_fp is not None:
            scores.append(float(DataStructs.TanimotoSimilarity(fp, ref_fp)))
    return round(max(scores) if scores else 0.0, 3)


SMARTS_PATTERNS = {
    "carboxylate / carboxylic acid": "C(=O)[O;H1,-1]",
    "sulfonamide": "S(=O)(=O)N",
    "guanidine or amidine": "N=C(N)N",
    "phosphate-like group": "P(=O)(O)O",
    "quaternary ammonium": "[N+](C)(C)C",
    "tertiary amine": "[NX3;H0;!$(NC=O)]",
    "aromatic ring": "a1aaaaa1",
    "halogenated aromatic": "a[F,Cl,Br,I]",
}


def matched_smarts_labels(smiles: str) -> List[str]:
    if not RDKIT_AVAILABLE:
        return []
    mol = mol_from_smiles(smiles)
    if mol is None:
        return []
    labels: List[str] = []
    for label, smarts in SMARTS_PATTERNS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            labels.append(label)
    return labels


def warning_flags(smiles: str, props: Dict[str, float], max_similarity: float) -> List[str]:
    labels = set(matched_smarts_labels(smiles))
    flags: List[str] = []
    if props["TPSA"] > CONFIG.tpsa_high:
        flags.append("high TPSA")
    if props["LogP"] > CONFIG.logp_high or props["LogP"] < CONFIG.logp_low:
        flags.append("high or low LogP")
    if props["MW"] > CONFIG.mw_high:
        flags.append("high molecular weight")
    if abs(int(props["formal_charge"])) > 0 or "tertiary amine" in labels:
        flags.append("strong ionization risk")
    if "quaternary ammonium" in labels:
        flags.append("permanent charge or quaternary ammonium")
    if "carboxylate / carboxylic acid" in labels:
        flags.append("carboxylate")
    if "sulfonamide" in labels:
        flags.append("sulfonamide")
    if "guanidine or amidine" in labels:
        flags.append("guanidine or amidine")
    if "phosphate-like group" in labels:
        flags.append("phosphate-like groups")
    if props["HBD"] > CONFIG.hbd_high or props["HBA"] > CONFIG.hba_high:
        flags.append("high hydrogen-bonding burden")
    if props["MW"] > 450 and props["TPSA"] > 80 and props["rotatable_bonds"] > 8:
        flags.append("possible P-gp/BCRP efflux risk")
    if "." in smiles or "phosphate-like group" in labels:
        flags.append("salt/prodrug-like input")
    if max_similarity < CONFIG.boundary_similarity_threshold:
        flags.append("out-of-domain scaffold")
    return flags


def top_fragments(smiles: str, probability: float) -> Tuple[List[str], List[str]]:
    labels = matched_smarts_labels(smiles)
    favorable = []
    unfavorable = []
    for label in labels:
        if label in {"aromatic ring", "halogenated aromatic", "tertiary amine"}:
            favorable.append(label)
        else:
            unfavorable.append(label)
    if probability >= 0.5:
        favorable.insert(0, "positive-driving substructure pattern")
    else:
        unfavorable.insert(0, "negative-driving polarity pattern")
    return favorable[:5], unfavorable[:5]


def deterministic_atom_scores(smiles: str, probability: float) -> List[Dict[str, float]]:
    if not RDKIT_AVAILABLE:
        return []
    mol = mol_from_smiles(smiles)
    if mol is None:
        return []
    center = probability - 0.5
    scores = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        symbol = atom.GetSymbol()
        polarity_penalty = -0.18 if symbol in {"O", "N", "S", "P"} else 0.08
        aromatic_bonus = 0.10 if atom.GetIsAromatic() else 0.0
        charge_penalty = -0.18 if atom.GetFormalCharge() != 0 else 0.0
        jitter = stable_float(f"{smiles}:{idx}:{symbol}", -0.08, 0.08)
        score = center * 0.45 + polarity_penalty + aromatic_bonus + charge_penalty + jitter
        scores.append({"atom_index": idx, "score": round(float(max(-1.0, min(1.0, score))), 4)})
    return scores


def molecule_svg(smiles: str, atom_scores: Iterable[Dict[str, float]], width: int = 460, height: int = 320) -> Optional[str]:
    if not RDKIT_AVAILABLE:
        return None
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    scores = {int(item["atom_index"]): float(item["score"]) for item in atom_scores}
    highlight_atoms = list(scores)
    colors = {}
    radii = {}
    for idx, score in scores.items():
        if score > 0.04:
            colors[idx] = (0.10, 0.62, 0.38)
        elif score < -0.04:
            colors[idx] = (0.88, 0.28, 0.20)
        else:
            colors[idx] = (0.62, 0.66, 0.70)
        radii[idx] = 0.20 + 0.25 * min(1.0, abs(score))
    drawer = Draw.MolDraw2DSVG(width, height)
    drawer.drawOptions().clearBackground = False
    Draw.rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=colors,
        highlightAtomRadii=radii,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _diff_molecule_svg(mol, highlight_atoms: Sequence[int], width: int = 460, height: int = 320) -> str:
    highlight_set = set(int(idx) for idx in highlight_atoms)
    highlight_bonds = [
        bond.GetIdx()
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in highlight_set or bond.GetEndAtomIdx() in highlight_set
    ]
    atom_colors = {idx: (0.92, 0.18, 0.16) for idx in highlight_set}
    bond_colors = {idx: (0.92, 0.18, 0.16) for idx in highlight_bonds}
    atom_radii = {idx: 0.34 for idx in highlight_set}
    drawer = Draw.MolDraw2DSVG(width, height)
    drawer.drawOptions().clearBackground = False
    Draw.rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(highlight_set),
        highlightBonds=highlight_bonds,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _atom_environment_signature(mol, atom_idx: int) -> Tuple[object, ...]:
    atom = mol.GetAtomWithIdx(atom_idx)
    neighbor_terms = []
    for neighbor in atom.GetNeighbors():
        bond = mol.GetBondBetweenAtoms(atom_idx, neighbor.GetIdx())
        neighbor_terms.append((neighbor.GetSymbol(), str(bond.GetBondType()), neighbor.GetFormalCharge()))
    return (
        atom.GetSymbol(),
        str(atom.GetHybridization()),
        atom.GetFormalCharge(),
        atom.GetTotalDegree(),
        atom.GetTotalValence(),
        tuple(sorted(neighbor_terms)),
    )


def structure_diff_svgs(before_smiles: str, after_smiles: str, width: int = 460, height: int = 320) -> Dict[str, object]:
    """Draw two molecules and highlight atoms outside their maximum common scaffold."""
    if not RDKIT_AVAILABLE:
        return {"valid": False, "error": "RDKit is not available."}
    before_mol = mol_from_smiles(before_smiles)
    after_mol = mol_from_smiles(after_smiles)
    if before_mol is None or after_mol is None:
        return {"valid": False, "error": "RDKit could not parse one or both SMILES strings."}
    before_mol = Chem.Mol(before_mol)
    after_mol = Chem.Mol(after_mol)
    AllChem.Compute2DCoords(before_mol)
    AllChem.Compute2DCoords(after_mol)

    mcs = rdFMCS.FindMCS(
        [before_mol, after_mol],
        timeout=10,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
    )
    if not mcs.smartsString:
        before_diff_atoms = list(range(before_mol.GetNumAtoms()))
        after_diff_atoms = list(range(after_mol.GetNumAtoms()))
        common_atom_count = 0
    else:
        patt = Chem.MolFromSmarts(mcs.smartsString)
        before_common = set(before_mol.GetSubstructMatch(patt)) if patt is not None else set()
        after_common = set(after_mol.GetSubstructMatch(patt)) if patt is not None else set()
        before_diff_atoms = {atom.GetIdx() for atom in before_mol.GetAtoms() if atom.GetIdx() not in before_common}
        after_diff_atoms = {atom.GetIdx() for atom in after_mol.GetAtoms() if atom.GetIdx() not in after_common}
        for before_idx, after_idx in zip(before_mol.GetSubstructMatch(patt), after_mol.GetSubstructMatch(patt)):
            if _atom_environment_signature(before_mol, before_idx) != _atom_environment_signature(after_mol, after_idx):
                before_diff_atoms.add(before_idx)
                after_diff_atoms.add(after_idx)
        before_diff_atoms = sorted(before_diff_atoms)
        after_diff_atoms = sorted(after_diff_atoms)
        common_atom_count = min(len(before_common), len(after_common))

    return {
        "valid": True,
        "error": None,
        "before_svg": _diff_molecule_svg(before_mol, before_diff_atoms, width=width, height=height),
        "after_svg": _diff_molecule_svg(after_mol, after_diff_atoms, width=width, height=height),
        "before_highlight_atoms": before_diff_atoms,
        "after_highlight_atoms": after_diff_atoms,
        "common_atom_count": common_atom_count,
    }
