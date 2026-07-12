from __future__ import annotations

from typing import List

import numpy as np
from rdkit import Chem


def generate_smiles_views(smile: str, num_views: int, seed: int, ensure_count: bool = True) -> List[str]:
    if num_views <= 1:
        return [smile]

    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return [smile]

    views = [smile]
    seen = {smile}
    rng = np.random.default_rng(seed)
    max_attempts = max(num_views * 8, 16)

    for _ in range(max_attempts):
        try:
            atom_order = [int(idx) for idx in rng.permutation(mol.GetNumAtoms()).tolist()]
            randomized_mol = Chem.RenumberAtoms(mol, atom_order)
            randomized = Chem.MolToSmiles(
                randomized_mol,
                canonical=False,
                isomericSmiles=True,
            )
        except Exception:
            randomized = smile

        if randomized not in seen:
            seen.add(randomized)
            views.append(randomized)
        if len(views) >= num_views:
            break

    if ensure_count and views:
        unique_views = list(views)
        while len(views) < num_views:
            views.append(unique_views[len(views) % len(unique_views)])

    return views[:num_views]
