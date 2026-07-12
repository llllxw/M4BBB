"""Attribution rendering helpers for the M4BBB Web Server."""

from __future__ import annotations

from typing import Dict, List

from .chem_utils import molecule_svg


def attribution_svg(smiles: str, atom_scores: List[Dict[str, float]]) -> str | None:
    return molecule_svg(smiles, atom_scores)
