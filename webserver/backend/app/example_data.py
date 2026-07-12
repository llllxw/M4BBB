"""Example molecules and fallback reference chemistry for the web interface."""

from __future__ import annotations

EXAMPLE_MOLECULES = [
    {
        "compound_id": "EX-BBBP-001",
        "name": "Caffeine",
        "smiles": "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
        "category": "High-confidence BBB+ style example",
    },
    {
        "compound_id": "EX-BBBN-001",
        "name": "Fexofenadine",
        "smiles": "CC(C)(C(=O)O)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",
        "category": "High-confidence BBB- style example",
    },
    {
        "compound_id": "EX-BDR-001",
        "name": "Acetaminophen",
        "smiles": "CC(=O)NC1=CC=C(O)C=C1",
        "category": "Near-threshold ambiguous example",
    },
    {
        "compound_id": "EX-RISK-001",
        "name": "Loperamide",
        "smiles": "CN(C)C(=O)C(CCN1CCC(O)(CC1)c1ccc(Cl)cc1)(c1ccccc1)c1ccccc1",
        "category": "High-confidence with structural risk example",
    },
    {
        "compound_id": "EX-OOD-001",
        "name": "Heparin-like fragment",
        "smiles": "O=S(=O)(O)OCC(O)C(O)C(O)C(O)CO",
        "category": "Out-of-domain example",
    },
]


# Fallback reference set used only if training-set fingerprints are unavailable.
REFERENCE_SMILES = [
    "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
    "CC(=O)NC1=CC=C(O)C=C1",
    "CN1CCC[C@H]1c1cccnc1",
    "COc1ccc2c(c1)OCO2",
    "CN(C)CCC=C1c2ccccc2CCc2ccccc21",
    "CC(C)(C(=O)O)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",
    "C[N+](C)(C)CCO",
    "O=C(O)c1ccccc1",
    "NC(=N)NCCCC(N)C(=O)O",
    "O=P(O)(O)OCC1OC(O)C(O)C(O)C1O",
]
