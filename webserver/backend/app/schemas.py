"""Pydantic schemas shared by the API endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    smiles: str = Field(..., description="Input SMILES string")
    compound_id: Optional[str] = None
    name: Optional[str] = None


class BatchPredictRequest(BaseModel):
    items: List[PredictRequest]


class StructureDiffRequest(BaseModel):
    before_smiles: str = Field(..., description="SMILES before structural modification")
    after_smiles: str = Field(..., description="SMILES after structural modification")


class StructureDiffResponse(BaseModel):
    valid: bool
    error: Optional[str] = None
    before_svg: Optional[str] = None
    after_svg: Optional[str] = None
    before_highlight_atoms: List[int] = Field(default_factory=list)
    after_highlight_atoms: List[int] = Field(default_factory=list)
    common_atom_count: int = 0


class MoleculeProperties(BaseModel):
    MW: float = 0.0
    TPSA: float = 0.0
    LogP: float = 0.0
    HBD: int = 0
    HBA: int = 0
    rotatable_bonds: int = 0
    formal_charge: int = 0


class AtomAttribution(BaseModel):
    atom_index: int
    score: float


class PredictionResponse(BaseModel):
    compound_id: Optional[str] = None
    name: Optional[str] = None
    input_smiles: str
    canonical_smiles: Optional[str] = None
    valid: bool
    error: Optional[str] = None
    bbb_probability: float = 0.0
    raw_bbb_probability: Optional[float] = None
    calibrated_bbb_probability: Optional[float] = None
    predicted_class: str = "Invalid"
    calibrated_confidence: float = 0.0
    confidence_label: str = "Low"
    fold_probabilities: List[float] = Field(default_factory=list)
    fold_probability_std: float = 0.0
    model_runtime_seconds: Optional[float] = None
    applicability_domain: str = "Out-of-domain"
    max_tanimoto_similarity: float = 0.0
    properties: MoleculeProperties = Field(default_factory=MoleculeProperties)
    favorable_fragments: List[str] = Field(default_factory=list)
    unfavorable_fragments: List[str] = Field(default_factory=list)
    warning_flags: List[str] = Field(default_factory=list)
    reliability_notes: List[str] = Field(default_factory=list)
    atom_attributions: List[AtomAttribution] = Field(default_factory=list)
    molecule_svg: Optional[str] = None
    umap_svg: Optional[str] = None
    attribution_note: Optional[str] = None
    recommendation: str = "Do not rely"
    interpretation: str = ""
    rank_score: float = 0.0


class HealthResponse(BaseModel):
    status: str
    app_name: str
    model_mode: str
    rdkit_available: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_mode: str
    prediction_endpoint: str
    intended_use: str
    limitations: List[str]
    applicability_domain_rules: Dict[str, Any]
    thresholds: Dict[str, Any]
