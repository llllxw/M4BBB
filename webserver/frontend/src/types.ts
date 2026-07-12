export type PredictedClass = "BBB+" | "BBB-" | "Invalid";
export type ConfidenceLabel = "High" | "Medium" | "Low";
export type ApplicabilityDomain = "Core" | "Boundary" | "Out-of-domain";
export type Recommendation = "Advance" | "Manual review" | "Experimental validation" | "Do not rely";

export interface PredictRequest {
  smiles: string;
  compound_id?: string;
  name?: string;
}

export interface MoleculeProperties {
  MW: number;
  TPSA: number;
  LogP: number;
  HBD: number;
  HBA: number;
  rotatable_bonds: number;
  formal_charge: number;
}

export interface AtomAttribution {
  atom_index: number;
  score: number;
}

export interface PredictionResponse {
  compound_id?: string;
  name?: string;
  input_smiles: string;
  canonical_smiles?: string;
  valid: boolean;
  error?: string;
  bbb_probability: number;
  raw_bbb_probability?: number;
  calibrated_bbb_probability?: number;
  predicted_class: PredictedClass;
  calibrated_confidence: number;
  confidence_label: ConfidenceLabel;
  fold_probabilities?: number[];
  fold_probability_std?: number;
  model_runtime_seconds?: number;
  applicability_domain: ApplicabilityDomain;
  max_tanimoto_similarity: number;
  properties: MoleculeProperties;
  favorable_fragments: string[];
  unfavorable_fragments: string[];
  warning_flags: string[];
  reliability_notes: string[];
  atom_attributions: AtomAttribution[];
  molecule_svg?: string;
  umap_svg?: string;
  attribution_note?: string;
  recommendation: Recommendation;
  interpretation: string;
  rank_score: number;
}

export interface StructureDiffRequest {
  before_smiles: string;
  after_smiles: string;
}

export interface StructureDiffResponse {
  valid: boolean;
  error?: string;
  before_svg?: string;
  after_svg?: string;
  before_highlight_atoms: number[];
  after_highlight_atoms: number[];
  common_atom_count: number;
}

export interface ExampleMolecule {
  compound_id: string;
  name: string;
  smiles: string;
  category: string;
}

export interface ModelInfo {
  model_name: string;
  model_version: string;
  model_mode: string;
  prediction_endpoint: string;
  intended_use: string;
  limitations: string[];
  applicability_domain_rules: Record<string, unknown>;
  thresholds: Record<string, unknown>;
}
