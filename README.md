# M4BBB: Multimodal Blood-Brain Barrier Permeability Prediction

M4BBB is an interpretable multimodal deep learning framework for binary blood-brain barrier (BBB) permeability prediction. The final model integrates four complementary molecular views from SMILES: SMARTS-fragment molecular graphs, MoLFormer SMILES representations, UniMol2 3D molecular embeddings, and combined structural fingerprints. The selected classifier uses flat-concatenation fusion and outputs BBB+ probability, calibrated confidence, and applicability-domain information.

This repository is a clean submission package containing only the final M4BBB model code, final benchmark data, external independent test set, reproduction scripts, and webserver source code.

## News

- `2026-06`: Final flat-concatenation M4BBB model and webserver source code prepared for manuscript submission.
- `2026-06`: External independent validation set and webserver downloadable datasets added.

## Directory Structure

```text
M4BBB-submission/
  code/                         Final model preprocessing, training, and inference code
  data/
    dataset.csv                 Final benchmark dataset used for model development
    external_independent_test_set.csv
  scripts/
    reproduce_final_model.sh
  webserver/                    React + FastAPI source code for the M4BBB Web Server
  requirements.txt              Core Python dependencies for model training/inference
```

## Final Model Configuration

The final model corresponds to:

```text
exp_pre_new_full_fpcombo_d7_500_smarts_fp_sorted_nodesc_arch_flatconcat_rerun
```

The final configuration uses:

- Task: binary BBB permeability prediction (`BBB+` vs `BBB-`).
- Molecular graph: SMARTS-fragment graph representation.
- Graph encoder: GINE-VN backbone.
- SMILES branch: MoLFormer encoder.
- 3D branch: UniMol2 84M molecular embedding.
- Fingerprint branch: concatenated ECFP, MACCS, and RDKit fingerprints.
- Descriptor branch: disabled in the final no-descriptor model.
- Fusion strategy: flat concatenation.
- Evaluation protocol: five-fold cross-validation.

## Environment

The model code was developed with Python 3.8.20. Install dependencies with:

```bash
conda create -n m4bbb python=3.8 -y
conda activate m4bbb
pip install -r requirements.txt
```

The exact PyTorch/PyG installation command may depend on CUDA and system configuration. Please install PyTorch and PyTorch Geometric versions compatible with your server before running model training or inference.

## Data

The final benchmark dataset is provided at:

```text
data/dataset.csv
```

The external independent validation set used in the manuscript is provided at:

```text
data/external_independent_test_set.csv
```

The benchmark dataset contains four columns:

```text
ID, Name, SMILES, Label
```

where `Label=1` denotes BBB-permeable compounds and `Label=0` denotes BBB-non-permeable compounds.

## Runtime Assets

Large runtime assets are not committed to this repository. To reproduce the final model or run the real webserver backend, prepare the following files/directories:

```text
models/molformer/MoLFormer-XL-both-10pct/
data/embeddings_pre_new36/unimolv2_84m_embeddings.pkl
data/embeddings_pre_new36/combined_fingerprints.pkl
data/embeddings_pre_new/rdkit_descriptors_stats.pkl
results/exp_pre_new_full_fpcombo_d7_500_smarts_fp_sorted_nodesc_arch_flatconcat_rerun/
  brainpen_fold_0.pt
  brainpen_fold_1.pt
  brainpen_fold_2.pt
  brainpen_fold_3.pt
  brainpen_fold_4.pt
  cv5_oof_predictions_with_meta_valid.tsv
results/exp_pre_new_full_fpcombo_d7_500_smarts_fp_sorted_nodesc_arch_flatconcat_rerun_calibration/
  temperature_fit_summary.tsv
```

For public release, these large files should be distributed through a release archive, institutional server, or external data repository such as Zenodo.

## Reproduce the Final Model

Run preprocessing and five-fold model training with:

```bash
bash scripts/reproduce_final_model.sh
```

The script runs:

```bash
python code/preprocess_full_multimodal.py
python code/train.py
```

with the final SMARTS-fragment graph, MoLFormer, UniMol2, fingerprint, no-descriptor, and flat-concatenation settings.

## Inference

After preparing final fold checkpoints, run ensemble inference with:

```bash
python code/infer.py \
  --input_csv data/external_independent_test_set.csv \
  --output_dir results/external_inference \
  --weights_dir results/exp_pre_new_full_fpcombo_d7_500_smarts_fp_sorted_nodesc_arch_flatconcat_rerun \
  --graph_mode smarts_fragments \
  --graph_backbone gine-vn \
  --smiles_encoder_type molformer \
  --smiles_encoder_path models/molformer/MoLFormer-XL-both-10pct \
  --use_fingerprint_branch \
  --disable_descriptor_branch \
  --fusion_type flat_concat
```

## Web Server

The webserver source code is provided in:

```text
webserver/
```

It contains a FastAPI backend and a React/Vite frontend. The webserver supports single-compound prediction, batch screening, data download, documentation, matched-pair optimization examples, applicability-domain assessment, confidence reporting, warning flags, and live atom-level attribution.

See `webserver/README.md` and `webserver/DEPLOYMENT.md` for local and Docker deployment instructions.

## Citation

If you use this code or dataset, please cite the M4BBB manuscript after publication.
