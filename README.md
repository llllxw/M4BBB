# M4BBB: Multimodal Blood-Brain Barrier Permeability Prediction

M4BBB is an interpretable multimodal deep learning framework for binary blood-brain barrier (BBB) permeability prediction. The final model integrates four complementary molecular views from SMILES: SMARTS-fragment molecular graphs, MoLFormer SMILES representations, UniMol2 3D molecular embeddings, and combined structural fingerprints. The selected classifier uses flat-concatenation fusion and outputs BBB+ probability, calibrated confidence, and applicability-domain information.

This repository is a clean submission package containing only the final M4BBB model code, final benchmark data, external independent test set, reproduction scripts, and webserver source code.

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

The released model is identified as:

```text
M4BBB v1.0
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
data/m4bbb_features/unimolv2_84m_embeddings.pkl
data/m4bbb_features/combined_fingerprints.pkl
data/m4bbb_features/rdkit_descriptors_stats.pkl
results/m4bbb/
  m4bbb_fold_0.pt
  m4bbb_fold_1.pt
  m4bbb_fold_2.pt
  m4bbb_fold_3.pt
  m4bbb_fold_4.pt
  m4bbb_oof_predictions.tsv
results/m4bbb_calibration/
  m4bbb_temperature_calibration.tsv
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
  --weights_dir results/m4bbb \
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
