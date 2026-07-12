# Runtime Assets for the Final M4BBB Model

This repository intentionally keeps large checkpoints and pretrained-model assets outside Git.

## Required Assets

Place assets in the following layout for script-based reproduction:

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

For the Docker webserver runtime, the same assets can be mounted as:

```text
/opt/m4bbb/
  code/
  weights/
  molformer/
  descriptors/
  unimol/
  data/
  calibration/
  umap/
```

The webserver reads these paths through environment variables defined in `webserver/docker-compose.prod.yml`.
