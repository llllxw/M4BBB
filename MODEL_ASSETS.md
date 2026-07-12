# Runtime Assets for the Final M4BBB Model

This repository intentionally keeps large checkpoints and pretrained-model assets outside Git.

## Required Assets

Place assets in the following layout for script-based reproduction:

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
