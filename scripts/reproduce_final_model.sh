#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"

export PYTHONPATH="$ROOT/code:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATA_DIR="$ROOT/data"
EMBED_DIR="$DATA_DIR/embeddings_pre_new36"
PROCESSED_DIR="$DATA_DIR/processed_pre_new_full_d7_500_smarts_fp_sorted"
RESULT_DIR="$ROOT/results/exp_pre_new_full_fpcombo_d7_500_smarts_fp_sorted_nodesc_arch_flatconcat_rerun"
MOLFORMER_PATH="$ROOT/models/molformer/MoLFormer-XL-both-10pct"

"$PYTHON_BIN" -u "$ROOT/code/preprocess_full_multimodal.py" \
  --input_csv "$DATA_DIR/dataset.csv" \
  --embed_dir "$EMBED_DIR" \
  --processed_dir "$PROCESSED_DIR" \
  --fingerprint_cache "$EMBED_DIR/combined_fingerprints.pkl" \
  --graph_mode smarts_fragments \
  --smiles_encoder_type molformer \
  --smiles_encoder_path "$MOLFORMER_PATH" \
  --duplicate_mode keep_all

"$PYTHON_BIN" -u "$ROOT/code/train.py" \
  --processed_dir "$PROCESSED_DIR" \
  --output_dir "$RESULT_DIR" \
  --device "$DEVICE" \
  --num_epoch 120 \
  --patience 20 \
  --graph_mode smarts_fragments \
  --graph_backbone gine-vn \
  --smiles_encoder_type molformer \
  --smiles_encoder_path "$MOLFORMER_PATH" \
  --use_fingerprint_branch \
  --disable_descriptor_branch \
  --fusion_type flat_concat
