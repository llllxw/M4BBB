# M4BBB Web Server Deployment Notes

This document describes deployment of the real M4BBB Web Server.

## Runtime Asset Layout

Prepare the final model assets on the deployment server:

```text
/srv/m4bbb_runtime/
  code/                 # M4BBB inference code, including infer.py
  weights/              # brainpen_fold_0.pt ... brainpen_fold_4.pt and cv5_oof_predictions_with_meta_valid.tsv
  molformer/            # MoLFormer-XL-both-10pct model files
  descriptors/          # rdkit_descriptors_stats.pkl
  unimol/               # unimolv2_84m_embeddings.pkl
  data/                 # Dataset.csv
  calibration/          # temperature_fit_summary.tsv
  umap/                 # Optional UMAP coordinate TSV files
```

## Production Docker Compose

```bash
cd webserver
cp .env.production.example .env
# Edit M4BBB_RUNTIME_ROOT, M4BBB_DEVICE, and ports if needed.
docker compose -f docker-compose.prod.yml --env-file .env up --build -d
```

For CPU-only deployment, set:

```text
M4BBB_DEVICE=cpu
```

For GPU deployment, set a CUDA device such as:

```text
M4BBB_DEVICE=cuda:0
```

The backend image must include the deep-learning stack required by `code/infer.py`, including PyTorch, PyTorch Geometric, Transformers, RDKit, and related dependencies.

## Health Checks

```bash
curl http://SERVER_HOST:8000/api/health
curl http://SERVER_HOST:8000/api/model_info
```

The health endpoint should report real model mode and RDKit availability.

## Frontend Access

Open:

```text
http://SERVER_HOST/
```

The frontend calls the backend through the configured API base URL.
