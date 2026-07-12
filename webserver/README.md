# M4BBB Web Server

This folder contains the source code of the M4BBB Web Server, a web-accessible platform for explainable blood-brain barrier permeability prediction.

The frontend is implemented with React and Vite. The backend is implemented with FastAPI and calls the final five-fold M4BBB inference pipeline in real-model mode.

## Functions

- Single-compound BBB permeability prediction from SMILES.
- Batch screening from pasted SMILES or CSV upload.
- BBB+ probability, predicted class, calibrated confidence, applicability-domain status, physicochemical descriptors, warning flags, and triage recommendation.
- Live atom-level attribution based on the final SMARTS-fragment graph branch.
- UMAP-based chemical-space context when precomputed coordinates are available.
- Matched-pair optimization example page.
- Benchmark and external independent test-set downloads.

## Folder Structure

```text
webserver/
  backend/
    app/                 FastAPI application
    scripts/             Live attribution helper script
    tests/               Backend tests
  frontend/
    src/                 React/Vite source code
    public/              Static assets and downloadable CSV files
  examples/
  docker-compose.prod.yml
  .env.production.example
```

## Backend

```bash
cd webserver/backend
python -m pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The backend expects the final M4BBB runtime assets to be provided through environment variables. The default runtime root is:

```text
/opt/m4bbb
```

See `../MODEL_ASSETS.md` for the expected runtime asset layout.

## Frontend

```bash
cd webserver/frontend
npm install
npm run dev
```

If the backend is not running on `http://localhost:8000`, set:

```bash
VITE_API_BASE_URL=http://your-backend-host:8000 npm run dev
```

## Production Docker Template

```bash
cd webserver
cp .env.production.example .env
docker compose -f docker-compose.prod.yml --env-file .env up --build -d
```

The production compose file mounts runtime assets into `/opt/m4bbb` inside the backend container.

## Health Checks

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/model_info
```

The health endpoint should report real model mode and RDKit availability.

## Input CSV Format

Batch CSV files should contain:

```text
compound_id,smiles,name
```

`name` is optional.

## Notes

M4BBB is intended for first-pass BBB permeability evaluation and medicinal-chemistry prioritization. The model output should be interpreted together with applicability-domain status, confidence, warning flags, and expert review.
