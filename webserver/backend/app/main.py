"""FastAPI application for the M4BBB Web Server."""

from __future__ import annotations

import csv
import io
from typing import List

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .applicability import ad_rules
from .chem_utils import rdkit_available, structure_diff_svgs
from .config import CONFIG, model_limitations
from .example_data import EXAMPLE_MOLECULES
from .predictor import load_predictor
from .schemas import (
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictionResponse,
    StructureDiffRequest,
    StructureDiffResponse,
)

app = FastAPI(title=CONFIG.app_name, version=CONFIG.model_version)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = load_predictor()


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=CONFIG.app_name,
        model_mode=predictor.mode,
        rdkit_available=rdkit_available(),
    )


@app.get("/api/model_info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(
        model_name=CONFIG.model_name,
        model_version=CONFIG.model_version,
        model_mode=predictor.mode,
        prediction_endpoint="/api/predict",
        intended_use="First-pass ranking and triage for BBB permeability candidates.",
        limitations=model_limitations(predictor.mode),
        applicability_domain_rules=ad_rules(),
        thresholds={
            "probability_threshold": CONFIG.probability_threshold,
            "high_confidence": CONFIG.high_confidence_threshold,
            "medium_confidence": CONFIG.medium_confidence_threshold,
            "high_similarity": CONFIG.high_similarity_threshold,
            "core_similarity": CONFIG.core_similarity_threshold,
            "boundary_similarity": CONFIG.boundary_similarity_threshold,
            "max_batch_size": CONFIG.max_batch_size,
        },
    )


@app.get("/api/examples")
def examples():
    return EXAMPLE_MOLECULES


@app.post("/api/predict", response_model=PredictionResponse)
def predict(item: PredictRequest) -> PredictionResponse:
    return predictor.predict_one(item)


@app.post("/api/structure_diff", response_model=StructureDiffResponse)
def structure_diff(item: StructureDiffRequest) -> StructureDiffResponse:
    return StructureDiffResponse(**structure_diff_svgs(item.before_smiles, item.after_smiles))


def _items_from_csv(content: bytes) -> List[PredictRequest]:
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "smiles" not in {field.lower() for field in reader.fieldnames}:
        raise HTTPException(status_code=400, detail="CSV must contain a smiles column.")
    field_map = {field.lower(): field for field in reader.fieldnames}
    items: List[PredictRequest] = []
    for idx, row in enumerate(reader, start=1):
        smiles = row.get(field_map["smiles"], "").strip()
        if not smiles:
            continue
        items.append(
            PredictRequest(
                compound_id=row.get(field_map.get("compound_id", ""), None) or f"row-{idx}",
                name=row.get(field_map.get("name", ""), None),
                smiles=smiles,
            )
        )
    return items


def _items_from_text(text: str) -> List[PredictRequest]:
    items: List[PredictRequest] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.replace("\t", ",").split(",")]
        smiles = parts[0]
        name = parts[1] if len(parts) > 1 else None
        items.append(PredictRequest(compound_id=f"paste-{idx}", name=name, smiles=smiles))
    return items


@app.post("/api/batch_predict", response_model=List[PredictionResponse])
async def batch_predict(request: Request, file: UploadFile | None = File(default=None)) -> List[PredictionResponse]:
    if file is not None:
        items = _items_from_csv(await file.read())
    else:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            payload = await request.json()
            if isinstance(payload, list):
                items = [PredictRequest(**row) for row in payload]
            else:
                items = BatchPredictRequest(**payload).items
        else:
            items = _items_from_text((await request.body()).decode("utf-8"))
    if len(items) > CONFIG.max_batch_size:
        raise HTTPException(status_code=413, detail=f"Batch size exceeds {CONFIG.max_batch_size} molecules.")
    return predictor.predict_batch(items)
