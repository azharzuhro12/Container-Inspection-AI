"""Production-style FastAPI Service for Maritime Container Inspection AI.

Exposes standardized JSON endpoints for Gate Operating Systems (GOS) and
Terminal Operating Systems (TOS, e.g., iStow / Navis N4):
- GET  /health
- POST /api/v1/validate-bic
- POST /api/v1/inspect

Run locally:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from api.schemas import HealthResponse, ISO6346Response, ISO6346ValidateRequest, InspectionResponse
from src import __version__
from src.ocr_iso6346 import validate_iso6346
from src.pipeline import ContainerInspectionPipeline
from src.storage import InspectionStore, determine_gate_action


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load detection & severity models and SQLite audit store once on startup."""
    weights_path = os.getenv("YOLO_WEIGHTS_PATH", "weights/best_damage.pt")
    bic_weights_path = os.getenv("YOLO_BIC_WEIGHTS_PATH", "weights/best_bic.pt")
    reg_path = os.getenv("SEVERITY_MODEL_PATH", "weights/severity_model.joblib")
    db_path = os.getenv("INSPECTION_DB_PATH", "data/inspections.db")
    device = os.getenv("INFERENCE_DEVICE", "cpu")
    enable_ocr = os.getenv("ENABLE_OCR", "true").lower() in {"1", "true", "yes"}

    app.state.pipeline = ContainerInspectionPipeline(
        yolo_weights_path=weights_path,
        bic_weights_path=bic_weights_path,
        regression_model_path=reg_path,
        conf_threshold=0.25,
        device=device,
        enable_ocr=enable_ocr,
    )
    app.state.store = InspectionStore(db_path=db_path)
    yield


app = FastAPI(
    title="Maritime Container Inspection AI — Gate & TOS API",
    description=(
        "REST API layanan inspeksi visual peti kemas: Deteksi Kerusakan (YOLO), "
        "OCR & Validasi Kode BIC ISO 6346, serta Regresi Skor Keparahan (0–100)."
    ),
    version=__version__,
    lifespan=lifespan,
)


def _get_pipeline() -> ContainerInspectionPipeline:
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Inference pipeline not initialized.")
    return pipeline


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    pipeline = _get_pipeline()
    return HealthResponse(
        version=__version__,
        detector_backend=pipeline.detector.backend,
        regressor_model=pipeline.regressor.model_type,
        regressor_fitted=pipeline.regressor.is_fitted,
    )


@app.post("/api/v1/validate-bic", response_model=ISO6346Response, tags=["ISO 6346"])
def validate_bic_endpoint(payload: ISO6346ValidateRequest) -> ISO6346Response:
    result = validate_iso6346(
        payload.code,
        apply_ocr_corrections=payload.apply_ocr_corrections,
    )
    return ISO6346Response(**result.to_dict())


@app.post("/api/v1/inspect", response_model=InspectionResponse, tags=["Inspection"])
async def inspect_container_image(
    file: UploadFile = File(..., description="Container gate snapshot (JPG/PNG)"),
    conf_threshold: float = Query(default=0.25, ge=0.05, le=0.95),
) -> InspectionResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Please upload a valid JPG or PNG.",
        )

    pipeline = _get_pipeline()
    res = pipeline.infer_frame(
        img_bgr,
        conf_threshold=conf_threshold,
        source_name=file.filename or "upload.jpg",
        render_annotations=False,
    )

    payload = res.to_dict()
    payload["gate_action"] = determine_gate_action(
        payload["suitability_status"],
        payload["iso6346_status"],
    )
    store: InspectionStore | None = getattr(app.state, "store", None)
    if store is not None:
        store.save_record(payload, media_type="api")
    return InspectionResponse(**payload)


@app.get("/api/v1/history", tags=["Audit Log"])
def list_inspection_history(limit: int = Query(default=50, ge=1, le=500)):
    store: InspectionStore | None = getattr(app.state, "store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Audit store not initialized.")
    return {
        "summary": store.get_summary_stats(),
        "records": store.list_recent(limit=limit),
    }

