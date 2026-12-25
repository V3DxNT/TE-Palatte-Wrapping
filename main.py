"""FastAPI IIoT & PLC Integration Microservice (Stage 2/3 Ready).

Run with:
  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.config import load_programs, load_settings
from src.pipeline import PalletWrappingPipeline
from src.preprocessor import decode_image_bytes

settings = load_settings()
programs_cfg = load_programs()
pipeline = PalletWrappingPipeline(settings=settings, programs_cfg=programs_cfg)

app = FastAPI(
    title="TE Connectivity — AI-Driven Pallet Wrapping Station API",
    version="1.0.0",
    description="REST API exposing OpenCV + YOLO + ML Classification + PLC Recipe Dispatch.",
)


class FeedbackRequest(BaseModel):
    inspection_id: str
    corrected_class: str


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "station": "TE-PALLET-WRAP-01",
        "detector_backend": pipeline.detector.active_backend,
        "classifier_model": pipeline.classifier.model_name,
        "database_path": str(pipeline.db.db_path),
    }


@app.get("/programs")
def get_programs() -> dict[str, Any]:
    return {
        "programs": programs_cfg.get("programs", {}),
        "modifiers": programs_cfg.get("modifiers", {}),
        "iso_footprints": settings.get("iso_footprints", {}),
    }


@app.post("/inspect")
async def inspect_pallet(
    file: UploadFile = File(...),
    iso_footprint: str = Form("ISO_1200x1000"),
    conf_threshold: float = Form(0.42),
    heavy_override: bool = Form(False),
    fragile_override: bool = Form(False),
    allow_opencv_fallback: bool = Form(True),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        image_bgr = decode_image_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    out = pipeline.run(
        image_bgr,
        source_name=file.filename or "api_upload",
        iso_footprint_key=iso_footprint,
        conf_threshold=conf_threshold,
        allow_opencv_fallback=allow_opencv_fallback,
        heavy_override=heavy_override,
        fragile_override=fragile_override,
        log_to_db=True,
    )

    return {
        "inspection_id": out.inspection_id,
        "status": out.status,
        "error_stage": out.error_stage,
        "error_message": out.error_message,
        "total_latency_ms": out.total_latency_ms,
        "stage_timings_ms": out.stage_timings_ms,
        "quality": out.preprocessed.quality.__dict__,
        "detection": {
            "pallet_detected": out.detection.pallet_detected,
            "backend": out.detection.backend_name,
            "confidence": out.detection.primary.confidence if out.detection.primary else None,
            "bbox_xyxy": out.detection.primary.bbox_xyxy if out.detection.primary else None,
        }
        if out.detection
        else None,
        "features": out.features.to_dict() if out.features else None,
        "classification": out.classification.__dict__ if out.classification else None,
        "wrapping_program": out.program.to_dict() if out.program else None,
        "plc_payload": out.plc_payload,
    }


@app.get("/history")
def get_history(limit: int = 50) -> dict[str, Any]:
    df = pipeline.db.fetch_recent(limit=limit)
    return {"count": len(df), "records": df.to_dict(orient="records")}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    return {
        "session_kpis": pipeline.db.summary_kpis(),
        "classifier_metrics": pipeline.classifier.metrics,
    }


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
    if req.corrected_class.upper() not in ("SMALL", "MEDIUM", "LARGE"):
        raise HTTPException(status_code=400, detail="corrected_class must be SMALL, MEDIUM, or LARGE.")
    pipeline.db.update_feedback(req.inspection_id, req.corrected_class)
    return {"status": "saved", "inspection_id": req.inspection_id, "corrected_class": req.corrected_class.upper()}
