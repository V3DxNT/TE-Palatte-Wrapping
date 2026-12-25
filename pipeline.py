"""End-to-End 5-Stage Closed-Loop Pallet Wrapping Vision Pipeline.

Implements Proposal Architecture (Slides 5 & 6):
  Stage 1: Acquisition (Webcam / RGB Camera / Upload)
  Stage 2: Pre-Processing (OpenCV denoising, CLAHE, quality gate)
  Stage 3: Pallet Detection (YOLO + closed-loop PALLET DETECTED? gate)
  Stage 4: Dimension Estimation & ML Classification (Small / Medium / Large)
  Stage 5: Decision Engine & PLC Recipe Output + SQLite Audit Log
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.classifier import ClassificationResult, PalletClassifier
from src.config import load_programs, load_settings
from src.database import StationDatabase
from src.decision_engine import DecisionEngine, WrappingProgram
from src.detector import DetectionResult, PalletDetector
from src.features import PalletFeatures, extract_pallet_features
from src.plc_interface import build_plc_payload
from src.preprocessor import ImagePreprocessor, PreprocessedFrame
from src.visualizer import render_annotated_frame


@dataclass
class PipelineOutput:
    inspection_id: str
    status: str  # PASSED | REJECTED_QUALITY | REJECTED_NO_PALLET
    error_stage: str | None
    error_message: str | None
    preprocessed: PreprocessedFrame
    detection: DetectionResult | None
    features: PalletFeatures | None
    classification: ClassificationResult | None
    program: WrappingProgram | None
    plc_payload: dict[str, Any] | None
    annotated_bgr: np.ndarray
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0


class PalletWrappingPipeline:
    """Orchestrates every layer of the AI-Driven Pallet Wrapping Station."""

    def __init__(
        self,
        settings: dict[str, Any] | None = None,
        programs_cfg: dict[str, Any] | None = None,
        detector_backend: str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.programs_cfg = programs_cfg or load_programs()
        self.preprocessor = ImagePreprocessor(self.settings)
        self.detector = PalletDetector(self.settings, force_backend=detector_backend)
        self.classifier = PalletClassifier(self.settings)
        self.decision_engine = DecisionEngine(self.settings, self.programs_cfg)
        self.db = StationDatabase(self.settings.get("storage", {}).get("database_path", "data/station_logs.db"))

    def run(
        self,
        image_bgr: np.ndarray,
        source_name: str = "upload",
        iso_footprint_key: str | None = None,
        conf_threshold: float | None = None,
        override_ppm: float | None = None,
        allow_opencv_fallback: bool = True,
        manual_class_override: str | None = None,
        heavy_override: bool = False,
        fragile_override: bool = False,
        log_to_db: bool = True,
    ) -> PipelineOutput:
        t_total = time.perf_counter()
        timings: dict[str, float] = {}
        inspection_id = f"PW-{uuid.uuid4().hex[:8].upper()}"

        cam_cfg = self.settings.get("camera", {})
        fp_key = iso_footprint_key or str(cam_cfg.get("default_iso_footprint", "ISO_1200x1000"))
        iso_fp = self.settings.get("iso_footprints", {}).get(
            fp_key, {"label": "ISO Global", "width_mm": 1200, "depth_mm": 1000}
        )

        # Stage 2: OpenCV Pre-Processing & Frame Quality Gate
        t0 = time.perf_counter()
        pre = self.preprocessor.process(image_bgr)
        timings["preprocess_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if not pre.quality.is_valid:
            msg = " ".join(pre.quality.issues)
            annotated = render_annotated_frame(pre.original_bgr, None, None, None, None, error_message=msg)
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            out = PipelineOutput(
                inspection_id=inspection_id,
                status="REJECTED_QUALITY",
                error_stage="Layer 2: Pre-Processing Quality Gate",
                error_message=msg,
                preprocessed=pre,
                detection=None,
                features=None,
                classification=None,
                program=None,
                plc_payload=None,
                annotated_bgr=annotated,
                stage_timings_ms=timings,
                total_latency_ms=total_ms,
            )
            if log_to_db:
                self.db.log_inspection({
                    "inspection_id": inspection_id,
                    "source_name": source_name,
                    "status": out.status,
                    "error_stage": out.error_stage,
                    "error_message": out.error_message,
                    "detector_backend": self.detector.active_backend,
                    "iso_footprint": fp_key,
                    "latency_ms": total_ms,
                })
            return out

        # Stage 3: YOLO Object Detection & Closed-Loop Validation Gate
        old_conf = self.detector.conf_threshold
        if conf_threshold is not None:
            self.detector.conf_threshold = float(conf_threshold)
        t0 = time.perf_counter()
        try:
            det = self.detector.detect(pre.processed_bgr, allow_opencv_fallback=allow_opencv_fallback)
        finally:
            self.detector.conf_threshold = old_conf
        timings["detect_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if not det.pallet_detected or det.primary is None:
            msg = det.rejection_reason or "No pallet detected. Retry capture."
            annotated = render_annotated_frame(pre.original_bgr, det, None, None, None, error_message=msg)
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            out = PipelineOutput(
                inspection_id=inspection_id,
                status="REJECTED_NO_PALLET",
                error_stage="Layer 3: Detection Gate (PALLET DETECTED? = NO)",
                error_message=msg,
                preprocessed=pre,
                detection=det,
                features=None,
                classification=None,
                program=None,
                plc_payload=None,
                annotated_bgr=annotated,
                stage_timings_ms=timings,
                total_latency_ms=total_ms,
            )
            if log_to_db:
                self.db.log_inspection({
                    "inspection_id": inspection_id,
                    "source_name": source_name,
                    "status": out.status,
                    "error_stage": out.error_stage,
                    "error_message": out.error_message,
                    "detector_backend": det.backend_name,
                    "iso_footprint": fp_key,
                    "latency_ms": total_ms,
                })
            return out

        # Stage 4A: Dimension Estimation & Load Feature Extraction
        t0 = time.perf_counter()
        feats = extract_pallet_features(
            pre.processed_bgr,
            pre.gray,
            pre.edges,
            det.primary.bbox_xyxy,
            iso_fp,
            self.settings,
            override_ppm=override_ppm,
        )
        timings["features_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Stage 4B: ML Classification (Small / Medium / Large)
        t0 = time.perf_counter()
        clf = self.classifier.classify(feats)
        timings["classify_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Stage 5: Intelligent Decision Engine + PLC Recipe Payload
        t0 = time.perf_counter()
        program = self.decision_engine.select_program(
            clf,
            feats,
            manual_class_override=manual_class_override,
            heavy_override=heavy_override,
            fragile_override=fragile_override,
        )
        plc_payload = build_plc_payload(
            program,
            inspection_id,
            self.settings,
            fp_key,
            feats.est_height_m,
            feats.est_width_m,
            feats.has_overhang,
        )
        timings["decision_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        annotated = render_annotated_frame(pre.original_bgr, det, feats, clf, program)
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        out = PipelineOutput(
            inspection_id=inspection_id,
            status="PASSED",
            error_stage=None,
            error_message=None,
            preprocessed=pre,
            detection=det,
            features=feats,
            classification=clf,
            program=program,
            plc_payload=plc_payload,
            annotated_bgr=annotated,
            stage_timings_ms=timings,
            total_latency_ms=total_ms,
        )

        if log_to_db:
            self.db.log_inspection({
                "inspection_id": inspection_id,
                "source_name": source_name,
                "status": "PASSED",
                "detector_backend": det.backend_name,
                "detection_conf": round(det.primary.confidence, 4),
                "pallet_class": program.pallet_class,
                "classification_conf": clf.confidence,
                "model_name": clf.model_name,
                "iso_footprint": fp_key,
                "est_height_m": feats.est_height_m,
                "est_width_m": feats.est_width_m,
                "est_volume_m3": feats.est_volume_m3,
                "overhang_pct": feats.overhang_pct,
                "has_overhang": feats.has_overhang,
                "is_irregular": feats.is_irregular,
                "program_id": program.program_id,
                "program_code": program.code,
                "tension_pct": program.tension_pct,
                "total_wraps": program.total_wraps,
                "film_grams": program.est_film_grams,
                "baseline_film_grams": program.baseline_film_grams,
                "film_saved_grams": program.film_saved_grams,
                "film_saved_pct": program.film_saved_pct,
                "cost_saved_usd": program.cost_saved_usd,
                "time_saved_sec": program.time_saved_sec,
                "latency_ms": total_ms,
                "plc_payload": plc_payload,
            })

        return out
