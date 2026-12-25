"""Automated Test Suite — Verifies Every Layer of the Pallet Wrapping Station."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_programs, load_settings
from src.pipeline import PalletWrappingPipeline

GALLERY_DIR = ROOT_DIR / "data" / "sample_gallery"


@pytest.fixture(scope="module")
def pipeline() -> PalletWrappingPipeline:
    return PalletWrappingPipeline(load_settings(), load_programs())


def test_dark_frame_blocked_by_quality_gate(pipeline: PalletWrappingPipeline) -> None:
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    out = pipeline.run(dark, source_name="test_dark", log_to_db=False)
    assert out.status == "REJECTED_QUALITY"
    assert out.program is None
    assert out.plc_payload is None


def test_blurry_frame_blocked_by_quality_gate(pipeline: PalletWrappingPipeline) -> None:
    flat = np.full((480, 640, 3), 130, dtype=np.uint8)
    out = pipeline.run(flat, source_name="test_flat", log_to_db=False)
    assert out.status == "REJECTED_QUALITY"
    assert out.program is None


def test_sample_gallery_classification_and_gate(pipeline: PalletWrappingPipeline) -> None:
    assert GALLERY_DIR.exists(), "Sample gallery missing — run scripts/generate_dataset.py"

    small_img = cv2.imread(str(GALLERY_DIR / "01_small_light_duty.jpg"))
    out_s = pipeline.run(small_img, source_name="small", allow_opencv_fallback=False, log_to_db=False)
    assert out_s.status == "PASSED"
    assert out_s.classification is not None
    assert out_s.classification.predicted_class == "SMALL"
    assert out_s.program is not None and out_s.program.program_id == 101
    assert out_s.plc_payload is not None
    assert len(out_s.plc_payload["modbus_holding_registers"]) == 14

    med_img = cv2.imread(str(GALLERY_DIR / "03_medium_standard_duty.jpg"))
    out_m = pipeline.run(med_img, source_name="medium", allow_opencv_fallback=False, log_to_db=False)
    assert out_m.status == "PASSED"
    assert out_m.classification is not None
    assert out_m.classification.predicted_class == "MEDIUM"
    assert out_m.program is not None and out_m.program.program_id == 102

    lrg_img = cv2.imread(str(GALLERY_DIR / "05_large_heavy_duty.jpg"))
    out_l = pipeline.run(lrg_img, source_name="large", allow_opencv_fallback=False, log_to_db=False)
    assert out_l.status == "PASSED"
    assert out_l.classification is not None
    assert out_l.classification.predicted_class == "LARGE"
    assert out_l.program is not None and out_l.program.program_id == 103
    assert out_l.program.roping_enabled is True

    empty_img = cv2.imread(str(GALLERY_DIR / "07_negative_empty_station.jpg"))
    out_neg = pipeline.run(empty_img, source_name="empty", allow_opencv_fallback=False, log_to_db=False)
    assert out_neg.status == "REJECTED_NO_PALLET"
    assert out_neg.program is None


def test_operator_overrides_modify_recipe(pipeline: PalletWrappingPipeline) -> None:
    med_img = cv2.imread(str(GALLERY_DIR / "03_medium_standard_duty.jpg"))
    base = pipeline.run(med_img, log_to_db=False)
    heavy = pipeline.run(med_img, heavy_override=True, log_to_db=False)
    fragile = pipeline.run(med_img, fragile_override=True, log_to_db=False)
    assert base.program and heavy.program and fragile.program
    assert heavy.program.tension_pct > base.program.tension_pct
    assert fragile.program.tension_pct < base.program.tension_pct


def test_database_roundtrip(tmp_path: Path) -> None:
    from src.database import StationDatabase

    db = StationDatabase(tmp_path / "test.db")
    db.log_inspection({
        "inspection_id": "PW-TEST01",
        "status": "PASSED",
        "pallet_class": "SMALL",
        "film_saved_grams": 120.5,
        "baseline_film_grams": 280.0,
        "cost_saved_usd": 0.32,
        "time_saved_sec": 20.0,
        "latency_ms": 48.2,
    })
    db.update_feedback("PW-TEST01", "MEDIUM")
    df = db.fetch_recent(10)
    assert len(df) == 1
    assert df.iloc[0]["operator_feedback"] == "MEDIUM"
    kpis = db.summary_kpis()
    assert kpis["passed_count"] == 1
    assert kpis["total_film_saved_g"] == 120.5


def test_fastapi_endpoints() -> None:
    from api.main import app

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_prog = client.get("/programs")
    assert r_prog.status_code == 200
    assert set(r_prog.json()["programs"].keys()) == {"SMALL", "MEDIUM", "LARGE"}

    img_bytes = (GALLERY_DIR / "05_large_heavy_duty.jpg").read_bytes()
    r_insp = client.post(
        "/inspect",
        files={"file": ("large.jpg", img_bytes, "image/jpeg")},
        data={"iso_footprint": "ISO_1200x1000"},
    )
    assert r_insp.status_code == 200
    body = r_insp.json()
    assert body["status"] == "PASSED"
    assert body["wrapping_program"]["code"] == "WP-LRG-03"
