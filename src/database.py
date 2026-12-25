"""SQLite Operational Audit Trail & IIoT Telemetry Store (Stage 3 Ready)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import resolve_path


class StationDatabase:
    """Persists every inspection, rejection/retry event, wrapping recipe & operator feedback."""

    def __init__(self, db_path: str | Path = "data/station_logs.db") -> None:
        self.db_path = resolve_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inspection_id TEXT UNIQUE NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    source_name TEXT,
                    status TEXT NOT NULL,
                    error_stage TEXT,
                    error_message TEXT,
                    detector_backend TEXT,
                    detection_conf REAL,
                    pallet_class TEXT,
                    classification_conf REAL,
                    model_name TEXT,
                    iso_footprint TEXT,
                    est_height_m REAL,
                    est_width_m REAL,
                    est_volume_m3 REAL,
                    overhang_pct REAL,
                    has_overhang INTEGER DEFAULT 0,
                    is_irregular INTEGER DEFAULT 0,
                    program_id INTEGER,
                    program_code TEXT,
                    tension_pct INTEGER,
                    total_wraps INTEGER,
                    film_grams REAL,
                    baseline_film_grams REAL,
                    film_saved_grams REAL,
                    film_saved_pct REAL,
                    cost_saved_usd REAL,
                    time_saved_sec REAL,
                    latency_ms REAL,
                    operator_feedback TEXT,
                    plc_json TEXT
                )
                """
            )
            conn.commit()

    def log_inspection(self, record: dict[str, Any]) -> None:
        ts = record.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inspections (
                    inspection_id, timestamp_utc, source_name, status, error_stage, error_message,
                    detector_backend, detection_conf, pallet_class, classification_conf, model_name,
                    iso_footprint, est_height_m, est_width_m, est_volume_m3, overhang_pct,
                    has_overhang, is_irregular, program_id, program_code, tension_pct, total_wraps,
                    film_grams, baseline_film_grams, film_saved_grams, film_saved_pct,
                    cost_saved_usd, time_saved_sec, latency_ms, operator_feedback, plc_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["inspection_id"],
                    ts,
                    record.get("source_name", "upload"),
                    record["status"],
                    record.get("error_stage"),
                    record.get("error_message"),
                    record.get("detector_backend"),
                    record.get("detection_conf"),
                    record.get("pallet_class"),
                    record.get("classification_conf"),
                    record.get("model_name"),
                    record.get("iso_footprint"),
                    record.get("est_height_m"),
                    record.get("est_width_m"),
                    record.get("est_volume_m3"),
                    record.get("overhang_pct"),
                    int(bool(record.get("has_overhang", False))),
                    int(bool(record.get("is_irregular", False))),
                    record.get("program_id"),
                    record.get("program_code"),
                    record.get("tension_pct"),
                    record.get("total_wraps"),
                    record.get("film_grams"),
                    record.get("baseline_film_grams"),
                    record.get("film_saved_grams"),
                    record.get("film_saved_pct"),
                    record.get("cost_saved_usd"),
                    record.get("time_saved_sec"),
                    record.get("latency_ms"),
                    record.get("operator_feedback"),
                    json.dumps(record.get("plc_payload")) if record.get("plc_payload") else None,
                ),
            )
            conn.commit()

    def update_feedback(self, inspection_id: str, corrected_class: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE inspections SET operator_feedback = ? WHERE inspection_id = ?",
                (corrected_class.upper(), inspection_id),
            )
            conn.commit()

    def fetch_recent(self, limit: int = 200) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )
        return df

    def summary_kpis(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) as total_events,
                    SUM(CASE WHEN status = 'PASSED' THEN 1 ELSE 0 END) as passed_count,
                    SUM(CASE WHEN status != 'PASSED' THEN 1 ELSE 0 END) as rejected_count,
                    COALESCE(SUM(film_saved_grams), 0) as total_film_saved_g,
                    COALESCE(SUM(baseline_film_grams), 0) as total_baseline_g,
                    COALESCE(SUM(cost_saved_usd), 0) as total_cost_saved_usd,
                    COALESCE(SUM(time_saved_sec), 0) as total_time_saved_sec,
                    COALESCE(AVG(CASE WHEN status = 'PASSED' THEN latency_ms END), 0) as avg_latency_ms
                FROM inspections
                """
            ).fetchone()

        total_baseline = float(row["total_baseline_g"] or 0.0)
        total_saved = float(row["total_film_saved_g"] or 0.0)
        return {
            "total_events": int(row["total_events"] or 0),
            "passed_count": int(row["passed_count"] or 0),
            "rejected_count": int(row["rejected_count"] or 0),
            "total_film_saved_g": round(total_saved, 1),
            "avg_film_saved_pct": round((total_saved / total_baseline * 100.0), 1) if total_baseline > 0 else 0.0,
            "total_cost_saved_usd": round(float(row["total_cost_saved_usd"] or 0.0), 3),
            "total_time_saved_sec": round(float(row["total_time_saved_sec"] or 0.0), 1),
            "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 1),
        }

    def clear_logs(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM inspections")
            conn.commit()
