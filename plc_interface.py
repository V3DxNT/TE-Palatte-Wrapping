"""Layer 6 / Stage 2 Bridge — PLC & Modbus TCP Recipe Payload Generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from src.decision_engine import WrappingProgram


def build_plc_payload(
    program: WrappingProgram,
    inspection_id: str,
    settings: dict[str, Any],
    iso_footprint_key: str,
    pallet_height_m: float,
    pallet_width_m: float,
    has_overhang: bool,
) -> dict[str, Any]:
    """Construct an industrial PLC-ready Modbus TCP holding register packet & JSON payload."""
    plc_cfg = settings.get("plc", {})
    base_reg = int(plc_cfg.get("register_base", 40001))

    registers = [
        {"address": base_reg + 0, "tag": "CMD_VALID_FLAG", "value": 1, "unit": "bool"},
        {"address": base_reg + 1, "tag": "PROGRAM_ID", "value": int(program.program_id), "unit": "id"},
        {"address": base_reg + 2, "tag": "TENSION_SETPOINT", "value": int(program.tension_pct), "unit": "%"},
        {"address": base_reg + 3, "tag": "PRE_STRETCH_PCT", "value": int(program.pre_stretch_pct), "unit": "%"},
        {"address": base_reg + 4, "tag": "BOTTOM_WRAPS", "value": int(program.bottom_wraps), "unit": "rev"},
        {"address": base_reg + 5, "tag": "MIDDLE_WRAPS", "value": int(program.middle_wraps), "unit": "rev"},
        {"address": base_reg + 6, "tag": "TOP_WRAPS", "value": int(program.top_wraps), "unit": "rev"},
        {"address": base_reg + 7, "tag": "TURNTABLE_RPM", "value": int(program.turntable_rpm), "unit": "rpm"},
        {"address": base_reg + 8, "tag": "CARRIAGE_SPEED", "value": int(program.carriage_speed_pct), "unit": "%"},
        {"address": base_reg + 9, "tag": "ROPING_ENABLE", "value": 1 if program.roping_enabled else 0, "unit": "bool"},
        {"address": base_reg + 10, "tag": "HEIGHT_MM", "value": int(round(pallet_height_m * 1000)), "unit": "mm"},
        {"address": base_reg + 11, "tag": "WIDTH_MM", "value": int(round(pallet_width_m * 1000)), "unit": "mm"},
        {"address": base_reg + 12, "tag": "OVERHANG_ALERT", "value": 1 if has_overhang else 0, "unit": "bool"},
        {"address": base_reg + 13, "tag": "FILM_THICKNESS_UM", "value": int(program.film_thickness_um), "unit": "um"},
    ]

    return {
        "schema_version": "1.0",
        "station": "TE-PALLET-WRAP-01",
        "inspection_id": inspection_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": str(plc_cfg.get("protocol", "Modbus TCP / JSON")),
        "endpoint": f"{plc_cfg.get('host', '192.168.10.50')}:{plc_cfg.get('port', 502)} (Unit {plc_cfg.get('unit_id', 1)})",
        "mode": "LIVE_WRITE" if bool(plc_cfg.get("enable_live_write", False)) else "SIMULATED_READY",
        "iso_footprint": iso_footprint_key,
        "recipe": {
            "program_id": program.program_id,
            "code": program.code,
            "pallet_class": program.pallet_class,
            "film_gauge": program.film_gauge_ga,
            "tension_pct": program.tension_pct,
            "pre_stretch_pct": program.pre_stretch_pct,
            "wraps_b_m_t": [program.bottom_wraps, program.middle_wraps, program.top_wraps],
            "turntable_rpm": program.turntable_rpm,
            "carriage_speed_pct": program.carriage_speed_pct,
            "roping_enabled": program.roping_enabled,
        },
        "modbus_holding_registers": registers,
    }


def plc_payload_to_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)
