"""Layer 5 — Intelligent Rule & Physics-Based Wrapping Decision Engine.

Maps classified pallet category (SMALL / MEDIUM / LARGE) + calibrated geometry
+ load anomalies (overhang, irregularity) + optional operator overrides into an
optimized machine wrapping program.

Core Physics (Proposal Slide 2):
  Containment Force = Wrap Force × Film Layers   (150–300% machine pre-stretch)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from src.classifier import ClassificationResult
from src.features import PalletFeatures


@dataclass
class WrappingProgram:
    program_id: int
    code: str
    name: str
    pallet_class: str
    duty_tier: str
    load_band_label: str
    film_gauge_ga: str
    film_thickness_um: int
    tension_level: str
    tension_pct: int
    wrap_force_n: int
    pre_stretch_pct: int
    bottom_wraps: int
    middle_wraps: int
    top_wraps: int
    total_wraps: int
    turntable_rpm: int
    carriage_speed_pct: int
    film_overlap_pct: int
    roping_enabled: bool
    est_containment_kgf: float
    est_film_length_m: float
    est_film_grams: float
    est_film_cost_usd: float
    baseline_film_grams: float
    film_saved_grams: float
    film_saved_pct: float
    cost_saved_usd: float
    time_saved_sec: float
    estimated_cycle_sec: float
    warnings: list[str] = field(default_factory=list)
    modifiers_applied: list[str] = field(default_factory=list)
    decision_rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_film_consumption(
    width_m: float,
    depth_m: float,
    height_m: float,
    bottom_wraps: int,
    middle_wraps: int,
    top_wraps: int,
    thickness_um: float,
    pre_stretch_pct: float,
    overlap_pct: float,
    density_g_cm3: float,
    roll_width_m: float,
) -> tuple[float, float]:
    """Return (stretched_film_length_m, raw_film_grams_consumed)."""
    perimeter_m = 2.0 * (width_m + depth_m)
    effective_band_m = max(0.15, roll_width_m * (1.0 - overlap_pct / 100.0))
    vertical_revolutions = math.ceil(height_m / effective_band_m)
    total_revolutions = bottom_wraps + top_wraps + max(middle_wraps, vertical_revolutions)
    applied_length_m = total_revolutions * perimeter_m

    # Unstretched film drawn from roll after pre-stretch elongation
    stretch_ratio = 1.0 + (pre_stretch_pct / 100.0)
    unstretched_length_m = applied_length_m / max(1.0, stretch_ratio)

    # Volume (cm³) = length(cm) * width(cm) * thickness(cm)
    thickness_cm = thickness_um * 1e-4
    volume_cm3 = (unstretched_length_m * 100.0) * (roll_width_m * 100.0) * thickness_cm
    grams = volume_cm3 * density_g_cm3
    return round(applied_length_m, 2), round(grams, 1)


class DecisionEngine:
    """Translates AI vision outputs into validated, PLC-ready wrapping recipes."""

    def __init__(self, settings: dict[str, Any], programs_cfg: dict[str, Any]) -> None:
        self.settings = settings
        self.programs = programs_cfg.get("programs", {})
        self.modifiers = programs_cfg.get("modifiers", {})
        self.econ = settings.get("economics", {})

    def select_program(
        self,
        classification: ClassificationResult,
        features: PalletFeatures,
        manual_class_override: str | None = None,
        heavy_override: bool = False,
        fragile_override: bool = False,
    ) -> WrappingProgram:
        chosen_cls = (
            manual_class_override.upper()
            if manual_class_override in self.programs
            else classification.predicted_class.upper()
        )
        if chosen_cls not in self.programs:
            chosen_cls = "MEDIUM"

        spec = dict(self.programs[chosen_cls])
        tension_pct = int(spec["tension_pct"])
        bottom_wraps = int(spec["bottom_wraps"])
        middle_wraps = int(spec["middle_wraps"])
        top_wraps = int(spec["top_wraps"])
        turntable_rpm = int(spec["turntable_rpm"])
        pre_stretch_pct = int(spec["pre_stretch_pct"])
        thickness_um = int(spec["film_thickness_um"])
        overlap_pct = int(spec["film_overlap_pct"])
        wrap_force_n = float(spec["wrap_force_n"])

        warnings: list[str] = []
        modifiers_applied: list[str] = []

        if manual_class_override and manual_class_override.upper() in self.programs:
            modifiers_applied.append(f"Operator class override -> {chosen_cls}")

        if classification.needs_review:
            warnings.append(
                classification.review_reason or "Low classification confidence — verify before wrapping."
            )

        # Safety Rule 1: Load Overhang Adjustment (ISO zero-overhang recommendation)
        if features.has_overhang:
            ov = self.modifiers.get("overhang_safety", {})
            bottom_wraps += int(ov.get("extra_bottom_wraps", 1))
            tension_pct = max(25, tension_pct - int(ov.get("tension_reduction_pct", 6)))
            warnings.append(
                f"Load overhang detected (~{features.overhang_pct:.1f}% beyond deck). Verify box alignment."
            )
            modifiers_applied.append("Overhang Safety (+1 bottom deck-lock wrap, -tension)")

        # Safety Rule 2: Irregular / Asymmetric Load
        if features.is_irregular:
            ir = self.modifiers.get("unstable_load", {})
            middle_wraps += int(ir.get("extra_middle_wraps", 1))
            turntable_rpm = max(5, turntable_rpm + int(ir.get("turntable_rpm_delta", -2)))
            warnings.append(
                f"Asymmetric/irregular load profile (asymmetry={features.asymmetry_score:.2f}, fill={features.fill_ratio:.2f})."
            )
            modifiers_applied.append("Stability Guard (+1 middle wrap, -2 RPM)")

        # Operator Load Overrides
        if heavy_override:
            hv = self.modifiers.get("heavy_override", {})
            bottom_wraps += int(hv.get("extra_bottom_wraps", 1))
            tension_pct = min(98, tension_pct + int(hv.get("tension_boost_pct", 8)))
            modifiers_applied.append("Heavy Load Override (+1 bottom wrap, +8% tension)")

        if fragile_override:
            fr = self.modifiers.get("fragile_override", {})
            tension_pct = max(22, tension_pct - int(fr.get("tension_reduction_pct", 12)))
            top_wraps += int(fr.get("extra_top_wraps", 1))
            modifiers_applied.append("Fragile Load Override (-12% tension, +1 top wrap)")

        # Keep tension level label synced with final tension %
        if tension_pct < 50:
            tension_level = "Low"
        elif tension_pct < 74:
            tension_level = "Medium"
        else:
            tension_level = "High"

        # Recalculate Containment Force approximation (physics: wrap_force x effective layers)
        scale_factor = tension_pct / max(1.0, float(spec["tension_pct"]))
        adj_wrap_force_n = wrap_force_n * scale_factor
        # Effective containment force in kgf (1 kgf = 9.80665 N)
        effective_layers = 0.5 * (middle_wraps + bottom_wraps)
        est_containment_kgf = round((adj_wrap_force_n * effective_layers) / 9.80665 * 0.55, 2)

        # Estimate film consumption vs manual "just-in-case" baseline (LARGE)
        density = float(self.econ.get("film_density_g_per_cm3", 0.918))
        roll_w = float(self.econ.get("film_roll_width_m", 0.50))
        cost_per_kg = float(self.econ.get("film_cost_per_kg_usd", 2.65))
        manual_sec = float(self.econ.get("manual_time_per_pallet_sec", 32.0))
        ai_sec = float(self.econ.get("ai_time_per_pallet_sec", 12.0))

        film_len_m, film_g = _estimate_film_consumption(
            features.est_width_m,
            features.est_depth_m,
            features.est_height_m,
            bottom_wraps,
            middle_wraps,
            top_wraps,
            thickness_um,
            pre_stretch_pct,
            overlap_pct,
            density,
            roll_w,
        )

        base_key = str(self.econ.get("manual_baseline_program", "LARGE")).upper()
        base_spec = self.programs.get(base_key, self.programs["LARGE"])
        _, baseline_g = _estimate_film_consumption(
            features.est_width_m,
            features.est_depth_m,
            features.est_height_m,
            int(base_spec["bottom_wraps"]),
            int(base_spec["middle_wraps"]),
            int(base_spec["top_wraps"]),
            int(base_spec["film_thickness_um"]),
            int(base_spec["pre_stretch_pct"]),
            int(base_spec["film_overlap_pct"]),
            density,
            roll_w,
        )

        saved_g = max(0.0, round(baseline_g - film_g, 1))
        saved_pct = round((saved_g / max(1.0, baseline_g)) * 100.0, 1)
        film_cost = round((film_g / 1000.0) * cost_per_kg, 4)
        cost_saved = round((saved_g / 1000.0) * cost_per_kg, 4)
        total_wraps = bottom_wraps + middle_wraps + top_wraps
        # Approximate turntable wrap duration
        est_cycle_sec = round((total_wraps + 1.5) * (60.0 / max(1, turntable_rpm)), 1)

        rationale = (
            f"Selected {spec['code']} ({chosen_cls} · {spec['duty_tier']}) for estimated "
            f"{features.est_height_m:.2f} m × {features.est_width_m:.2f} m load "
            f"({features.est_layers} carton layers, {classification.confidence:.0%} confidence). "
            f"Applying {tension_pct}% tension ({tension_level}) with {pre_stretch_pct}% pre-stretch "
            f"and {bottom_wraps}/{middle_wraps}/{top_wraps} (B/M/T) wraps."
        )

        return WrappingProgram(
            program_id=int(spec["program_id"]),
            code=str(spec["code"]),
            name=str(spec["name"]),
            pallet_class=chosen_cls,
            duty_tier=str(spec["duty_tier"]),
            load_band_label=str(spec["load_band_label"]),
            film_gauge_ga=str(spec["film_gauge_ga"]),
            film_thickness_um=thickness_um,
            tension_level=tension_level,
            tension_pct=tension_pct,
            wrap_force_n=int(round(adj_wrap_force_n)),
            pre_stretch_pct=pre_stretch_pct,
            bottom_wraps=bottom_wraps,
            middle_wraps=middle_wraps,
            top_wraps=top_wraps,
            total_wraps=total_wraps,
            turntable_rpm=turntable_rpm,
            carriage_speed_pct=int(spec["carriage_speed_pct"]),
            film_overlap_pct=overlap_pct,
            roping_enabled=bool(spec["roping_enabled"]),
            est_containment_kgf=est_containment_kgf,
            est_film_length_m=film_len_m,
            est_film_grams=film_g,
            est_film_cost_usd=film_cost,
            baseline_film_grams=baseline_g,
            film_saved_grams=saved_g,
            film_saved_pct=saved_pct,
            cost_saved_usd=cost_saved,
            time_saved_sec=round(max(0.0, manual_sec - ai_sec), 1),
            estimated_cycle_sec=est_cycle_sec,
            warnings=warnings,
            modifiers_applied=modifiers_applied,
            decision_rationale=rationale,
        )
