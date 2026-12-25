"""Layer 4A — Dimension Estimation & Load Characteristic Feature Extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


FEATURE_COLUMNS = [
    "height_m",
    "width_m",
    "area_m2",
    "volume_est_m3",
    "norm_height",
    "norm_width",
    "norm_area",
    "aspect_ratio",
    "fill_ratio",
    "edge_density",
    "horizontal_layer_score",
    "deck_width_ratio",
    "overhang_pct",
    "asymmetry_score",
    "vertical_position_ratio",
]


@dataclass
class PalletFeatures:
    bbox_xyxy: list[int]
    est_height_m: float
    est_width_m: float
    est_depth_m: float
    est_area_m2: float
    est_volume_m3: float
    pixels_per_meter: float
    calibration_source: str
    height_m: float
    width_m: float
    area_m2: float
    volume_est_m3: float
    norm_height: float
    norm_width: float
    norm_area: float
    aspect_ratio: float
    fill_ratio: float
    edge_density: float
    horizontal_layer_score: float
    deck_width_ratio: float
    overhang_pct: float
    asymmetry_score: float
    vertical_position_ratio: float
    has_overhang: bool
    is_irregular: bool
    est_layers: int

    def to_model_vector(self) -> list[float]:
        data = asdict(self)
        return [float(data[col]) for col in FEATURE_COLUMNS]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_deck_width_px(roi_bgr: np.ndarray, roi_gray: np.ndarray) -> tuple[float, float]:
    """Estimate pallet wooden deck width in the bottom strip of the bounding box.

    Returns (deck_width_px, confidence_fraction).
    """
    h, w = roi_gray.shape[:2]
    if h < 20 or w < 20:
        return float(w), 0.2

    strip_y0 = int(h * 0.84)
    strip_bgr = roi_bgr[strip_y0:, :]
    strip_hsv = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2HSV)

    # Wooden pallet hue band (warm beige/brown) with low-to-medium saturation
    wood_mask = cv2.inRange(
        strip_hsv,
        np.array([8, 28, 45], dtype=np.uint8),
        np.array([32, 200, 235], dtype=np.uint8),
    )
    # Exclude very dark fork holes only when counting outer extent
    col_hits = np.sum(wood_mask > 0, axis=0)
    active_cols = np.where(col_hits >= max(2, int(strip_bgr.shape[0] * 0.14)))[0]

    if len(active_cols) >= int(w * 0.35):
        deck_w = float(active_cols[-1] - active_cols[0] + 1)
        conf = min(1.0, float(len(active_cols)) / max(1.0, deck_w))
        return deck_w, conf

    # Fallback: use edge projection in bottom strip
    edges = cv2.Canny(roi_gray[strip_y0:, :], 50, 140)
    e_cols = np.where(np.sum(edges > 0, axis=0) >= 2)[0]
    if len(e_cols) >= int(w * 0.45):
        return float(e_cols[-1] - e_cols[0] + 1), 0.4
    return float(w), 0.25


def _estimate_fill_and_asymmetry(roi_gray: np.ndarray, roi_edges: np.ndarray) -> tuple[float, float, float]:
    """Compute foreground fill ratio, edge density, and left-right asymmetry."""
    h, w = roi_gray.shape[:2]
    if h < 10 or w < 10:
        return 0.75, 0.05, 0.0

    # Adaptive Otsu/local mask combining edges + non-background variance
    blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    strong_edges = (grad_mag > 22.0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.morphologyEx(strong_edges, cv2.MORPH_CLOSE, kernel)

    fill_ratio = float(np.mean(closed > 0))
    fill_ratio = float(np.clip(max(fill_ratio, 0.35), 0.0, 1.0))

    edge_density = float(np.mean(roi_edges > 0))

    # Left-right mass symmetry in upper 75% (load area)
    upper = closed[: max(1, int(h * 0.78)), :]
    mid = w // 2
    left_mass = float(np.mean(upper[:, :mid] > 0))
    right_mass = float(np.mean(upper[:, mid:] > 0))
    asymmetry = abs(left_mass - right_mass) / max(0.05, left_mass + right_mass)
    return fill_ratio, edge_density, float(np.clip(asymmetry, 0.0, 1.0))


def _estimate_horizontal_layers(roi_gray: np.ndarray) -> tuple[float, int]:
    """Detect horizontal carton seam peaks to estimate stacked box layers."""
    h, w = roi_gray.shape[:2]
    if h < 24 or w < 20:
        return 0.1, 1

    # Exclude bottom 14% (wooden deck)
    load_zone = roi_gray[: max(10, int(h * 0.86)), :]
    sobel_y = np.abs(cv2.Sobel(load_zone, cv2.CV_32F, 0, 1, ksize=3))
    row_energy = np.mean(sobel_y, axis=1)
    # Smooth slightly across rows
    kernel_sz = max(3, (len(row_energy) // 35) | 1)
    row_smooth = cv2.GaussianBlur(
        row_energy.reshape(-1, 1), (1, kernel_sz), 0
    ).ravel()
    mean_e = float(np.mean(row_smooth))
    std_e = float(np.std(row_smooth))
    score = float(np.clip(mean_e / 45.0, 0.0, 1.5))

    # Peak counting separated by at least 11% of load height
    min_sep = max(6, int(len(row_smooth) * 0.11))
    threshold = mean_e + 0.55 * std_e
    peaks: list[int] = []
    for idx in range(2, len(row_smooth) - 2):
        val = row_smooth[idx]
        if (
            val > threshold
            and val >= row_smooth[idx - 1]
            and val >= row_smooth[idx + 1]
        ):
            if not peaks or (idx - peaks[-1]) >= min_sep:
                peaks.append(idx)
    est_layers = int(np.clip(len(peaks) + 1, 1, 7))
    return score, est_layers


def extract_pallet_features(
    processed_bgr: np.ndarray,
    gray: np.ndarray,
    edges: np.ndarray,
    bbox_xyxy: list[int],
    iso_footprint: dict[str, Any],
    settings: dict[str, Any],
    override_ppm: float | None = None,
) -> PalletFeatures:
    """Compute calibrated physical dimensions & visual load features from a detection."""
    frame_h, frame_w = gray.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    x1 = max(0, min(x1, frame_w - 2))
    y1 = max(0, min(y1, frame_h - 2))
    x2 = max(x1 + 2, min(x2, frame_w))
    y2 = max(y1 + 2, min(y2, frame_h))

    box_w = float(x2 - x1)
    box_h = float(y2 - y1)

    roi_bgr = processed_bgr[y1:y2, x1:x2]
    roi_gray = gray[y1:y2, x1:x2]
    roi_edges = edges[y1:y2, x1:x2]

    cam_cfg = settings.get("camera", {})
    default_ppm = float(cam_cfg.get("pixels_per_meter", 195.0))
    overhang_tol = float(cam_cfg.get("overhang_tolerance_pct", 5.0))
    iso_width_m = float(iso_footprint.get("width_mm", 1200)) / 1000.0
    iso_depth_m = float(iso_footprint.get("depth_mm", 1000)) / 1000.0

    deck_w_px, deck_conf = _estimate_deck_width_px(roi_bgr, roi_gray)
    # Upper load width estimated via edges in top 82% of box
    load_h = max(8, int(roi_edges.shape[0] * 0.82))
    load_edges = roi_edges[:load_h, :]
    load_cols = np.where(np.sum(load_edges > 0, axis=0) >= max(2, int(load_h * 0.06)))[0]
    load_w_px = (
        float(load_cols[-1] - load_cols[0] + 1)
        if len(load_cols) >= int(box_w * 0.35)
        else box_w
    )

    # Pixel-to-meter calibration priority: explicit override -> fixed_scale -> ISO deck baseline
    cal_mode = str(cam_cfg.get("calibration_mode", "reference_deck")).lower()
    if override_ppm is not None and override_ppm > 10.0:
        ppm = float(override_ppm)
        cal_source = f"Manual Calibration ({ppm:.1f} px/m)"
    elif cal_mode == "fixed_scale":
        ppm = default_ppm
        cal_source = f"Fixed Station Scale ({ppm:.1f} px/m)"
    elif deck_conf >= 0.45 and deck_w_px >= 60.0:
        est_ppm = deck_w_px / iso_width_m
        # Keep calibration physically sane to avoid wild distortion
        ppm = float(np.clip(est_ppm, default_ppm * 0.55, default_ppm * 1.65))
        cal_source = f"ISO Deck Auto-Cal ({iso_footprint.get('label', 'ISO')})"
    else:
        ppm = default_ppm
        cal_source = f"Nominal Station Baseline ({ppm:.1f} px/m)"

    est_height_m = float(np.clip(box_h / ppm, 0.35, 2.60))
    est_width_m = float(np.clip(box_w / ppm, 0.55, 2.20))
    est_depth_m = iso_depth_m
    est_area_m2 = round(est_height_m * est_width_m, 3)
    est_volume_m3 = round(est_height_m * est_width_m * est_depth_m, 3)

    deck_width_ratio = float(deck_w_px / max(1.0, box_w))
    overhang_pct = max(0.0, (load_w_px - deck_w_px) / max(1.0, deck_w_px) * 100.0)
    # Also flag if bounding box extends well beyond deck
    bbox_overhang_pct = max(0.0, (box_w - deck_w_px) / max(1.0, deck_w_px) * 100.0)
    if deck_conf >= 0.45:
        overhang_pct = max(overhang_pct, bbox_overhang_pct * 0.85)
    overhang_pct = float(np.clip(overhang_pct, 0.0, 40.0))

    fill_ratio, edge_density, asymmetry = _estimate_fill_and_asymmetry(roi_gray, roi_edges)
    horiz_score, est_layers = _estimate_horizontal_layers(roi_gray)

    norm_height = float(box_h / frame_h)
    norm_width = float(box_w / frame_w)
    norm_area = float((box_w * box_h) / (frame_w * frame_h))
    aspect_ratio = float(box_h / max(1.0, box_w))
    vertical_pos = float(y2 / frame_h)

    has_overhang = overhang_pct >= overhang_tol and deck_conf >= 0.30
    is_irregular = asymmetry >= 0.16 or fill_ratio < 0.38

    return PalletFeatures(
        bbox_xyxy=[x1, y1, x2, y2],
        est_height_m=round(est_height_m, 3),
        est_width_m=round(est_width_m, 3),
        est_depth_m=round(est_depth_m, 3),
        est_area_m2=est_area_m2,
        est_volume_m3=est_volume_m3,
        pixels_per_meter=round(ppm, 2),
        calibration_source=cal_source,
        height_m=round(est_height_m, 4),
        width_m=round(est_width_m, 4),
        area_m2=round(est_area_m2, 4),
        volume_est_m3=round(est_volume_m3, 4),
        norm_height=round(norm_height, 4),
        norm_width=round(norm_width, 4),
        norm_area=round(norm_area, 4),
        aspect_ratio=round(aspect_ratio, 4),
        fill_ratio=round(fill_ratio, 4),
        edge_density=round(edge_density, 4),
        horizontal_layer_score=round(horiz_score, 4),
        deck_width_ratio=round(deck_width_ratio, 4),
        overhang_pct=round(overhang_pct, 2),
        asymmetry_score=round(asymmetry, 4),
        vertical_position_ratio=round(vertical_pos, 4),
        has_overhang=has_overhang,
        is_irregular=is_irregular,
        est_layers=est_layers,
    )
