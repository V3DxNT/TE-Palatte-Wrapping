"""Layer 2 — OpenCV Image Pre-Processing & Frame Quality Validation Gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class QualityReport:
    is_valid: bool
    brightness: float
    contrast_std: float
    blur_variance: float
    issues: list[str] = field(default_factory=list)


@dataclass
class PreprocessedFrame:
    original_bgr: np.ndarray
    processed_bgr: np.ndarray
    gray: np.ndarray
    edges: np.ndarray
    quality: QualityReport
    scale_x: float
    scale_y: float


class ImagePreprocessor:
    """Normalizes raw RGB/BGR frames from webcam/upload and filters bad captures."""

    def __init__(self, settings: dict[str, Any]) -> None:
        cfg = settings.get("preprocessing", {})
        target = cfg.get("target_size", [640, 480])
        self.target_w = int(target[0])
        self.target_h = int(target[1])
        self.denoise_method = str(cfg.get("denoise_method", "bilateral")).lower()
        self.clahe_clip = float(cfg.get("clahe_clip_limit", 2.0))
        grid = cfg.get("clahe_tile_grid", [8, 8])
        self.clahe_grid = (int(grid[0]), int(grid[1]))
        self.min_brightness = float(cfg.get("min_brightness", 28.0))
        self.max_brightness = float(cfg.get("max_brightness", 242.0))
        self.min_blur_variance = float(cfg.get("min_blur_variance", 18.0))

    def assess_quality(self, gray: np.ndarray) -> QualityReport:
        brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        issues: list[str] = []

        if brightness < self.min_brightness:
            issues.append(
                f"Frame too dark (mean brightness {brightness:.1f} < {self.min_brightness:.0f}). Check station lighting."
            )
        if brightness > self.max_brightness:
            issues.append(
                f"Frame overexposed (mean brightness {brightness:.1f} > {self.max_brightness:.0f}). Reduce glare or exposure."
            )
        if blur_variance < self.min_blur_variance:
            issues.append(
                f"Motion blur detected (sharpness {blur_variance:.1f} < {self.min_blur_variance:.0f}). Stabilize camera or pause turntable."
            )
        if contrast_std < 8.0:
            issues.append(
                f"Flat/uniform frame (contrast std {contrast_std:.1f} < 8.0). Lens may be occluded."
            )

        return QualityReport(
            is_valid=len(issues) == 0,
            brightness=round(brightness, 2),
            contrast_std=round(contrast_std, 2),
            blur_variance=round(blur_variance, 2),
            issues=issues,
        )

    def _denoise(self, image_bgr: np.ndarray) -> np.ndarray:
        if self.denoise_method == "bilateral":
            return cv2.bilateralFilter(image_bgr, d=5, sigmaColor=40, sigmaSpace=40)
        if self.denoise_method == "gaussian":
            return cv2.GaussianBlur(image_bgr, (3, 3), 0)
        return image_bgr

    def _enhance_contrast(self, image_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid
        )
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def process(self, image_bgr: np.ndarray) -> PreprocessedFrame:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image provided to preprocessor.")

        orig_h, orig_w = image_bgr.shape[:2]
        resized = cv2.resize(
            image_bgr, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA
        )
        scale_x = orig_w / float(self.target_w)
        scale_y = orig_h / float(self.target_h)

        raw_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        quality = self.assess_quality(raw_gray)

        denoised = self._denoise(resized)
        enhanced = self._enhance_contrast(denoised)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 150)

        return PreprocessedFrame(
            original_bgr=resized,
            processed_bgr=enhanced,
            gray=gray,
            edges=edges,
            quality=quality,
            scale_x=scale_x,
            scale_y=scale_y,
        )


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes safely into a BGR OpenCV array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes. Use PNG, JPG, JPEG, or BMP.")
    return image
