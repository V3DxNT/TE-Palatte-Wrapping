"""Layer 3 — Unified Pallet Object Detector & Closed-Loop Validation Gate.

Supports automatic priority cascade:
  1. Ultralytics YOLO (models/yolo_pallet_best.pt) when `ultralytics` is installed.
  2. Custom ONNX PalletGridYOLO (models/pallet_yolo_grid.onnx) via ONNX Runtime.
  3. Custom PyTorch PalletGridYOLO (models/pallet_yolo_grid.pt).
  4. Optional Hybrid OpenCV structural fallback (clearly labeled in output metadata)
     only when running in `hybrid` mode on unseen out-of-domain real photos.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.config import resolve_path
from src.yolo_model import (
    CLASS_NAMES,
    PalletGridYOLO,
    apply_nms,
    decode_grid_predictions,
)


@dataclass
class Detection:
    bbox_xyxy: list[int]
    confidence: float
    class_id: int
    class_name: str
    backend: str


@dataclass
class DetectionResult:
    pallet_detected: bool
    primary: Detection | None
    all_detections: list[Detection] = field(default_factory=list)
    backend_name: str = "uninitialized"
    rejection_reason: str | None = None


class PalletDetector:
    """Single-stage object detector wrapper with strict validation gating."""

    def __init__(self, settings: dict[str, Any], force_backend: str | None = None) -> None:
        self.settings = settings
        det_cfg = settings.get("detection", {})
        pre_cfg = settings.get("preprocessing", {})

        self.conf_threshold = float(det_cfg.get("confidence_threshold", 0.42))
        self.iou_threshold = float(det_cfg.get("iou_threshold", 0.45))
        self.min_area_ratio = float(det_cfg.get("min_box_area_ratio", 0.04))
        self.max_area_ratio = float(det_cfg.get("max_box_area_ratio", 0.96))

        in_sz = pre_cfg.get("detector_input_size", [320, 320])
        self.input_w = int(in_sz[0])
        self.input_h = int(in_sz[1])

        self.ultra_path = resolve_path(det_cfg.get("ultralytics_model_path", "models/yolo_pallet_best.pt"))
        self.torch_path = resolve_path(det_cfg.get("custom_torch_model_path", "models/pallet_yolo_grid.pt"))
        self.onnx_path = resolve_path(det_cfg.get("custom_onnx_model_path", "models/pallet_yolo_grid.onnx"))

        self.requested_backend = str(force_backend or det_cfg.get("backend", "auto")).lower()
        self.active_backend = "none"
        self._ultra_model = None
        self._torch_model: PalletGridYOLO | None = None
        self._onnx_session = None

        self._load_backend()

    def _has_ultralytics(self) -> bool:
        return importlib.util.find_spec("ultralytics") is not None

    def _load_backend(self) -> None:
        req = self.requested_backend

        if req in ("auto", "ultralytics") and self._has_ultralytics() and self.ultra_path.exists():
            from ultralytics import YOLO  # type: ignore

            self._ultra_model = YOLO(str(self.ultra_path))
            self.active_backend = f"Ultralytics YOLO ({self.ultra_path.name})"
            return

        if req in ("auto", "custom_onnx", "hybrid") and self.onnx_path.exists():
            try:
                import onnxruntime as ort

                self._onnx_session = ort.InferenceSession(
                    str(self.onnx_path), providers=["CPUExecutionProvider"]
                )
                self.active_backend = f"PalletGridYOLO ONNX ({self.onnx_path.name})"
                return
            except Exception:
                self._onnx_session = None

        if req in ("auto", "custom_torch", "hybrid") and self.torch_path.exists():
            ckpt = torch.load(str(self.torch_path), map_location="cpu", weights_only=False)
            grid_size = int(ckpt.get("grid_size", 10))
            num_classes = int(ckpt.get("num_classes", len(CLASS_NAMES)))
            model = PalletGridYOLO(num_classes=num_classes, grid_size=grid_size)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._torch_model = model
            self.active_backend = f"PalletGridYOLO PyTorch ({self.torch_path.name})"
            return

        self.active_backend = "OpenCV Structural Fallback (No neural weights found)"

    def _prep_tensor(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
        return arr

    def _run_ultralytics(self, image_bgr: np.ndarray) -> list[Detection]:
        assert self._ultra_model is not None
        res = self._ultra_model.predict(
            source=image_bgr, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False
        )[0]
        dets: list[Detection] = []
        if res.boxes is None:
            return dets
        for box in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            cid = int(box.cls[0].item())
            cname = res.names.get(cid, CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else "PALLET")
            dets.append(Detection([x1, y1, x2, y2], conf, cid, str(cname).upper(), self.active_backend))
        return dets

    def _run_custom_grid(self, image_bgr: np.ndarray) -> list[Detection]:
        h, w = image_bgr.shape[:2]
        inp = self._prep_tensor(image_bgr)
        if self._onnx_session is not None:
            input_name = self._onnx_session.get_inputs()[0].name
            raw_np = self._onnx_session.run(None, {input_name: inp})[0]
            raw = torch.from_numpy(raw_np)
        elif self._torch_model is not None:
            with torch.no_grad():
                raw = self._torch_model(torch.from_numpy(inp))
        else:
            return []

        grid_size = int(raw.shape[1])
        decoded = decode_grid_predictions(raw, conf_threshold=self.conf_threshold, grid_size=grid_size)[0]
        kept = apply_nms(decoded, iou_threshold=self.iou_threshold)

        dets: list[Detection] = []
        for d in kept:
            x1n, y1n, x2n, y2n = d["bbox_norm"]
            x1 = int(round(x1n * w))
            y1 = int(round(y1n * h))
            x2 = int(round(x2n * w))
            y2 = int(round(y2n * h))
            dets.append(
                Detection(
                    bbox_xyxy=[x1, y1, x2, y2],
                    confidence=float(d["confidence"]),
                    class_id=int(d["class_id"]),
                    class_name=str(d["class_name"]),
                    backend=self.active_backend,
                )
            )
        return dets

    def _run_opencv_fallback(self, image_bgr: np.ndarray) -> list[Detection]:
        """Structural contour/color heuristic for unseen real-world photos."""
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        # Kraft cardboard + wood pallet hue band
        warm_mask = cv2.inRange(
            hsv,
            np.array([6, 26, 40], dtype=np.uint8),
            np.array([34, 210, 240], dtype=np.uint8),
        )
        # Add strong structural region from edges
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 145)
        combined = cv2.bitwise_or(warm_mask, edges)
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        mask = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[Detection] = []
        frame_area = float(w * h)
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            box_area = float(bw * bh)
            area_ratio = box_area / frame_area
            if area_ratio < 0.08 or area_ratio > 0.88:
                continue
            # Must touch lower half (sitting on floor/turntable) and be roughly pallet-proportioned
            aspect = bh / max(1.0, float(bw))
            if (y + bh) < int(h * 0.62) or aspect < 0.35 or aspect > 2.3:
                continue
            warm_density = float(np.mean(warm_mask[y : y + bh, x : x + bw] > 0))
            if warm_density < 0.25:
                continue
            conf = float(np.clip(0.38 + warm_density * 0.45, 0.38, 0.72))
            candidates.append(
                Detection(
                    bbox_xyxy=[x, y, x + bw, y + bh],
                    confidence=conf,
                    class_id=1,
                    class_name="PALLET",
                    backend="OpenCV Structural Fallback",
                )
            )
        candidates.sort(key=lambda d: d.confidence * ((d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1])), reverse=True)
        return candidates[:2]

    def detect(self, image_bgr: np.ndarray, allow_opencv_fallback: bool = False) -> DetectionResult:
        h, w = image_bgr.shape[:2]
        frame_area = float(w * h)

        raw_dets: list[Detection] = []
        backend_used = self.active_backend

        if self._ultra_model is not None:
            raw_dets = self._run_ultralytics(image_bgr)
        elif self._onnx_session is not None or self._torch_model is not None:
            raw_dets = self._run_custom_grid(image_bgr)
        else:
            raw_dets = self._run_opencv_fallback(image_bgr)
            backend_used = "OpenCV Structural Fallback"

        # Hybrid fallback only when explicitly enabled (e.g. unseen web/webcam photos)
        if not raw_dets and allow_opencv_fallback and self.active_backend != "OpenCV Structural Fallback":
            raw_dets = self._run_opencv_fallback(image_bgr)
            if raw_dets:
                backend_used = "OpenCV Structural Fallback (hybrid assist)"

        # Geometric sanity gate (reject tiny noise specs & full-frame boxes)
        valid_dets: list[Detection] = []
        for det in raw_dets:
            x1, y1, x2, y2 = det.bbox_xyxy
            area_ratio = float(max(0, x2 - x1) * max(0, y2 - y1)) / frame_area
            if self.min_area_ratio <= area_ratio <= self.max_area_ratio:
                valid_dets.append(det)

        if not valid_dets:
            return DetectionResult(
                pallet_detected=False,
                primary=None,
                all_detections=[],
                backend_name=backend_used,
                rejection_reason=(
                    f"No pallet detected above confidence threshold ({self.conf_threshold:.2f}). "
                    "Please center the pallet on the turntable and retry capture."
                ),
            )

        # Select primary pallet (highest confidence × slight center/area preference)
        def _rank(d: Detection) -> float:
            x1, y1, x2, y2 = d.bbox_xyxy
            area_r = ((x2 - x1) * (y2 - y1)) / frame_area
            return d.confidence * 0.8 + min(0.35, area_r) * 0.2

        valid_dets.sort(key=_rank, reverse=True)
        return DetectionResult(
            pallet_detected=True,
            primary=valid_dets[0],
            all_detections=valid_dets,
            backend_name=backend_used,
            rejection_reason=None,
        )
