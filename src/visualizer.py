"""Industrial HUD Overlay Renderer for Annotated Pallet Inspection Frames."""

from __future__ import annotations

import cv2
import numpy as np

from src.classifier import ClassificationResult
from src.decision_engine import WrappingProgram
from src.detector import DetectionResult
from src.features import PalletFeatures

# TE Connectivity brand colors in BGR
TE_ORANGE_BGR = (0, 131, 233)
NAVY_BGR = (51, 30, 15)
GREEN_BGR = (129, 185, 16)
AMBER_BGR = (11, 158, 245)
RED_BGR = (38, 38, 220)
WHITE_BGR = (255, 255, 255)


def _draw_corner_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 3,
    length: int = 24,
) -> None:
    ln = min(length, max(8, (x2 - x1) // 4), max(8, (y2 - y1) // 4))
    cv2.line(img, (x1, y1), (x1 + ln, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + ln), color, thickness)
    cv2.line(img, (x2, y1), (x2 - ln, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + ln), color, thickness)
    cv2.line(img, (x1, y2), (x1 + ln, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - ln), color, thickness)
    cv2.line(img, (x2, y2), (x2 - ln, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - ln), color, thickness)


def render_annotated_frame(
    frame_bgr: np.ndarray,
    detection: DetectionResult | None,
    features: PalletFeatures | None,
    classification: ClassificationResult | None,
    program: WrappingProgram | None,
    error_message: str | None = None,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if error_message or detection is None or not detection.pallet_detected or detection.primary is None:
        # Closed-loop rejection overlay
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 90), -1)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)
        cv2.rectangle(canvas, (10, 10), (w - 10, h - 10), RED_BGR, 3)

        # Header banner
        cv2.rectangle(canvas, (18, 18), (w - 18, 68), RED_BGR, -1)
        cv2.putText(
            canvas,
            "GATE BLOCKED  |  RETRY IMAGE CAPTURE",
            (32, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            WHITE_BGR,
            2,
            cv2.LINE_AA,
        )
        # Wrapped hint text at bottom
        if error_message:
            short = error_message[:74] + ("..." if len(error_message) > 74 else "")
            cv2.rectangle(canvas, (18, h - 58), (w - 18, h - 18), NAVY_BGR, -1)
            cv2.putText(
                canvas, short, (30, h - 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE_BGR, 1, cv2.LINE_AA
            )
        return canvas

    x1, y1, x2, y2 = detection.primary.bbox_xyxy
    box_color = AMBER_BGR if (features and (features.has_overhang or features.is_irregular)) else TE_ORANGE_BGR

    # Subtle translucent highlight + sharp TE-style corner brackets
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, 1)
    cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)
    _draw_corner_brackets(canvas, x1, y1, x2, y2, box_color, thickness=3, length=26)

    # Pallet deck reference line
    deck_y = y2 - int((y2 - y1) * 0.10)
    cv2.line(canvas, (x1, deck_y), (x2, deck_y), GREEN_BGR, 1, cv2.LINE_AA)

    # Label chip above bounding box
    if classification and program:
        label = f"{classification.predicted_class} ({classification.confidence:.0%})  |  {program.code}"
    else:
        label = f"PALLET ({detection.primary.confidence:.0%})"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    ly = max(th + 14, y1 - 8)
    cv2.rectangle(canvas, (x1, ly - th - 10), (min(w - 4, x1 + tw + 16), ly + 4), NAVY_BGR, -1)
    cv2.rectangle(canvas, (x1, ly - th - 10), (x1 + 5, ly + 4), TE_ORANGE_BGR, -1)
    cv2.putText(canvas, label, (x1 + 11, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.56, WHITE_BGR, 2, cv2.LINE_AA)

    # Height caliper on right side of box
    if features:
        cx_cal = min(w - 18, x2 + 16)
        cv2.line(canvas, (cx_cal, y1), (cx_cal, y2), TE_ORANGE_BGR, 2)
        cv2.line(canvas, (cx_cal - 6, y1), (cx_cal + 6, y1), TE_ORANGE_BGR, 2)
        cv2.line(canvas, (cx_cal - 6, y2), (cx_cal + 6, y2), TE_ORANGE_BGR, 2)
        h_txt = f"H:{features.est_height_m:.2f}m"
        cv2.rectangle(canvas, (max(4, cx_cal - 74), (y1 + y2) // 2 - 12), (min(w - 2, cx_cal + 2), (y1 + y2) // 2 + 12), NAVY_BGR, -1)
        cv2.putText(
            canvas, h_txt, (max(8, cx_cal - 70), (y1 + y2) // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE_BGR, 1, cv2.LINE_AA
        )

        # Width caliper along top edge
        w_txt = f"W:{features.est_width_m:.2f}m  |  Det:{detection.primary.confidence:.0%}"
        cv2.rectangle(canvas, (x1, max(4, y2 + 6)), (min(w - 4, x1 + 210), min(h - 4, y2 + 28)), NAVY_BGR, -1)
        cv2.putText(
            canvas, w_txt, (x1 + 6, min(h - 8, y2 + 21)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE_BGR, 1, cv2.LINE_AA
        )

        if features.has_overhang:
            cv2.rectangle(canvas, (12, 12), (242, 42), AMBER_BGR, -1)
            cv2.putText(
                canvas, f"OVERHANG ALERT (+{features.overhang_pct:.1f}%)",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, NAVY_BGR, 2, cv2.LINE_AA
            )

    return canvas
