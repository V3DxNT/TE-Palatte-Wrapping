"""End-to-End Pipeline Benchmark on Held-Out Test Split (data/yolo_dataset/images/test)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import PalletWrappingPipeline

CLASS_NAMES = ["SMALL", "MEDIUM", "LARGE"]


def main() -> None:
    test_img_dir = ROOT_DIR / "data" / "yolo_dataset" / "images" / "test"
    test_lbl_dir = ROOT_DIR / "data" / "yolo_dataset" / "labels" / "test"
    image_paths = sorted(test_img_dir.glob("*.jpg"))

    pipeline = PalletWrappingPipeline()
    print(f"Running End-to-End Benchmark on {len(image_paths)} held-out test images")
    print(f"  Detector   : {pipeline.detector.active_backend}")
    print(f"  Classifier : {pipeline.classifier.model_name}")

    pos_total = pos_detected = cls_correct = 0
    neg_total = neg_rejected = 0
    latencies: list[float] = []
    film_savings: list[float] = []

    for img_path in image_paths:
        lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
        lbl_text = lbl_path.read_text(encoding="utf-8").strip() if lbl_path.exists() else ""
        img = cv2.imread(str(img_path))
        out = pipeline.run(img, source_name=img_path.name, allow_opencv_fallback=False, log_to_db=False)
        latencies.append(out.total_latency_ms)

        if not lbl_text:
            neg_total += 1
            if out.status != "PASSED":
                neg_rejected += 1
        else:
            pos_total += 1
            gt_cls_id = int(lbl_text.split()[0])
            gt_cls = CLASS_NAMES[gt_cls_id]
            if out.status == "PASSED" and out.classification is not None:
                pos_detected += 1
                if out.classification.predicted_class == gt_cls:
                    cls_correct += 1
                if out.program is not None:
                    film_savings.append(out.program.film_saved_pct)

    report = {
        "detector_backend": pipeline.detector.active_backend,
        "classifier_model": pipeline.classifier.model_name,
        "test_positive_count": pos_total,
        "test_negative_count": neg_total,
        "detection_recall": round(pos_detected / max(1, pos_total), 4),
        "end_to_end_class_accuracy": round(cls_correct / max(1, pos_total), 4),
        "conditional_class_accuracy": round(cls_correct / max(1, pos_detected), 4),
        "negative_gate_rejection_rate": round(neg_rejected / max(1, neg_total), 4),
        "mean_e2e_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_e2e_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_film_saved_pct_vs_large_baseline": round(float(np.mean(film_savings)), 1) if film_savings else 0.0,
    }

    out_path = ROOT_DIR / "models" / "e2e_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved end-to-end benchmark to: {out_path}")


if __name__ == "__main__":
    main()
