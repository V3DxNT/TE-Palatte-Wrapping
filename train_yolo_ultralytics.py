"""Optional Ultralytics YOLOv8 / YOLOv11 fine-tuning script for real warehouse photos.

Usage:
  1. pip install -r requirements-yolo.txt
  2. Annotate real TE Connectivity floor photos in YOLO format inside data/yolo_dataset/
     (classes: 0=SMALL, 1=MEDIUM, 2=LARGE)
  3. python scripts/train_yolo_ultralytics.py --model yolov8n.pt --epochs 60
  4. Best weights are copied automatically to models/yolo_pallet_best.pt and
     auto-detected on the next dashboard launch!
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(ROOT_DIR / "data" / "yolo_dataset" / "data.yaml"))
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed. Run: pip install -r requirements-yolo.txt"
        ) from exc

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT_DIR / "runs"),
        name="pallet_yolo",
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    dest_pt = ROOT_DIR / "models" / "yolo_pallet_best.pt"
    dest_pt.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, dest_pt)
        print(f"Copied best Ultralytics weights to: {dest_pt}")
        print("Restart Streamlit dashboard — it will automatically switch to Ultralytics YOLO!")


if __name__ == "__main__":
    main()
