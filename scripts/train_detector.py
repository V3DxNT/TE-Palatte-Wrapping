"""Train custom PalletGridYOLO single-stage detector from scratch on data/yolo_dataset.

Exports:
  - models/pallet_yolo_grid.pt      (PyTorch checkpoint)
  - models/pallet_yolo_grid.onnx    (ONNX Runtime optimized graph)
  - models/detector_metrics.json    (Real train/val/test metrics, P/R/F1, mAP@0.5, latency)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.yolo_model import (
    CLASS_NAMES,
    PalletGridYOLO,
    PalletYOLOLoss,
    apply_nms,
    compute_iou_xyxy,
    decode_grid_predictions,
)


class YOLODataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        input_size: int = 320,
        grid_size: int = 10,
        augment: bool = False,
    ) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.input_size = input_size
        self.grid_size = grid_size
        self.augment = augment
        self.image_paths = sorted(
            [p for p in images_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def _read_gt_boxes(self, lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
        boxes: list[tuple[int, float, float, float, float]] = []
        if not lbl_path.exists():
            return boxes
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:]]
            boxes.append((cls_id, cx, cy, bw, bh))
        return boxes

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        img_path = self.image_paths[idx]
        lbl_path = self.labels_dir / f"{img_path.stem}.txt"

        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes = self._read_gt_boxes(lbl_path)

        # Lightweight online augmentation during training
        if self.augment:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                boxes = [(cid, 1.0 - cx, cy, bw, bh) for cid, cx, cy, bw, bh in boxes]
            if np.random.rand() < 0.4:
                gain = float(np.random.uniform(0.82, 1.18))
                bias = float(np.random.uniform(-14.0, 14.0))
                rgb = np.clip(rgb.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(
            np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
        )

        target = torch.zeros((self.grid_size, self.grid_size, 6), dtype=torch.float32)
        gt_box = [0.0, 0.0, 0.0, 0.0, -1.0]  # [x1, y1, x2, y2, cls_id]
        for cid, cx, cy, bw, bh in boxes:
            gx = min(self.grid_size - 1, max(0, int(cx * self.grid_size)))
            gy = min(self.grid_size - 1, max(0, int(cy * self.grid_size)))
            tx = cx * self.grid_size - gx
            ty = cy * self.grid_size - gy
            target[gy, gx, 0] = 1.0
            target[gy, gx, 1] = tx
            target[gy, gx, 2] = ty
            target[gy, gx, 3] = min(0.999, max(0.01, bw))
            target[gy, gx, 4] = min(0.999, max(0.01, bh))
            target[gy, gx, 5] = float(cid)
            gt_box = [
                max(0.0, cx - bw / 2.0),
                max(0.0, cy - bh / 2.0),
                min(1.0, cx + bw / 2.0),
                min(1.0, cy + bh / 2.0),
                float(cid),
            ]
        return tensor, target, gt_box


@torch.no_grad()
def evaluate_detector(
    model: PalletGridYOLO,
    loader: DataLoader,
    grid_size: int = 10,
    conf_thresh: float = 0.42,
    iou_thresh: float = 0.50,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    model.eval()
    tp = fp = fn = tn = 0
    ious: list[float] = []
    cls_correct = 0
    cls_total = 0
    ap_records: list[tuple[float, int]] = []  # (conf, is_tp)
    total_gt_pos = 0
    latencies_ms: list[float] = []

    for imgs, _, gt_boxes in loader:
        imgs = imgs.to(device)
        t0 = time.perf_counter()
        raw = model(imgs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms / max(1, imgs.shape[0]))

        decoded = decode_grid_predictions(raw, conf_threshold=conf_thresh, grid_size=grid_size)
        for bi in range(imgs.shape[0]):
            preds = apply_nms(decoded[bi], iou_threshold=0.45)
            gx1, gy1, gx2, gy2, gcls = [float(v[bi].item()) for v in gt_boxes]
            has_gt = gcls >= 0

            if not has_gt:
                if not preds:
                    tn += 1
                else:
                    fp += len(preds)
                    for p in preds:
                        ap_records.append((p["confidence"], 0))
                continue

            total_gt_pos += 1
            gt_xyxy = [gx1, gy1, gx2, gy2]
            matched = False
            for p in preds:
                iou = compute_iou_xyxy(p["bbox_norm"], gt_xyxy)
                if not matched and iou >= iou_thresh:
                    tp += 1
                    matched = True
                    ious.append(iou)
                    ap_records.append((p["confidence"], 1))
                    cls_total += 1
                    if int(p["class_id"]) == int(gcls):
                        cls_correct += 1
                else:
                    fp += 1
                    ap_records.append((p["confidence"], 0))
            if not matched:
                fn += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-6, precision + recall)
    neg_rejection = tn / max(1, tn + fp)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    cls_acc = cls_correct / max(1, cls_total)

    # Compute AP@0.5 (101-point interpolation)
    ap_records.sort(key=lambda r: r[0], reverse=True)
    cum_tp = 0
    cum_fp = 0
    precs: list[float] = []
    recs: list[float] = []
    for _, is_tp in ap_records:
        if is_tp:
            cum_tp += 1
        else:
            cum_fp += 1
        precs.append(cum_tp / max(1, cum_tp + cum_fp))
        recs.append(cum_tp / max(1, total_gt_pos))
    ap50 = 0.0
    if precs:
        for r_thr in np.linspace(0.0, 1.0, 101):
            valid_p = [p for p, r in zip(precs, recs) if r >= r_thr]
            ap50 += max(valid_p) if valid_p else 0.0
        ap50 /= 101.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(ap50, 4),
        "mean_iou": round(mean_iou, 4),
        "detector_class_acc": round(cls_acc, 4),
        "neg_rejection_rate": round(neg_rejection, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--input-size", type=int, default=320)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(2, min(8, torch.get_num_threads())))

    ds_root = ROOT_DIR / "data" / "yolo_dataset"
    models_dir = ROOT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_ds = YOLODataset(ds_root / "images" / "train", ds_root / "labels" / "train", args.input_size, args.grid_size, augment=True)
    val_ds = YOLODataset(ds_root / "images" / "val", ds_root / "labels" / "val", args.input_size, args.grid_size, augment=False)
    test_ds = YOLODataset(ds_root / "images" / "test", ds_root / "labels" / "test", args.input_size, args.grid_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PalletGridYOLO(num_classes=len(CLASS_NAMES), grid_size=args.grid_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Training PalletGridYOLO ({param_count:,} params) on {device}", flush=True)
    print(f"  Splits -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}", flush=True)

    criterion = PalletYOLOLoss(grid_size=args.grid_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {"total": 0.0, "obj": 0.0, "noobj": 0.0, "box": 0.0, "cls": 0.0}
        n_batches = 0
        for imgs, targets, _ in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            pred = model(imgs)
            loss, parts = criterion(pred, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            for k in running:
                running[k] += parts[k]
            n_batches += 1
        scheduler.step()

        avg_loss = {k: round(v / max(1, n_batches), 4) for k, v in running.items()}
        val_metrics = evaluate_detector(model, val_loader, grid_size=args.grid_size, device=device)
        score = val_metrics["map50"] * 0.6 + val_metrics["f1"] * 0.4
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({"epoch": epoch, "loss": avg_loss, "val": val_metrics})
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss['total']:.3f} "
            f"(box={avg_loss['box']:.3f}, cls={avg_loss['cls']:.3f}) | "
            f"val mAP50={val_metrics['map50']:.3f} F1={val_metrics['f1']:.3f} "
            f"IoU={val_metrics['mean_iou']:.3f} negRej={val_metrics['neg_rejection_rate']:.3f}",
            flush=True,
        )

    train_seconds = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Final held-out test set evaluation
    test_metrics = evaluate_detector(model, test_loader, grid_size=args.grid_size, device=device)
    print(f"\nHeld-out Test Metrics ({train_seconds:.1f}s total train time):")
    print(json.dumps(test_metrics, indent=2))

    # Save PyTorch checkpoint
    pt_path = models_dir / "pallet_yolo_grid.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "grid_size": args.grid_size,
            "input_size": args.input_size,
            "num_classes": len(CLASS_NAMES),
            "classes": CLASS_NAMES,
            "param_count": param_count,
            "test_metrics": test_metrics,
        },
        str(pt_path),
    )

    # Export ONNX model for fast CPU inference
    onnx_path = models_dir / "pallet_yolo_grid.onnx"
    onnx_exported = False
    try:
        dummy = torch.randn(1, 3, args.input_size, args.input_size, device="cpu")
        torch.onnx.export(
            model.cpu(),
            dummy,
            str(onnx_path),
            input_names=["images"],
            output_names=["predictions"],
            opset_version=17,
            dynamic_axes={"images": {0: "batch"}, "predictions": {0: "batch"}},
        )
        onnx_exported = True
        print(f"Exported ONNX detector to: {onnx_path}")
    except Exception as exc:
        print(f"ONNX export skipped ({exc}). PyTorch checkpoint will be used.")

    report = {
        "architecture": "PalletGridYOLO (Conv Stem + Residual + SPPF + 10x10 Detection Head)",
        "param_count": param_count,
        "input_size": args.input_size,
        "grid_size": args.grid_size,
        "epochs": args.epochs,
        "train_seconds": train_seconds,
        "classes": CLASS_NAMES,
        "dataset_counts": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        },
        "data_source_note": (
            "Trained on synthetic industrial warehouse pallet renders (data/yolo_dataset) "
            "generated with ISO 6780 deck proportions, lighting variation, overhang/irregular loads, "
            "and hard negative/bad frames. For physical floor deployment, fine-tune on annotated "
            "site camera photos using scripts/train_yolo_ultralytics.py."
        ),
        "test_metrics": test_metrics,
        "onnx_exported": onnx_exported,
        "history": history,
    }
    report_path = models_dir / "detector_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved PyTorch weights : {pt_path}")
    print(f"Saved metrics report  : {report_path}")


if __name__ == "__main__":
    main()
