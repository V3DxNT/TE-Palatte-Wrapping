"""Custom PyTorch single-stage YOLO-style grid object detector (PalletGridYOLO).

Architecture inspired by modern single-stage YOLO detectors:
  Input (B, 3, 320, 320)
    -> Conv Stem + 4 downsampling Residual Conv stages
    -> SPPF (Spatial Pyramid Pooling - Fast)
    -> Detection Head producing (B, S, S, 5 + num_classes) at stride 32 (S=10)
    Prediction channels per grid cell: [obj_logit, tx, ty, tw, th, cls_logits...]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = ["SMALL", "MEDIUM", "LARGE"]


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(16, channels // 2)
        self.block = nn.Sequential(
            ConvBNAct(channels, hidden, kernel=1, stride=1, padding=0),
            ConvBNAct(hidden, channels, kernel=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (YOLOv5/v8 style multi-scale context)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 5) -> None:
        super().__init__()
        hidden = in_ch // 2
        self.cv1 = ConvBNAct(in_ch, hidden, kernel=1, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv2 = ConvBNAct(hidden * 4, out_ch, kernel=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), dim=1))


class PalletGridYOLO(nn.Module):
    """Lightweight CPU-friendly single-stage object detector for pallet stations."""

    def __init__(self, num_classes: int = 3, grid_size: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size

        # Stride 32 backbone: 320 -> 160 -> 80 -> 40 -> 20 -> 10
        self.stage1 = nn.Sequential(
            ConvBNAct(3, 24, kernel=3, stride=2),      # 160
            ConvBNAct(24, 32, kernel=3, stride=2),     # 80
            ResBlock(32),
        )
        self.stage2 = nn.Sequential(
            ConvBNAct(32, 64, kernel=3, stride=2),     # 40
            ResBlock(64),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(64, 112, kernel=3, stride=2),    # 20
            ResBlock(112),
            ResBlock(112),
        )
        self.stage4 = nn.Sequential(
            ConvBNAct(112, 160, kernel=3, stride=2),   # 10
            ResBlock(160),
            SPPF(160, 160, k=5),
        )
        self.head = nn.Sequential(
            ConvBNAct(160, 128, kernel=3, stride=1),
            nn.Conv2d(128, 5 + num_classes, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        out = self.head(feat)  # (B, 5+C, S, S)
        return out.permute(0, 2, 3, 1).contiguous()  # (B, S, S, 5+C)


def decode_grid_predictions(
    raw_output: torch.Tensor,
    conf_threshold: float = 0.42,
    grid_size: int = 10,
) -> list[list[dict]]:
    """Decode (B, S, S, 5+C) raw logits into normalized xyxy detections per image."""
    batch_size = raw_output.shape[0]
    results: list[list[dict]] = []

    obj_probs = torch.sigmoid(raw_output[..., 0])
    tx = torch.sigmoid(raw_output[..., 1])
    ty = torch.sigmoid(raw_output[..., 2])
    bw = torch.sigmoid(raw_output[..., 3])
    bh = torch.sigmoid(raw_output[..., 4])
    cls_probs = torch.softmax(raw_output[..., 5:], dim=-1)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_size, device=raw_output.device, dtype=raw_output.dtype),
        torch.arange(grid_size, device=raw_output.device, dtype=raw_output.dtype),
        indexing="ij",
    )

    cx = (grid_x.unsqueeze(0) + tx) / float(grid_size)
    cy = (grid_y.unsqueeze(0) + ty) / float(grid_size)

    for b in range(batch_size):
        dets: list[dict] = []
        mask = obj_probs[b] >= conf_threshold
        ys, xs = torch.where(mask)
        for yi, xi in zip(ys.tolist(), xs.tolist()):
            obj_c = float(obj_probs[b, yi, xi].item())
            cls_vec = cls_probs[b, yi, xi]
            cls_id = int(torch.argmax(cls_vec).item())
            cls_c = float(cls_vec[cls_id].item())
            score = obj_c

            cxi = float(cx[b, yi, xi].item())
            cyi = float(cy[b, yi, xi].item())
            wi = float(bw[b, yi, xi].item())
            hi = float(bh[b, yi, xi].item())
            x1 = max(0.0, min(1.0, cxi - wi / 2.0))
            y1 = max(0.0, min(1.0, cyi - hi / 2.0))
            x2 = max(0.0, min(1.0, cxi + wi / 2.0))
            y2 = max(0.0, min(1.0, cyi + hi / 2.0))
            if (x2 - x1) < 0.04 or (y2 - y1) < 0.04:
                continue

            dets.append(
                {
                    "bbox_norm": [x1, y1, x2, y2],
                    "confidence": score,
                    "objectness": obj_c,
                    "class_confidence": cls_c,
                    "class_id": cls_id,
                    "class_name": CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "PALLET",
                }
            )
        results.append(dets)
    return results


def compute_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def apply_nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: list[dict] = []
    for det in ordered:
        if all(
            compute_iou_xyxy(det["bbox_norm"], k["bbox_norm"]) < iou_threshold
            for k in kept
        ):
            kept.append(det)
    return kept


class PalletYOLOLoss(nn.Module):
    """Combined objectness + GIoU/SmoothL1 box + class cross-entropy loss."""

    def __init__(self, grid_size: int = 10, lambda_box: float = 5.0, lambda_cls: float = 1.5, lambda_noobj: float = 0.8) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.lambda_box = lambda_box
        self.lambda_cls = lambda_cls
        self.lambda_noobj = lambda_noobj

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        pred:   (B, S, S, 5+C) raw logits
        target: (B, S, S, 6) = [obj, tx, ty, bw, bh, cls_id]
        """
        obj_mask = target[..., 0] > 0.5
        noobj_mask = ~obj_mask

        pred_obj_logits = pred[..., 0]
        obj_loss = F.binary_cross_entropy_with_logits(
            pred_obj_logits[obj_mask], target[..., 0][obj_mask]
        ) if obj_mask.any() else torch.tensor(0.0, device=pred.device)

        noobj_loss = F.binary_cross_entropy_with_logits(
            pred_obj_logits[noobj_mask], target[..., 0][noobj_mask]
        ) if noobj_mask.any() else torch.tensor(0.0, device=pred.device)

        if obj_mask.any():
            pred_tx = torch.sigmoid(pred[..., 1][obj_mask])
            pred_ty = torch.sigmoid(pred[..., 2][obj_mask])
            pred_bw = torch.sigmoid(pred[..., 3][obj_mask])
            pred_bh = torch.sigmoid(pred[..., 4][obj_mask])

            tgt_tx = target[..., 1][obj_mask]
            tgt_ty = target[..., 2][obj_mask]
            tgt_bw = target[..., 3][obj_mask]
            tgt_bh = target[..., 4][obj_mask]

            box_loss = (
                F.smooth_l1_loss(pred_tx, tgt_tx)
                + F.smooth_l1_loss(pred_ty, tgt_ty)
                + 2.0 * F.smooth_l1_loss(pred_bw, tgt_bw)
                + 2.0 * F.smooth_l1_loss(pred_bh, tgt_bh)
            )
            tgt_cls = target[..., 5][obj_mask].long()
            cls_loss = F.cross_entropy(pred[..., 5:][obj_mask], tgt_cls)
        else:
            box_loss = torch.tensor(0.0, device=pred.device)
            cls_loss = torch.tensor(0.0, device=pred.device)

        total = (
            obj_loss
            + self.lambda_noobj * noobj_loss
            + self.lambda_box * box_loss
            + self.lambda_cls * cls_loss
        )
        return total, {
            "total": float(total.item()),
            "obj": float(obj_loss.item()),
            "noobj": float(noobj_loss.item()),
            "box": float(box_loss.item()),
            "cls": float(cls_loss.item()),
        }
