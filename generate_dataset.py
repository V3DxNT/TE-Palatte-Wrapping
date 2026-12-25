"""Generate realistic synthetic warehouse pallet dataset + YOLO labels + sample gallery.

Produces:
  - data/yolo_dataset/images/{train,val,test}/  (640x480 industrial RGB scenes)
  - data/yolo_dataset/labels/{train,val,test}/  (YOLO format: class cx cy w h)
  - data/yolo_dataset/data.yaml                 (Compatible with Ultralytics YOLOv8/v11)
  - data/pallet_features.csv                    (Extracted OpenCV features + labels for ML classifier)
  - data/sample_gallery/                        (Curated showcase frames for live demo)
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_settings
from src.features import FEATURE_COLUMNS, extract_pallet_features
from src.preprocessor import ImagePreprocessor

CLASS_NAMES = ["SMALL", "MEDIUM", "LARGE"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

HEIGHT_BANDS_M = {
    "SMALL": (0.72, 1.05),
    "MEDIUM": (1.16, 1.52),
    "LARGE": (1.60, 2.02),
}

LAYER_BANDS = {
    "SMALL": (1, 2),
    "MEDIUM": (3, 4),
    "LARGE": (5, 6),
}

CARDBOARD_PALETTES = [
    (112, 152, 192),  # classic kraft
    (96, 138, 178),   # darker corrugated
    (128, 166, 205),  # warm light tan
    (102, 146, 184),  # amber kraft
    (140, 172, 198),  # recycled kraft
    (175, 178, 178),  # industrial grey carton
    (188, 186, 180),  # white-coated electronics box
    (146, 118, 86),   # TE-style dark slate/blue tote
]


def _draw_warehouse_background(rng: np.random.Generator, w: int = 640, h: int = 480) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon_y = int(rng.integers(int(h * 0.56), int(h * 0.68)))

    # Wall gradient (cool industrial grey-blue or warm concrete)
    wall_base = int(rng.integers(178, 224))
    tint = rng.integers(-8, 10, size=3)
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        shade = wall_base - int(28 * (1.0 - t))
        img[y, :] = np.clip(shade + tint, 40, 245)

    # Skylight / bay windows on upper wall
    if rng.random() < 0.72:
        win_y1 = int(rng.integers(18, 48))
        win_y2 = win_y1 + int(rng.integers(38, 68))
        for x in range(int(rng.integers(10, 45)), w - 40, int(rng.integers(110, 165))):
            ww = int(rng.integers(58, 92))
            x2 = min(w - 10, x + ww)
            cv2.rectangle(img, (x, win_y1), (x2, win_y2), (235, 241, 246), -1)
            cv2.rectangle(img, (x, win_y1), (x2, win_y2), (130, 140, 150), 2)

    # Warehouse racking / columns in background
    rack_color = (int(rng.integers(75, 115)), int(rng.integers(85, 125)), int(rng.integers(95, 138)))
    for col_x in [int(w * rng.uniform(0.06, 0.14)), int(w * rng.uniform(0.86, 0.94))]:
        cw = int(rng.integers(10, 18))
        cv2.rectangle(img, (col_x - cw // 2, 0), (col_x + cw // 2, horizon_y + 18), rack_color, -1)
    if rng.random() < 0.65:
        orange_beam = (35, 120, 215)
        for ry in [int(horizon_y * 0.48), int(horizon_y * 0.75)]:
            cv2.rectangle(img, (0, ry), (int(w * 0.22), ry + 6), orange_beam, -1)
            cv2.rectangle(img, (int(w * 0.78), ry), (w, ry + 6), orange_beam, -1)

    # Concrete floor gradient
    floor_base = int(rng.integers(126, 168))
    for y in range(horizon_y, h):
        t = (y - horizon_y) / max(1, h - horizon_y)
        shade = int(floor_base + 22 * (1.0 - t) - 18 * t)
        img[y, :] = np.clip(shade + tint // 2, 40, 230)

    # Perspective concrete expansion joints
    vp_x = int(w * rng.uniform(0.42, 0.58))
    joint_col = (int(max(0, floor_base - 32)), int(max(0, floor_base - 30)), int(max(0, floor_base - 28)))
    for fx in np.linspace(-0.3, 1.3, 7):
        bx = int(w * fx)
        cv2.line(img, (vp_x, horizon_y), (bx, h), joint_col, 1)
    for fy in [0.16, 0.36, 0.62, 0.86]:
        ly = int(horizon_y + (h - horizon_y) * fy)
        cv2.line(img, (0, ly), (w, ly), joint_col, 1)

    # Safety floor stripe
    if rng.random() < 0.6:
        sy = int(h * rng.uniform(0.82, 0.94))
        cv2.line(img, (0, sy), (w, sy), (50, 195, 235), 3)

    # Turntable disc in center-bottom
    tt_cx = int(w * rng.uniform(0.44, 0.56))
    tt_cy = int(h * rng.uniform(0.88, 0.92))
    tt_rx = int(w * rng.uniform(0.28, 0.34))
    tt_ry = int(h * rng.uniform(0.035, 0.055))
    cv2.ellipse(img, (tt_cx, tt_cy + 8), (tt_rx, tt_ry), 0, 0, 360, (52, 58, 66), -1)
    cv2.ellipse(img, (tt_cx, tt_cy), (tt_rx, tt_ry), 0, 0, 360, (82, 92, 102), -1)
    cv2.ellipse(img, (tt_cx, tt_cy), (tt_rx, tt_ry), 0, 0, 360, (42, 130, 220), 2)

    # Optional wrapping mast on right side (looks like real TE wrapping station!)
    if rng.random() < 0.75:
        mx = int(w * rng.uniform(0.80, 0.88))
        my_top = int(h * rng.uniform(0.08, 0.16))
        cv2.rectangle(img, (mx, my_top), (mx + 22, tt_cy + 4), (48, 56, 68), -1)
        cv2.rectangle(img, (mx + 22, my_top + 12), (mx + 28, tt_cy), (35, 128, 225), -1)
        # Film carriage roll
        roll_y = int(rng.integers(int(h * 0.48), int(h * 0.72)))
        cv2.rectangle(img, (mx - 12, roll_y), (mx + 4, roll_y + 62), (226, 232, 236), -1)
        cv2.rectangle(img, (mx - 12, roll_y), (mx + 4, roll_y + 62), (160, 170, 180), 1)

    return img


def _draw_wood_deck(
    img: np.ndarray,
    x1: int,
    x2: int,
    y_top: int,
    y_bot: int,
    rng: np.random.Generator,
) -> None:
    deck_w = x2 - x1
    deck_h = max(14, y_bot - y_top)
    wood_b = int(rng.integers(82, 118))
    wood_g = int(rng.integers(128, 168))
    wood_r = int(rng.integers(168, 212))
    base_col = (wood_b, wood_g, wood_r)
    dark_col = (max(0, wood_b - 28), max(0, wood_g - 32), max(0, wood_r - 36))
    hole_col = (int(rng.integers(24, 42)), int(rng.integers(28, 46)), int(rng.integers(32, 50)))

    # Top deck board
    top_h = max(4, deck_h // 4)
    cv2.rectangle(img, (x1, y_top), (x2, y_top + top_h), base_col, -1)
    cv2.rectangle(img, (x1, y_top), (x2, y_top + top_h), dark_col, 1)

    # Bottom deck board
    bot_h = max(3, deck_h // 5)
    cv2.rectangle(img, (x1, y_bot - bot_h), (x2, y_bot), base_col, -1)
    cv2.rectangle(img, (x1, y_bot - bot_h), (x2, y_bot), dark_col, 1)

    # Stringer blocks & fork entry holes
    mid_y1 = y_top + top_h
    mid_y2 = y_bot - bot_h
    cv2.rectangle(img, (x1, mid_y1), (x2, mid_y2), hole_col, -1)
    block_w = max(10, int(deck_w * 0.11))
    for bx in [x1, x1 + (deck_w - block_w) // 2, x2 - block_w]:
        cv2.rectangle(img, (bx, mid_y1), (bx + block_w, mid_y2), base_col, -1)
        cv2.rectangle(img, (bx, mid_y1), (bx + block_w, mid_y2), dark_col, 1)

    # Subtle wood grain streaks
    for _ in range(10):
        gy = int(rng.integers(y_top + 1, max(y_top + 2, y_bot - 1)))
        gx1 = int(rng.integers(x1, max(x1 + 1, x2 - 20)))
        gx2 = min(x2, gx1 + int(rng.integers(15, 55)))
        cv2.line(img, (gx1, gy), (gx2, gy), dark_col, 1)


def _draw_carton_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, -1)

    # Slight cardboard shading from light source
    top_tint = tuple(int(min(255, c + 12)) for c in color_bgr)
    edge_col = tuple(int(max(0, c - 42)) for c in color_bgr)
    cv2.line(img, (x1, y1), (x2, y1), top_tint, 1)
    cv2.rectangle(img, (x1, y1), (x2, y2), edge_col, 1)

    # Tape seam
    if rng.random() < 0.72 and (x2 - x1) > 22:
        mid_x = (x1 + x2) // 2
        tape_col = (
            min(255, color_bgr[0] + 22),
            min(255, color_bgr[1] + 24),
            min(255, color_bgr[2] + 22),
        )
        cv2.rectangle(img, (mid_x - 3, y1 + 1), (mid_x + 3, min(y2 - 1, y1 + 12)), tape_col, -1)

    # Shipping barcode label
    if rng.random() < 0.45 and (x2 - x1) > 34 and (y2 - y1) > 24:
        lw = min(22, (x2 - x1) // 3)
        lh = min(14, (y2 - y1) // 3)
        lx = int(rng.integers(x1 + 4, max(x1 + 5, x2 - lw - 4)))
        ly = int(rng.integers(y1 + 4, max(y1 + 5, y2 - lh - 4)))
        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), (242, 242, 240), -1)
        for bx in range(lx + 2, lx + lw - 2, 3):
            cv2.line(img, (bx, ly + 3), (bx, ly + lh - 3), (38, 42, 48), 1)


def _draw_stretch_film_sheen(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    rng: np.random.Generator,
) -> None:
    overlay = img.copy()
    num_bands = int(rng.integers(3, 7))
    h = max(1, y2 - y1)
    for _ in range(num_bands):
        sy1 = int(y1 + rng.uniform(0.08, 0.90) * h)
        sy2 = min(y2, sy1 + int(rng.integers(2, 6)))
        cv2.line(overlay, (x1, sy1), (x2, sy2), (245, 248, 252), 1)
    alpha = float(rng.uniform(0.18, 0.34))
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def _apply_sensor_augmentations(
    img: np.ndarray,
    rng: np.random.Generator,
    force_bad: str | None = None,
) -> np.ndarray:
    out = img.astype(np.float32)

    if force_bad == "dark":
        out *= float(rng.uniform(0.05, 0.11))
    elif force_bad == "overexposed":
        out = out * 0.45 + 235.0
    elif force_bad == "blur":
        out = np.clip(out, 0, 255).astype(np.uint8)
        out = cv2.GaussianBlur(out, (31, 31), 11.0).astype(np.float32)
    else:
        # Realistic lighting & camera noise
        gain = float(rng.uniform(0.76, 1.20))
        bias = float(rng.uniform(-16, 16))
        out = out * gain + bias
        noise_sigma = float(rng.uniform(1.5, 6.5))
        out += rng.normal(0.0, noise_sigma, size=out.shape)
        if rng.random() < 0.25:
            out = np.clip(out, 0, 255).astype(np.uint8)
            out = cv2.GaussianBlur(out, (3, 3), 0.7).astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def generate_pallet_scene(
    rng: np.random.Generator,
    cls_name: str,
    ppm_nominal: float = 195.0,
    force_overhang: bool = False,
    force_irregular: bool = False,
) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    w, h = 640, 480
    img = _draw_warehouse_background(rng, w, h)

    # Slight camera distance jitter (±10%)
    ppm = ppm_nominal * float(rng.uniform(0.90, 1.10))
    # ISO footprint width ~1.0–1.22 m
    deck_w_m = float(rng.choice([1.00, 1.10, 1.14, 1.20, 1.22]))
    deck_w_px = int(deck_w_m * ppm)
    deck_h_px = int(0.145 * ppm)

    h_lo, h_hi = HEIGHT_BANDS_M[cls_name]
    total_h_m = float(rng.uniform(h_lo, h_hi))
    total_h_px = int(total_h_m * ppm)
    total_h_px = min(total_h_px, int(h * 0.84))

    center_x = int(w * rng.uniform(0.36, 0.62))
    y_bot = int(h * rng.uniform(0.86, 0.93))
    deck_x1 = max(20, center_x - deck_w_px // 2)
    deck_x2 = min(w - 20, deck_x1 + deck_w_px)
    deck_y_top = y_bot - deck_h_px

    # Ground shadow under pallet
    shadow = img.copy()
    cv2.ellipse(
        shadow,
        ((deck_x1 + deck_x2) // 2 + 8, y_bot + 4),
        (int((deck_x2 - deck_x1) * 0.56), 12),
        0, 0, 360, (35, 40, 46), -1,
    )
    cv2.addWeighted(shadow, 0.35, img, 0.65, 0, img)

    # Draw wooden deck
    _draw_wood_deck(img, deck_x1, deck_x2, deck_y_top, y_bot, rng)

    # Determine overhang (boxes extend beyond wooden deck)
    is_overhang = force_overhang or (rng.random() < 0.14)
    if is_overhang:
        ov_px = int((deck_x2 - deck_x1) * rng.uniform(0.08, 0.16))
        load_x1 = max(12, deck_x1 - ov_px // 2)
        load_x2 = min(w - 12, deck_x2 + (ov_px - ov_px // 2))
    else:
        inset = int(rng.integers(0, 6))
        load_x1 = deck_x1 + inset
        load_x2 = deck_x2 - inset

    n_layers = int(rng.integers(LAYER_BANDS[cls_name][0], LAYER_BANDS[cls_name][1] + 1))
    load_h_px = max(24, total_h_px - deck_h_px)
    load_y_top = max(14, deck_y_top - load_h_px)
    layer_h = load_h_px / float(n_layers)

    # Choose uniform or mixed carton palette
    if rng.random() < 0.68:
        base_pal = CARDBOARD_PALETTES[int(rng.integers(0, 5))]
        use_mixed = False
    else:
        base_pal = CARDBOARD_PALETTES[int(rng.integers(0, len(CARDBOARD_PALETTES)))]
        use_mixed = True

    is_irregular = force_irregular or (rng.random() < 0.12)
    min_x, max_x = deck_x1, deck_x2
    min_y = load_y_top

    for li in range(n_layers):
        ly_bot = int(round(deck_y_top - li * layer_h))
        ly_top = int(round(deck_y_top - (li + 1) * layer_h))
        if li == n_layers - 1 and is_irregular:
            # Missing boxes on one side of top layer
            n_cols = int(rng.integers(2, 4))
            present_cols = int(rng.integers(1, n_cols))
            side = "left" if rng.random() < 0.5 else "right"
            row_x1, row_x2 = load_x1, load_x2
            col_w = (row_x2 - row_x1) / float(n_cols)
            indices = range(0, present_cols) if side == "left" else range(n_cols - present_cols, n_cols)
        else:
            n_cols = int(rng.integers(2, 5))
            col_w = (load_x2 - load_x1) / float(n_cols)
            indices = range(n_cols)

        for ci in indices:
            bx1 = int(round(load_x1 + ci * col_w)) + 1
            bx2 = int(round(load_x1 + (ci + 1) * col_w)) - 1
            if use_mixed:
                pal = CARDBOARD_PALETTES[int(rng.integers(0, len(CARDBOARD_PALETTES)))]
            else:
                delta = int(rng.integers(-14, 15))
                pal = tuple(int(np.clip(c + delta, 30, 240)) for c in base_pal)
            _draw_carton_box(img, bx1, ly_top + 1, bx2, ly_bot, pal, rng)
            min_x = min(min_x, bx1)
            max_x = max(max_x, bx2)
            min_y = min(min_y, ly_top)

    # Subtle stretch-wrap sheen across load
    if rng.random() < 0.80:
        _draw_stretch_film_sheen(img, min_x, min_y + 4, max_x, deck_y_top + 8, rng)

    img = _apply_sensor_augmentations(img, rng)
    bbox = [int(max(0, min_x)), int(max(0, min_y)), int(min(w - 1, max_x)), int(min(h - 1, y_bot))]
    meta = {
        "class": cls_name,
        "class_id": CLASS_TO_ID[cls_name],
        "height_m": round((y_bot - min_y) / ppm, 3),
        "width_m": round((max_x - min_x) / ppm, 3),
        "ppm": round(ppm, 2),
        "n_layers": n_layers,
        "is_overhang": is_overhang,
        "is_irregular": is_irregular,
    }
    return img, bbox, meta


def generate_negative_scene(
    rng: np.random.Generator, kind: str | None = None
) -> tuple[np.ndarray, str]:
    w, h = 640, 480
    img = _draw_warehouse_background(rng, w, h)
    chosen = kind or str(rng.choice(["empty", "cone", "dark", "overexposed", "blur"]))

    if chosen == "cone":
        # Orange safety cone / small stray item — NOT a pallet
        cx = int(w * rng.uniform(0.32, 0.68))
        by = int(h * rng.uniform(0.84, 0.90))
        pts = np.array([[cx, by - 68], [cx - 24, by], [cx + 24, by]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (25, 115, 240))
        cv2.line(img, (cx - 10, by - 36), (cx + 10, by - 36), (242, 244, 246), 7)
        cv2.rectangle(img, (cx - 30, by - 4), (cx + 30, by + 6), (25, 115, 240), -1)
        img = _apply_sensor_augmentations(img, rng)
    elif chosen in ("dark", "overexposed", "blur"):
        img = _apply_sensor_augmentations(img, rng, force_bad=chosen)
    else:
        img = _apply_sensor_augmentations(img, rng)

    return img, chosen


def bbox_to_yolo_line(cls_id: int, bbox: list[int], w: int = 640, h: int = 480) -> str:
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=220)
    parser.add_argument("--val-per-class", type=int, default=45)
    parser.add_argument("--test-per-class", type=int, default=45)
    parser.add_argument("--neg-train", type=int, default=120)
    parser.add_argument("--neg-val", type=int, default=30)
    parser.add_argument("--neg-test", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    settings = load_settings()
    preprocessor = ImagePreprocessor(settings)
    iso_fp = settings["iso_footprints"][settings["camera"]["default_iso_footprint"]]
    ppm_nom = float(settings["camera"]["pixels_per_meter"])

    ds_root = ROOT_DIR / "data" / "yolo_dataset"
    if ds_root.exists():
        shutil.rmtree(ds_root)
    for split in ("train", "val", "test"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    splits_spec = {
        "train": (args.train_per_class, args.neg_train),
        "val": (args.val_per_class, args.neg_val),
        "test": (args.test_per_class, args.neg_test),
    }

    csv_rows: list[dict[str, Any]] = []
    for split, (pos_per_cls, neg_count) in splits_spec.items():
        idx = 0
        for cls_name in CLASS_NAMES:
            for _ in range(pos_per_cls):
                img, bbox, meta = generate_pallet_scene(rng, cls_name, ppm_nominal=ppm_nom)
                stem = f"{split}_{cls_name.lower()}_{idx:04d}"
                img_path = ds_root / "images" / split / f"{stem}.jpg"
                lbl_path = ds_root / "labels" / split / f"{stem}.txt"
                cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                lbl_path.write_text(
                    bbox_to_yolo_line(meta["class_id"], bbox) + "\n", encoding="utf-8"
                )

                # Extract OpenCV features using the EXACT production pipeline!
                pre = preprocessor.process(img)
                feats = extract_pallet_features(
                    pre.processed_bgr, pre.gray, pre.edges, bbox, iso_fp, settings
                )
                row = {
                    "split": split,
                    "filename": f"{stem}.jpg",
                    "label": cls_name,
                    "true_height_m": meta["height_m"],
                    "true_width_m": meta["width_m"],
                    "true_layers": meta["n_layers"],
                    "is_overhang_gt": int(meta["is_overhang"]),
                    "is_irregular_gt": int(meta["is_irregular"]),
                }
                for col in FEATURE_COLUMNS:
                    row[col] = getattr(feats, col)
                csv_rows.append(row)
                idx += 1

        # Hard negatives (empty YOLO label files)
        for ni in range(neg_count):
            img, neg_kind = generate_negative_scene(rng)
            stem = f"{split}_neg_{neg_kind}_{ni:04d}"
            cv2.imwrite(
                str(ds_root / "images" / split / f"{stem}.jpg"),
                img,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )
            (ds_root / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")

    # Write Ultralytics data.yaml
    data_yaml = {
        "path": str(ds_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    (ds_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )

    # Save CSV features for ML classifier training
    csv_path = ROOT_DIR / "data" / "pallet_features.csv"
    fieldnames = [
        "split", "filename", "label", "true_height_m", "true_width_m",
        "true_layers", "is_overhang_gt", "is_irregular_gt", *FEATURE_COLUMNS,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Build curated sample gallery for one-click Streamlit demo
    gallery_dir = ROOT_DIR / "data" / "sample_gallery"
    if gallery_dir.exists():
        shutil.rmtree(gallery_dir)
    gallery_dir.mkdir(parents=True, exist_ok=True)

    gallery_specs = [
        ("01_small_light_duty.jpg", "SMALL", False, False, None),
        ("02_small_compact_cartons.jpg", "SMALL", False, False, None),
        ("03_medium_standard_duty.jpg", "MEDIUM", False, False, None),
        ("04_medium_irregular_top.jpg", "MEDIUM", False, True, None),
        ("05_large_heavy_duty.jpg", "LARGE", False, False, None),
        ("06_large_overhang_alert.jpg", "LARGE", True, False, None),
        ("07_negative_empty_station.jpg", None, False, False, "empty"),
        ("08_negative_dark_frame.jpg", None, False, False, "dark"),
    ]
    for fname, cls_name, ov, irr, neg_kind in gallery_specs:
        if cls_name is not None:
            g_img, _, _ = generate_pallet_scene(
                rng, cls_name, ppm_nominal=ppm_nom, force_overhang=ov, force_irregular=irr
            )
        else:
            g_img, _ = generate_negative_scene(rng, kind=neg_kind)
        cv2.imwrite(str(gallery_dir / fname), g_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

    total_pos = len(csv_rows)
    total_neg = args.neg_train + args.neg_val + args.neg_test
    print(f"Dataset generated successfully!")
    print(f"  Positive pallet frames : {total_pos} ({args.train_per_class*3} train / {args.val_per_class*3} val / {args.test_per_class*3} test)")
    print(f"  Negative / bad frames  : {total_neg} ({args.neg_train} train / {args.neg_val} val / {args.neg_test} test)")
    print(f"  YOLO dataset config    : {ds_root / 'data.yaml'}")
    print(f"  ML features CSV        : {csv_path}")
    print(f"  Demo sample gallery    : {gallery_dir} ({len(gallery_specs)} images)")


if __name__ == "__main__":
    main()
