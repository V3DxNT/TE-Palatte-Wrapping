# AI-Driven Pallet Wrapping Station

**Presented to:** TE Connectivity  
**Team Members:** Vedant · Akash · Akshita Sanvi · Sumit Sharma · Vivek Kashyap  
**Institution:** Department of Computer Science & Engineering, Nitte Meenakshi Institute of Technology (NMIT)

An end-to-end, company-ready computer vision and ML automation system that replaces manual wrapping-program selection on industrial pallet stretch wrappers with a closed-loop **5-Stage Vision → Detection Gate → Classification → Decision Engine → PLC-Ready UI** pipeline.

---

## Architecture (6 Layers)

| Layer | Module | Files | Technology |
|---|---|---|---|
| **Layer 1** | Image Acquisition | `app.py`, `api/main.py` | Webcam, RGB Image Upload, Sample Gallery, FastAPI |
| **Layer 2** | OpenCV Pre-Processing & Quality Gate | `src/preprocessor.py` | Bilateral Denoising, CLAHE Contrast, Canny Edges, Blur/Exposure Gate |
| **Layer 3** | YOLO Detection & Closed-Loop Gate | `src/yolo_model.py`, `src/detector.py` | Custom `PalletGridYOLO` (PyTorch + ONNX) & Ultralytics YOLOv8/v11 Adapter |
| **Layer 4** | Dimension Est. & ML Classification | `src/features.py`, `src/classifier.py` | 15 ISO-calibrated Geometry/Load Features + 5-Fold CV Best `scikit-learn` Model |
| **Layer 5** | Rule & Physics Decision Engine | `src/decision_engine.py` | Containment Force (`Wrap Force × Layers`), Overhang/Stability Safety Rules |
| **Layer 6** | Dashboard, PLC & Audit Log | `app.py`, `src/plc_interface.py`, `src/database.py` | Streamlit (TE Theme), Modbus TCP Register Map, JSON Export, SQLite |

---

## Pallet Profiles & Wrapping Programs

Aligned with ISO 6780 footprints (`1200×1000`, `1200×800 EUR`, `1219×1016 GMA`, `1140×1140`, `1100×1100`, `1067×1067 mm`) and 150–300% pre-stretch:

| Class | Duty Tier | Est. Height | Typical Load | Film Gauge | Tension | Wraps (B/M/T) | Pre-Stretch | Program Code |
|---|---|---|---|---|---|---|---|---|
| **SMALL** | Light-Duty | ~0.8–1.0 m | < 450 kg (< 1,000 lb) | 45–60 ga (11–15 μm) | Low (38%) | 2 / 2 / 2 | 175% | `WP-SML-01` (ID 101) |
| **MEDIUM** | Standard-Duty | ~1.2–1.5 m | 450–900 kg (1k–2k lb) | 70–80 ga (18–20 μm) | Mid (62%) | 3 / 3 / 3 | 225% | `WP-MED-02` (ID 102) |
| **LARGE** | Heavy-Duty | ~1.6–2.0 m | > 900 kg (> 2,000 lb) | 90–120 ga (23–30 μm) | High (84%) | 4 / 4 / 4 + Roping | 265% | `WP-LRG-03` (ID 103) |

Safety modifiers automatically trigger when **load overhang (>5%)** or **asymmetric/irregular stacking** is detected.

---

## Repository Structure

```text
├── .streamlit/          # Streamlit theme configuration (config.toml)
├── api/                 # FastAPI IIoT microservice (main.py)
├── config/              # YAML station settings & wrapping program definitions
├── data/                # Feature dataset, SQLite audit logs & sample_gallery/
├── frontend/            # Reserved for decoupled production HMI/web dashboard
├── models/              # Trained YOLO/classifier artifacts & evaluation metrics
├── scripts/             # Dataset generation, model training & benchmark scripts
├── src/                 # Core 5-stage computer vision, ML, decision & PLC package
├── tests/               # Automated pytest suite
├── app.py               # Current Streamlit monitoring dashboard entrypoint
├── requirements.txt     # Core Python dependencies
└── requirements-yolo.txt  # Optional Ultralytics YOLOv8/v11 dependencies
```

---

## Quick Start

```bash
# 1. Install core dependencies (Python 3.10–3.12)
pip install -r requirements.txt

# 2. Generate dataset (already included under data/)
python scripts/generate_dataset.py

# 3. Train Stage 3 YOLO detector (PyTorch + ONNX export)
python scripts/train_detector.py --epochs 14 --batch-size 24

# 4. Train & benchmark Stage 4 ML classifier (5-fold CV)
python scripts/train_classifier.py

# 5. Run end-to-end held-out benchmark
python scripts/evaluate_pipeline.py

# 6. Run automated test suite
pytest tests/test_pipeline.py -v

# 7. Launch Streamlit Industrial Dashboard
streamlit run app.py

# 8. Launch FastAPI IIoT Microservice (optional, for PLC/SCADA integration)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## Upgrading to Real TE Connectivity Floor Cameras (Ultralytics YOLO)

The included `PalletGridYOLO` model is trained on a synthetic industrial pallet dataset (`data/yolo_dataset/`) containing 1,110 labeled frames (including hard negatives: empty stations, cones, dark/blurry/overexposed captures).

For production floor deployment:
1. `pip install -r requirements-yolo.txt`
2. Collect and annotate real station camera photos in YOLO format (`0=SMALL, 1=MEDIUM, 2=LARGE`) inside `data/yolo_dataset/`.
3. Run `python scripts/train_yolo_ultralytics.py --model yolov8n.pt --epochs 60 --imgsz 640`.
4. Restart `app.py` — `models/yolo_pallet_best.pt` is detected and loaded automatically!

---

## API Endpoints (`api/main.py`)

- `GET /health` — Station status, active detector backend & classifier model
- `GET /programs` — Wrapping program matrix, modifiers & ISO 6780 footprints
- `POST /inspect` — Upload frame (`multipart/form-data`) → returns full pipeline JSON + Modbus register payload
- `GET /history` — Recent SQLite audit records
- `GET /metrics` — Live KPIs & classifier validation metrics
- `POST /feedback` — Record operator ground-truth class correction
