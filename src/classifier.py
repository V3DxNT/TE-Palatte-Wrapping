"""Layer 4B — Trained ML Pallet Classifier (Small / Medium / Large)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import resolve_path
from src.features import FEATURE_COLUMNS, PalletFeatures


@dataclass
class ClassificationResult:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str
    needs_review: bool
    review_reason: str | None = None


class PalletClassifier:
    """Loads best trained scikit-learn Pipeline and classifies S/M/L pallets."""

    def __init__(self, settings: dict[str, Any]) -> None:
        clf_cfg = settings.get("classification", {})
        self.model_path = resolve_path(clf_cfg.get("model_path", "models/pallet_classifier.joblib"))
        self.meta_path = resolve_path(clf_cfg.get("metadata_path", "models/classifier_metrics.json"))
        self.min_conf = float(clf_cfg.get("min_confidence_for_auto", 0.60))

        self.model = None
        self.classes: list[str] = ["SMALL", "MEDIUM", "LARGE"]
        self.model_name = "Rule-Height Fallback"
        self.metrics: dict[str, Any] = {}

        if self.model_path.exists():
            bundle = joblib.load(self.model_path)
            if isinstance(bundle, dict) and "pipeline" in bundle:
                self.model = bundle["pipeline"]
                self.classes = [str(c) for c in bundle.get("classes", self.classes)]
                self.model_name = str(bundle.get("model_name", "Trained ML Classifier"))
            else:
                self.model = bundle
                self.model_name = "Trained ML Classifier"

        if self.meta_path.exists():
            try:
                self.metrics = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.metrics = {}

    def classify(self, features: PalletFeatures) -> ClassificationResult:
        if self.model is not None:
            vec = features.to_model_vector()
            df = pd.DataFrame([vec], columns=FEATURE_COLUMNS)
            probs_arr = self.model.predict_proba(df)[0]
            probs = {
                cls: round(float(p), 4)
                for cls, p in zip(self.classes, probs_arr)
            }
            best_idx = int(np.argmax(probs_arr))
            pred_cls = self.classes[best_idx]
            conf = float(probs_arr[best_idx])
            needs_review = conf < self.min_conf
            reason = (
                f"Classifier confidence ({conf:.0%}) below auto-dispatch threshold ({self.min_conf:.0%})."
                if needs_review
                else None
            )
            return ClassificationResult(
                predicted_class=pred_cls,
                confidence=round(conf, 4),
                probabilities=probs,
                model_name=self.model_name,
                needs_review=needs_review,
                review_reason=reason,
            )

        # Fallback only if model artifact hasn't been trained yet
        h = features.est_height_m
        if h < 1.10:
            pred, probs = "SMALL", {"SMALL": 0.90, "MEDIUM": 0.09, "LARGE": 0.01}
        elif h < 1.55:
            pred, probs = "MEDIUM", {"SMALL": 0.08, "MEDIUM": 0.84, "LARGE": 0.08}
        else:
            pred, probs = "LARGE", {"SMALL": 0.01, "MEDIUM": 0.09, "LARGE": 0.90}
        return ClassificationResult(
            predicted_class=pred,
            confidence=probs[pred],
            probabilities=probs,
            model_name="Rule-Height Fallback (untrained)",
            needs_review=True,
            review_reason="ML classifier artifact missing. Run scripts/train_classifier.py.",
        )
