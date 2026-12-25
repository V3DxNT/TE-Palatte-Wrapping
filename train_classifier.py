"""Train and compare ML classifiers for Small / Medium / Large pallet categorization.

Models benchmarked (5-fold Stratified CV on train split, then evaluated on held-out test split):
  - RandomForestClassifier
  - GradientBoostingClassifier
  - LogisticRegression (StandardScaler pipeline)
  - SVC (RBF kernel, probability=True, StandardScaler pipeline)

Exports:
  - models/pallet_classifier.joblib
  - models/classifier_metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_COLUMNS

CLASS_ORDER = ["SMALL", "MEDIUM", "LARGE"]


def main() -> None:
    csv_path = ROOT_DIR / "data" / "pallet_features.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run scripts/generate_dataset.py first."
        )

    df = pd.read_csv(csv_path)
    train_df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["label"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label"]

    candidates: dict[str, Pipeline] = {
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=220,
                max_depth=12,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ))
        ]),
        "GradientBoosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=160,
                learning_rate=0.07,
                max_depth=4,
                random_state=42,
            ))
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1500, C=2.0, random_state=42)),
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=3.0, kernel="rbf", probability=True, random_state=42)),
        ]),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison: list[dict[str, Any]] = []
    best_name = ""
    best_f1 = -1.0
    best_pipeline = None

    print("Benchmarking Stage-4 Pallet Classifiers (5-fold Stratified CV):")
    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        test_acc = float(accuracy_score(y_test, preds))
        test_f1 = float(f1_score(y_test, preds, average="macro"))

        entry = {
            "model_name": name,
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1_macro": round(test_f1, 4),
        }
        comparison.append(entry)
        print(
            f"  {name:20s} | CV F1={entry['cv_f1_mean']:.4f} +/- {entry['cv_f1_std']:.4f} | "
            f"Test Acc={entry['test_accuracy']:.4f} | Test F1={entry['test_f1_macro']:.4f}"
        )

        # Select winner by CV score to avoid peeking at test set
        if entry["cv_f1_mean"] > best_f1:
            best_f1 = entry["cv_f1_mean"]
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    y_pred = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER).tolist()
    cls_report = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )

    # Extract feature importances if tree-based (or absolute coef norm for linear)
    estimator = best_pipeline.named_steps["clf"]
    feature_importances: list[dict[str, Any]] = []
    if hasattr(estimator, "feature_importances_"):
        imps = estimator.feature_importances_
        for col, val in sorted(zip(FEATURE_COLUMNS, imps), key=lambda kv: kv[1], reverse=True):
            feature_importances.append({"feature": col, "importance": round(float(val), 4)})
    elif hasattr(estimator, "coef_"):
        imps = np.mean(np.abs(estimator.coef_), axis=0)
        imps = imps / max(1e-8, np.sum(imps))
        for col, val in sorted(zip(FEATURE_COLUMNS, imps), key=lambda kv: kv[1], reverse=True):
            feature_importances.append({"feature": col, "importance": round(float(val), 4)})

    models_dir = ROOT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "pallet_classifier.joblib"
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_name,
            "classes": list(best_pipeline.classes_),
            "feature_columns": FEATURE_COLUMNS,
        },
        model_path,
    )

    metrics = {
        "selected_model": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "classes": CLASS_ORDER,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "comparison": comparison,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "confusion_matrix": cm,
        "per_class_report": {
            c: {
                "precision": round(float(cls_report[c]["precision"]), 4),
                "recall": round(float(cls_report[c]["recall"]), 4),
                "f1": round(float(cls_report[c]["f1-score"]), 4),
                "support": int(cls_report[c]["support"]),
            }
            for c in CLASS_ORDER
        },
        "feature_importances": feature_importances,
    }
    meta_path = models_dir / "classifier_metrics.json"
    meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nWinner selected by 5-fold CV: {best_name}")
    print(f"  Test Accuracy : {metrics['test_accuracy']:.4f}")
    print(f"  Test F1 Macro : {metrics['test_f1_macro']:.4f}")
    print(f"  Saved model   : {model_path}")
    print(f"  Saved metrics : {meta_path}")


if __name__ == "__main__":
    main()
