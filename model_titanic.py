"""Train and evaluate a baseline logistic regression model for Titanic survival."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "titanic_cleaned.csv"
OUT = ROOT / "outputs"


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Prepared dataset not found: {INPUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    target = "survived"
    drop_columns = [column for column in (target, "alive", "who") if column in data.columns]
    X = data.drop(columns=drop_columns)
    y = pd.to_numeric(data[target], errors="raise").astype("int8")

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class": "survived (1)",
        "features_used": X.columns.tolist(),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix_labels": ["did not survive (0)", "survived (1)"],
        "confusion_matrix": [[int(v) for v in row] for row in __import__("sklearn.metrics").metrics.confusion_matrix(y_test, predictions)],
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    display = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Did not survive", "Survived"], cmap="Blues", values_format="d"
    )
    display.ax_.set_title("Titanic baseline: confusion matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(OUT / "confusion_matrix.png", dpi=160)
    plt.close(display.figure_)

    report = f"""# Titanic Survival Model: Evaluation

## Approach

- **Task:** binary classification; predict `survived` (1) versus did not survive (0).
- **Baseline model:** logistic regression with balanced class weights.
- **Split:** stratified 80% training / 20% test, random seed 42.
- **Preprocessing:** numeric features are median-imputed and standardized; categorical features are most-frequent-imputed and one-hot encoded. Preprocessing is fitted inside the training pipeline to avoid using test-set statistics during training.
- `alive` was excluded because it duplicates the target. `who` was excluded because it is derived from age and sex, which avoids adding a redundant feature.

## Test-set metrics

| Metric | Score |
|---|---:|
| Accuracy | {metrics['accuracy']:.3f} |
| Precision (survived) | {metrics['precision']:.3f} |
| Recall (survived) | {metrics['recall']:.3f} |
| F1 (survived) | {metrics['f1']:.3f} |
| ROC AUC | {metrics['roc_auc']:.3f} |

The confusion matrix image is `confusion_matrix.png`; the raw counts and full-precision metrics are in `metrics.json`.

## Interpretation

Precision describes how many passengers predicted to survive did survive. Recall describes how many actual survivors the model identified. F1 balances precision and recall, while ROC AUC measures how well scores rank survivors above non-survivors across thresholds. No single score fully describes model quality.

## Limitations

- One holdout split gives only one estimate and may be sensitive to the random split; cross-validation and a simple baseline comparison would strengthen evaluation.
- The dataset is small, historical, and has imputed fields from Task 1. Results may change under different cleaning assumptions.
- The model learns associations and does not establish causes. It should not be used for consequential real-world decisions.
- Similar rows may represent distinct passengers because there is no unique passenger ID.
- Class weighting and the default 0.5 probability threshold affect the precision/recall tradeoff; threshold choice should follow the intended use.
"""
    (OUT / "model_evaluation.md").write_text(report, encoding="utf-8")
    print(f"Rows: {len(data)}; train: {len(X_train)}; test: {len(X_test)}")
    print(f"Accuracy: {metrics['accuracy']:.3f}; F1: {metrics['f1']:.3f}; ROC AUC: {metrics['roc_auc']:.3f}")
    print(f"Report: {OUT / 'model_evaluation.md'}")


if __name__ == "__main__":
    main()
