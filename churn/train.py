"""Train, compare, evaluate and save the churn model.

Usage:  python -m churn.train --data data/telco_churn.csv
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import load_dataset
from .features import AddFeatures
from .impact import build_threshold_curve
from .schema import CATEGORICAL, INPUT_COLUMNS, NUMERIC_INPUT, NUMERIC_MODEL

SEED = 42


def build_pipeline(clf):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_MODEL),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("features", AddFeatures()), ("prep", prep), ("clf", clf)])


def candidates():
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            {"clf__C": [0.05, 0.1, 0.5, 1, 5]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [3, 8, 15]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
            {"clf__learning_rate": [0.03, 0.06], "clf__max_leaf_nodes": [8, 16],
             "clf__l2_regularization": [1.0, 10.0], "clf__max_iter": [150]},
        ),
    }


def best_threshold(y_true, proba):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])


def main(data_path, out_dir, report_dir):
    out_dir, report_dir = Path(out_dir), Path(report_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    report_dir.mkdir(exist_ok=True, parents=True)

    X, y = load_dataset(data_path)
    print(f"Rows: {len(X)} | churn rate: {y.mean():.1%}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    for name, (clf, grid) in candidates().items():
        gs = GridSearchCV(build_pipeline(clf), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        results[name] = {"cv_roc_auc": round(float(gs.best_score_), 4),
                         "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}}
        fitted[name] = gs.best_estimator_
        print(f"{name:20s} CV ROC-AUC = {gs.best_score_:.4f}  {gs.best_params_}")

    best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])
    model = fitted[best_name]
    print("Selected:", best_name)

    # Decision threshold chosen on out-of-fold predictions (never on the test set).
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr = round(best_threshold(y_tr, oof), 4)
    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= thr).astype(int)
    threshold_curve, test_churn_rate = build_threshold_curve(y_te, proba, round(thr, 4))
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    metrics = {
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "roc_auc": round(roc_auc_score(y_te, proba), 4),
        "pr_auc": round(average_precision_score(y_te, proba), 4),
        "majority_baseline_accuracy": round(1 - float(y_te.mean()), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "test_rows": int(len(y_te)),
    }
    print("Test metrics:", json.dumps(metrics, indent=2))

    pi = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                random_state=SEED, n_jobs=-1)
    order = np.argsort(pi.importances_mean)[::-1]
    importance = [{"feature": INPUT_COLUMNS[i], "importance": round(float(pi.importances_mean[i]), 4)}
                  for i in order]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    RocCurveDisplay.from_predictions(y_te, proba, ax=ax, name=best_name)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title("ROC curve (test set)")
    fig.tight_layout(); fig.savefig(report_dir / "roc_curve.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["Stay", "Churn"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix (threshold {thr:.2f})")
    fig.tight_layout(); fig.savefig(report_dir / "confusion_matrix.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = list(results); vals = [results[n]["cv_roc_auc"] for n in names]
    ax.barh(names, vals, color="#4f6df5"); ax.set_xlim(min(vals) - 0.03, max(vals) + 0.012)
    for i, v in enumerate(vals): ax.text(v, i, f" {v:.3f}", va="center")
    ax.set_title("Model comparison (5-fold CV ROC-AUC)")
    fig.tight_layout(); fig.savefig(report_dir / "model_comparison.png", dpi=130); plt.close(fig)

    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top], color="#4f6df5")
    ax.set_title("Permutation importance (drop in ROC-AUC)")
    fig.tight_layout(); fig.savefig(report_dir / "feature_importance.png", dpi=130); plt.close(fig)

    # Refit on ALL data for deployment; reported metrics stay from the held-out test split.
    final = build_pipeline(candidates()[best_name][0])
    final.set_params(**{f"clf__{p}": v for p, v in results[best_name]["best_params"].items()})
    final.fit(X, y)

    meta = {
        "model_name": best_name,
        "threshold": round(thr, 4),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_rows": int(len(X)),
        "churn_rate": round(float(y.mean()), 4),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "options": {c: sorted(X[c].unique().tolist()) for c in CATEGORICAL},
        "numeric_ranges": {c: {"min": float(X[c].min()), "max": float(X[c].max())} for c in NUMERIC_INPUT},
        "comparison": results,
        "test_metrics": metrics,
        "test_churn_rate": round(test_churn_rate, 4),
        "threshold_curve": threshold_curve,
        "feature_importance": importance,
    }
    joblib.dump(final, out_dir / "churn_model.joblib", compress=3)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps({"comparison": results, "test": metrics}, indent=2))
    print(f"Saved model to {out_dir/'churn_model.joblib'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/telco_churn.csv")
    ap.add_argument("--out", default="model")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    main(a.data, a.out, a.reports)
