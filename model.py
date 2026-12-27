"""
model.py — Fraud detection model (Random Forest) + evaluation metrics
Takes raw rows/labels from the database and returns evaluation results
including confusion matrix data for Chart.js visualisations.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_score, recall_score
)


def run_analysis(rows: list, labels: list) -> dict:
    """
    Trains a Random Forest on the provided data, evaluates it,
    and returns all metrics + chart data needed by the frontend.

    Returns a dict with:
      metrics      — accuracy, f1, roc_auc, precision, recall
      confusion    — [[TN,FP],[FN,TP]]
      roc_curve    — {fpr: [...], tpr: [...]}
      feature_imp  — {names: [...], values: [...]}
      class_dist   — {labels: ['Legit','Fraud'], counts: [n0, n1]}
      error        — string if something went wrong, else None
    """
    if len(rows) < 20:
        return {"error": "Need at least 20 rows to run analysis."}

    # ── Build feature matrix ──────────────────
    feature_names = list(rows[0].keys())
    X = np.array([[r[k] for k in feature_names] for r in rows],
                 dtype=np.float32)
    y = np.array(labels, dtype=int)

    if len(np.unique(y)) < 2:
        return {"error": "Dataset must contain both fraud (1) and legitimate (0) records."}

    # ── Scale + split ─────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Ensure test set has both classes — fall back to smaller test size if needed
    for test_size in [0.25, 0.15, 0.10]:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, stratify=y, random_state=42
        )
        if len(np.unique(y_test)) == 2:
            break
    else:
        # Last resort: manual split ensuring at least 1 fraud in test
        fraud_idx = np.where(y == 1)[0]
        legit_idx = np.where(y == 0)[0]
        if len(fraud_idx) < 2:
            return {"error": "Need at least 2 fraud records to evaluate. Upload more data."}
        test_fraud = fraud_idx[:max(1, len(fraud_idx)//4)]
        test_legit = legit_idx[:max(1, len(legit_idx)//4)]
        test_idx   = np.concatenate([test_fraud, test_legit])
        train_idx  = np.setdiff1d(np.arange(len(y)), test_idx)
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

    # ── Train ─────────────────────────────────
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # ── Predict ───────────────────────────────
    y_pred  = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    # ── Metrics ───────────────────────────────
    acc       = round(float(accuracy_score(y_test, y_pred)),    4)
    f1        = round(float(f1_score(y_test, y_pred,
                                     zero_division=0)),          4)
    precision = round(float(precision_score(y_test, y_pred,
                                            zero_division=0)),   4)
    recall    = round(float(recall_score(y_test, y_pred,
                                         zero_division=0)),      4)
    # ROC-AUC needs both classes present in test set
    if len(np.unique(y_test)) == 2:
        roc_auc = round(float(roc_auc_score(y_test, y_proba)), 4)
    else:
        roc_auc = None   # will show as N/A in UI

    # ── Confusion matrix ──────────────────────
    cm = confusion_matrix(y_test, y_pred).tolist()

    # ── ROC curve (downsample to 200 pts for JSON) ──
    if len(np.unique(y_test)) == 2:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        step   = max(1, len(fpr) // 200)
        fpr_ds = [round(float(v), 4) for v in fpr[::step]]
        tpr_ds = [round(float(v), 4) for v in tpr[::step]]
    else:
        fpr_ds, tpr_ds = [0.0, 1.0], [0.0, 1.0]   # flat diagonal fallback

    # ── Feature importances (top 15) ─────────
    importances = clf.feature_importances_
    top_idx     = np.argsort(importances)[::-1][:15]
    feat_names  = [feature_names[i] for i in top_idx]
    feat_vals   = [round(float(importances[i]), 4) for i in top_idx]

    # ── Class distribution ────────────────────
    unique, counts = np.unique(y, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))

    return {
        "error": None,
        "metrics": {
            "accuracy" : acc,
            "f1"       : f1,
            "roc_auc"  : roc_auc,
            "precision": precision,
            "recall"   : recall,
        },
        "confusion"   : cm,
        "roc_curve"   : {"fpr": fpr_ds, "tpr": tpr_ds},
        "feature_imp" : {"names": feat_names, "values": feat_vals},
        "class_dist"  : {
            "labels": ["Legitimate", "Fraud"],
            "counts": [count_map.get(0, 0), count_map.get(1, 0)]
        },
        "train_size"  : len(y_train),
        "test_size"   : len(y_test),
    }
