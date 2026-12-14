"""Train a random forest on labeled detections, split by scene, and compare with the baseline."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

from .baseline import baseline_predict
from .features import FEATURES, labels, to_matrix

RANGE_BINS = [(0.0, 5.0), (5.0, 9.0), (9.0, 100.0)]


def split_by_scene(records, test_size=0.3, seed=0):
    """Train/test indices with no scene in both sets (avoids leakage between near-identical frames)."""
    groups = np.array([r["scene_id"] for r in records])
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(np.zeros(len(records)), groups=groups))
    return tr, te


def evaluate(y_true, y_pred, classes):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def _acc(y, yhat, mask):
    return float((y[mask] == yhat[mask]).mean()) if mask.any() else None


def train_and_evaluate(records, seed=0, test_size=0.3, n_estimators=200):
    X, y = to_matrix(records), labels(records)
    tr, te = split_by_scene(records, test_size, seed)
    clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    clf.fit(X[tr], y[tr])
    y_te = y[te]
    y_ml = clf.predict(X[te])
    y_bl = baseline_predict([records[i] for i in te])
    classes = sorted(set(y.tolist()))
    res = {
        "features": FEATURES, "classes": classes,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_train_scenes": int(len({records[i]["scene_id"] for i in tr})),
        "n_test_scenes": int(len({records[i]["scene_id"] for i in te})),
        "ml": evaluate(y_te, y_ml, classes), "baseline": evaluate(y_te, y_bl, classes),
        "feature_importance": dict(zip(FEATURES, map(float, clf.feature_importances_))),
    }
    rng_te = X[te, 0]
    src_te = np.array([records[i]["source"] for i in te])
    res["by_range"] = {}
    for lo, hi in RANGE_BINS:
        m = (rng_te >= lo) & (rng_te < hi)
        res["by_range"][f"{lo:g}-{hi:g} m"] = {"n": int(m.sum()), "ml": _acc(y_te, y_ml, m), "baseline": _acc(y_te, y_bl, m)}
    res["by_source"] = {s: {"n": int((src_te == s).sum()), "ml": _acc(y_te, y_ml, src_te == s),
                            "baseline": _acc(y_te, y_bl, src_te == s)} for s in ("lidar", "ultrasonic")}
    res["ml_loses"] = where_ml_loses(res)
    return res, clf


def where_ml_loses(res):
    """Every slice where the baseline is strictly better than the model."""
    out = []
    for c in res["classes"]:
        a, b = res["ml"]["per_class"][c], res["baseline"]["per_class"][c]
        for k in ("recall", "precision"):
            if a["support"] and b[k] > a[k]:
                out.append(f"class {c} {k}: baseline {b[k]:.3f} > model {a[k]:.3f}")
    for group in ("by_range", "by_source"):
        for name, v in res[group].items():
            if v["ml"] is not None and v["baseline"] > v["ml"]:
                out.append(f"{group} {name}: baseline {v['baseline']:.3f} > model {v['ml']:.3f} (n={v['n']})")
    return out
