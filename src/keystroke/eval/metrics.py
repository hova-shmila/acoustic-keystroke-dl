"""Model 1 (keystroke classifier) metrics, from true labels and predicted probabilities.

Overall: loss (cross-entropy), top-1 and top-k accuracy, precision / recall / F1
(macro and support-weighted), balanced accuracy (= macro recall) and expected
calibration error (ECE: how far the model's confidence is from its accuracy).
Macro averages run over the classes present in y_true.
Breakdowns: per class (precision, recall, F1, top-k, support), per group
(e.g. environment, weak clips), confusion matrix and the most frequent confusions.
"""

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """cm[i, j] = number of clips of class i predicted as class j."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def top_k_hits(y_true: np.ndarray, probs: np.ndarray, k: int) -> np.ndarray:
    """Boolean per clip: is the true class among the k most probable?"""
    k = min(k, probs.shape[1])
    top = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    return (top == y_true[:, None]).any(axis=1)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int) -> float:
    """Weighted mean |accuracy - confidence| over equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def _prf(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-class precision, recall, F1 and support; 0 where undefined."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def summary_metrics(y_true: np.ndarray, probs: np.ndarray, top_k: int, ece_bins: int) -> dict:
    """Headline metrics for a set of clips (empty set -> n = 0 only)."""
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, probs.shape[1])
    precision, recall, f1, support = _prf(cm)
    present = support > 0
    weights = support[present] / support[present].sum()
    p_true = np.clip(probs[np.arange(n), y_true], 1e-12, 1.0)
    return {
        "n": int(n),
        "loss": float(-np.log(p_true).mean()),
        "top1": float((y_pred == y_true).mean()),
        f"top{top_k}": float(top_k_hits(y_true, probs, top_k).mean()),
        "precision_macro": float(precision[present].mean()),
        "recall_macro": float(recall[present].mean()),
        "f1_macro": float(f1[present].mean()),
        "precision_weighted": float((precision[present] * weights).sum()),
        "recall_weighted": float((recall[present] * weights).sum()),
        "f1_weighted": float((f1[present] * weights).sum()),
        "balanced_accuracy": float(recall[present].mean()),
        "ece": expected_calibration_error(y_true, probs, ece_bins),
    }


def evaluate(y_true: np.ndarray, probs: np.ndarray, labels: list[str], groups: dict[str, dict[str, np.ndarray]],
             top_k: int = 5, ece_bins: int = 15, n_confusions: int = 20) -> dict:
    """All metrics for one evaluation set.

    groups: {group_name: {value: boolean mask}}, e.g. {"environment": {"clean": mask, ...},
    "contrast": {"weak": mask, "clear": ~mask}}. Each value gets its own summary_metrics.
    Returns a JSON-ready dict; the confusion matrix is returned as a nested list.
    """
    y_true, probs = np.asarray(y_true), np.asarray(probs, dtype=np.float64)
    if probs.shape[1] != len(labels):
        raise ValueError(f"probs has {probs.shape[1]} classes, labels has {len(labels)}")
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, len(labels))
    precision, recall, f1, support = _prf(cm)
    hits_k = top_k_hits(y_true, probs, top_k)

    per_class = []
    for c, key in enumerate(labels):
        in_class = y_true == c
        per_class.append({
            "key": key, "support": int(support[c]),
            "precision": float(precision[c]), "recall": float(recall[c]), "f1": float(f1[c]),
            f"top{top_k}": float(hits_k[in_class].mean()) if in_class.any() else None,
        })

    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:n_confusions]
    confusions = [{"true": labels[i], "pred": labels[j], "count": int(off[i, j]),
                   "share_of_true": float(off[i, j] / support[i])}
                  for i, j in zip(*np.unravel_index(order, off.shape)) if off[i, j] > 0]

    return {
        "overall": summary_metrics(y_true, probs, top_k, ece_bins),
        "groups": {name: {value: summary_metrics(y_true[mask], probs[mask], top_k, ece_bins)
                          for value, mask in values.items()}
                   for name, values in groups.items()},
        "per_class": per_class,
        "top_confusions": confusions,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
        "top_k": top_k,
    }
