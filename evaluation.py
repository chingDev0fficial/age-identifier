"""Final held-out regression evaluation. Positive errors mean overestimation."""
import json
from pathlib import Path

import numpy as np

from age_classifier import AgeClassifier
from artifacts import write_json
from data.ages import GROUPS, age_bins


def regression_metrics(actual, predicted):
    y, p = (np.asarray(a, dtype=np.float64).ravel() for a in (actual, predicted))
    if not len(y) or y.shape != p.shape or not np.isfinite([y, p]).all():
        raise ValueError("Expected matching finite nonempty age vectors")
    error = p - y
    absolute = abs(error)
    mse = float(np.mean(error**2))
    variance = float(np.var(y))
    metrics = dict(count=len(y), mse=mse, mae=float(absolute.mean()), rmse=float(np.sqrt(mse)),
                   median_absolute_error=float(np.median(absolute)),
                   r2=1-mse/variance if variance else None, mean_signed_error=float(error.mean()))
    for years in (1, 3, 5, 10):
        metrics[f"within_{years}_pct"] = float(100*np.mean(absolute <= years))
    return metrics


def age_groups(actual, predicted, min_samples=30):
    bins = age_bins(actual)
    groups = {}
    for i, name in enumerate(GROUPS):
        mask = bins == i
        n = int(mask.sum())
        group = dict(count=n, support="missing" if not n else "limited" if n < min_samples else "observed")
        if n:
            scores = regression_metrics(np.asarray(actual).ravel()[mask], np.asarray(predicted).ravel()[mask])
            for key in ("mae", "rmse", "mean_signed_error", "within_5_pct"):
                group[key] = scores[key]
        groups[name] = group
    return groups


def analyze(rows, metadata, test):
    first, final = rows[0], rows[-1]
    best = rows[metadata["best_epoch"]-1]
    change = final["val_mae"] - best["val_mae"]
    observations = []
    if change > 0 and final["train_mae"] < best["train_mae"]:
        observations.append("Training MAE fell while validation MAE rose after selection. Possible overfitting.")
    if final["val_mae"] >= first["val_mae"] and final["train_mae"] >= first["train_mae"]:
        observations.append("Neither MAE improved overall. Investigate underfitting or optimization.")
    tail = rows[-metadata["patience"]:]
    if len(tail) > 1:
        values = np.array([r["val_mae"] for r in tail])
        if np.ptp(values) <= metadata["min_delta"] and metadata["monitor"] == "val_mae":
            observations.append("Recent validation MAE stayed within min_delta, consistent with a plateau.")
        elif np.diff(values).min() < 0 < np.diff(values).max():
            observations.append("Recent validation MAE fluctuated. Inspect the curve for instability.")
    return dict(final_train_mae=final["train_mae"], final_val_mae=final["val_mae"],
                best_epoch=best["epoch"], selected_train_mae=best["train_mae"],
                selected_val_mae=best["val_mae"], minimum_val_mae=min(r["val_mae"] for r in rows),
                test_mae=test["mae"], best_epoch_gap=best["val_mae"]-best["train_mae"],
                val_mae_change_from_first=final["val_mae"]-first["val_mae"],
                val_mae_change_since_selection=change, stopped_early=metadata["stopped_early"],
                observations=observations)


def load_best(root=".", device="auto"):
    root = Path(root)
    meta = json.loads((root / "models/training_metadata.json").read_text())
    rows = json.loads((root / "results/training_history.json").read_text())
    model = AgeClassifier(**meta["architecture"], learning_rate=meta["learning_rate"],
                          device=device, dtype=meta["dtype"])
    model.load(root / "models/best_model.npz")
    return model, rows, meta


def evaluate(model, test, rows, metadata, root="."):
    from visualization.regression import evaluation_plots

    x, y = test
    pred = model.predict(x, batch_size=metadata["batch_size"])
    metrics = regression_metrics(y, pred)
    metrics["groups"] = age_groups(y, pred)
    metrics["analysis"] = analyze(rows, metadata, metrics)
    write_json(Path(root) / "results/evaluation_metrics.json", metrics)
    evaluation_plots(y.ravel(), pred.ravel(), metrics["groups"], Path(root) / "plots")
    print(json.dumps(metrics, indent=2))
    return metrics
