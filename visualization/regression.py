"""Plot persisted regression history and held-out performance."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, ax, folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / filename, dpi=160)
    plt.close(fig)


def training_plots(rows, metadata, folder="plots"):
    epochs = [r["epoch"] for r in rows]
    for key, label, filename in [
        ("mse", "Mean squared error (years squared)", "training_loss.png"),
        ("mae", "Mean absolute error (years)", "training_mae.png"),
        ("rmse", "Root mean squared error (years)", "training_rmse.png"),
        ("gap", "Validation minus training MAE (years)", "generalization_gap.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        if key == "gap":
            ax.plot(epochs, [r["val_mae"]-r["train_mae"] for r in rows], label="MAE gap")
            ax.axhline(0, color="gray", linewidth=1)
        else:
            for prefix, name in [("train", "Training"), ("val", "Validation")]:
                ax.plot(epochs, [r[prefix+"_"+key] for r in rows], label=name, marker=".", ms=4)
        best = metadata["best_epoch"]
        ax.axvline(best, color="seagreen", linestyle="--", label=f"Best epoch {best}")
        if metadata["stopped_early"]:
            ax.axvline(epochs[-1], color="firebrick", linestyle=":", label=f"Stopped at {epochs[-1]}")
        ax.set(xlabel="Epoch", ylabel=label,
               title="Generalization gap" if key == "gap" else f"Training and validation {key.upper()}")
        _save(fig, ax, Path(folder), filename)


def evaluation_plots(actual, predicted, groups, folder):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=.3, s=12, label="Test faces")
    bounds = [actual.min(), actual.max()]
    ax.plot(bounds, bounds, "--", color="firebrick", label="Perfect estimate")
    ax.set(title="Estimated and actual age", xlabel="Actual age (years)", ylabel="Estimate (years)")
    _save(fig, ax, folder, "prediction_vs_actual.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(predicted-actual, bins=35, label="Test faces")
    ax.axvline(0, color="firebrick", linestyle="--", label="Zero error")
    ax.set(title="Signed prediction errors", xlabel="Estimate minus actual age (years)", ylabel="Faces")
    _save(fig, ax, folder, "residual_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    indices = np.arange(len(groups))
    for offset, key, name in [(-.19, "mae", "MAE"), (.19, "mean_signed_error", "Mean signed error")]:
        ax.bar(indices+offset, [v.get(key, np.nan) for v in groups.values()], .38, label=name)
    labels = [f"{k}\nn={v['count']}" + ("*" if v["support"] != "observed" else "")
              for k, v in groups.items()]
    ax.set_xticks(indices, labels)
    ax.axhline(0, color="gray", lw=1)
    ax.set(title="Test errors by actual age", xlabel="Age group (years)    * fewer than 30 samples",
           ylabel="Error (years)")
    _save(fig, ax, folder, "age_group_performance.png")
