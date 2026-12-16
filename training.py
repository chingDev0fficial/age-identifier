"""Mini-batch SGD and validation-based model selection."""
from copy import copy
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from artifacts import atomic, write_json
from core.backend import host


@dataclass
class EarlyStopping:
    patience: int = 10
    min_delta: float = 0.01
    enabled: bool = True
    best: float = float("inf")
    reference: float = float("inf")
    best_epoch: int = 0
    wait: int = 0

    def __post_init__(self):
        if self.patience < 1 or self.min_delta < 0 or not np.isfinite(self.min_delta):
            raise ValueError("Use positive patience and finite nonnegative min_delta")

    def update(self, value: float, epoch: int):
        """Strict minima select weights. Cumulative gains beyond delta reset patience."""
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite monitored metric")
        improved = value < self.best
        if improved:
            self.best, self.best_epoch = value, epoch
        if value < self.reference - self.min_delta:
            self.reference, self.wait = value, 0
        else:
            self.wait += 1
        return improved, self.enabled and self.wait >= self.patience


def batches(model, images, labels, order, batch_size):
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        yield (model.backend.array(images[indices], model.dtype),
               model.backend.array(labels[indices], model.dtype if model.age_mode else None))


def _metrics(model, sums, n):
    first, second = host(model.xp.stack(sums)) / n
    if not np.isfinite([first, second]).all():
        raise FloatingPointError("Nonfinite metrics. Check inputs and learning rate. Checkpoints unchanged.")
    if not model.age_mode:
        return dict(loss=float(first), accuracy=float(second))
    return dict(mse=float(first), mae=float(second), rmse=float(np.sqrt(first)))


def validate(model, images, labels, batch_size=32):
    """A shallow copy shares weights but writes to its own forward caches."""
    if not len(images) or len(images) != len(labels) or batch_size < 1:
        raise ValueError("Invalid validation data or batch size")
    evaluator = copy(model)
    a = b = 0
    for i in range(0, len(images), batch_size):
        x = images[i:i+batch_size]
        loss, score = evaluator.forward(x, labels[i:i+batch_size])
        a, b = a + loss * len(x), b + score * len(x)
    return _metrics(model, (a, b), len(images))


def save_history(root, rows, metadata):
    write_json(root / "results/training_history.json", rows)
    with atomic(root / "results/training_history.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "models/training_metadata.json", metadata)


def train(model, images, labels, *, epochs=100, batch_size=32, seed=42, validation=None,
          early_stopping=True, monitor="val_mae", patience=10, min_delta=0.01,
          restore_best_weights=True, output_dir=None, split_info=None,
          return_history=False, progress=True):
    """Use output_dir for persistent artifacts. Default return remains two metric lists."""
    if min(epochs, batch_size, len(images)) < 1 or len(images) != len(labels):
        raise ValueError("Use positive epochs and batch size and matching nonempty data")
    if model.age_mode and monitor not in ("val_mae", "val_mse", "val_rmse"):
        raise ValueError("Choose val_mae, val_mse or val_rmse")
    if not model.age_mode:
        monitor = "val_loss"
    stopping = EarlyStopping(patience, min_delta, early_stopping and validation is not None)
    root = Path(output_dir) if output_dir is not None else None
    if root is not None and validation is None:
        raise ValueError("Checkpoint selection requires validation data")
    device = model.backend
    print(device.name, device.memory())
    rng = np.random.default_rng(seed)
    rows, best_weights = [], None
    count = (len(images) + batch_size - 1) // batch_size
    device.sync()
    start = perf_counter()
    stopped = False
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        stream = batches(model, images, labels, rng.permutation(len(images)), batch_size)
        a = b = 0
        for x, y in tqdm(stream, total=count, desc=f"Epoch {epoch}/{epochs}",
                         unit="batch", disable=not progress):
            loss, score = model.forward(x, y)
            model.backward(x, y)
            a, b = a + loss * len(x), b + score * len(x)
        metrics = {"train_" + k: v for k, v in _metrics(model, (a, b), len(images)).items()}
        status = ""
        if validation is not None:
            val = validate(model, *validation, batch_size=batch_size)
            metrics.update({"val_" + k: v for k, v in val.items()})
            improved, stopped = stopping.update(metrics[monitor], epoch)
            if improved:
                if root is not None:
                    model.save(root / "models/best_model.npz")
                elif restore_best_weights:
                    best_weights = {k: getattr(model, k).copy() for k in model.parameters}
            status = f"best {monitor}={stopping.best:.4f} at epoch {stopping.best_epoch}"
            if early_stopping:
                status += f" patience={stopping.wait}/{patience}"
        now = perf_counter()
        elapsed = now - start
        rows.append(dict(epoch=epoch, **metrics, learning_rate=model.lr,
                         epoch_seconds=now-tick, patience_counter=stopping.wait))
        summary = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
        eta = 0 if stopped else elapsed*(epochs-epoch)/epoch
        print(f"Epoch {epoch}/{epochs} {summary} {status} "
              f"epoch={now-tick:.2f}s total={elapsed:.2f}s ETA cap={eta:.2f}s {device.memory()}")
        if stopped:
            break

    reason = f"No {monitor} gain beyond {min_delta} for {patience} epochs" if stopped else "Epoch limit reached"
    print(f"{reason} at epoch {epoch}")
    best = rows[stopping.best_epoch-1] if stopping.best_epoch else {}
    if root is not None:
        model.save(root / "models/last_model.npz")
    if restore_best_weights and best:
        if root is not None:
            model.load(root / "models/best_model.npz")
        else:
            for name, weight in best_weights.items():
                setattr(model, name, weight)
        print(f"Restored epoch {stopping.best_epoch} ({monitor}={stopping.best:.4f})")
    metadata = dict(seed=seed, split=split_info, backend=device.name, dtype=model.dtype.name,
                    learning_rate=model.lr, batch_size=batch_size, max_epochs=epochs,
                    completed_epochs=epoch, best_epoch=stopping.best_epoch,
                    best_metrics=best, monitor=monitor, patience=patience, min_delta=min_delta,
                    early_stopping=stopping.enabled, stopped_early=stopped, stop_reason=reason,
                    restore_best_weights=restore_best_weights, duration_seconds=perf_counter()-start,
                    architecture=dict(input_size=model.W1.shape[0], hidden_size1=model.W1.shape[1],
                                      hidden_size2=model.W2.shape[1], output_size=model.W3.shape[1]),
                    convolution=dict(filters=8, kernel=3, stride=2) if model.age_mode else None)
    if root is not None:
        save_history(root, rows, metadata)
    if return_history:
        return rows, metadata
    keys = ("train_mse", "train_mae") if model.age_mode else ("train_loss", "train_accuracy")
    return tuple([row[k] for row in rows] for k in keys)
