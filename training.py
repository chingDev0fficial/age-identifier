"""Mini-batch SGD with device-side metric accumulation."""
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from core.backend import host


def batches(model, images, labels, order, batch_size):
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        yield (model.backend.array(images[indices], model.dtype),
               model.backend.array(labels[indices], model.dtype if model.age_mode else None))


def train(model, images, labels, *, epochs=30, batch_size=32, seed=42, validation=None):
    """Return per-epoch losses and MAE (classification accuracy for multiclass)."""
    if min(epochs, batch_size, len(images)) < 1 or len(images) != len(labels):
        raise ValueError("Use positive epochs and batch_size and matching nonempty data")
    device = model.backend
    print(device.name, device.memory())
    rng = np.random.default_rng(seed)
    losses, scores = [], []
    metric = "MAE (years)" if model.age_mode else "accuracy"
    count = (len(images) + batch_size - 1) // batch_size
    device.sync()
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        order = rng.permutation(len(images))
        stream = batches(model, images, labels, order, batch_size)
        loss_sum = score_sum = 0
        for x, y in tqdm(stream, total=count, desc=f"Epoch {epoch}/{epochs}", unit="batch"):
            loss, score = model.forward(x, y)
            model.backward(x, y)
            loss_sum = loss_sum + loss * len(x)
            score_sum = score_sum + score * len(x)
        loss = float(host(loss_sum)) / len(images)
        score = float(host(score_sum)) / len(images)
        if not np.isfinite([loss, score]).all():
            raise FloatingPointError("Nonfinite training metrics. Check inputs and reduce learning rate.")
        losses.append(loss)
        scores.append(score)
        extra = ""
        if validation is not None:
            vx, vy = validation
            if model.age_mode:
                pred = model.predict(vx, batch_size=batch_size)
                val = np.abs(pred - vy).mean()
            else:
                val = host(model.forward(vx, vy)[1])
            extra = f" validation {metric}={float(val):.4f}"
        now = perf_counter()
        elapsed = now - start
        print(f"Epoch {epoch}/{epochs} loss={loss:.4f} {metric}={score:.4f}{extra} "
              f"epoch={now-tick:.2f}s total={elapsed:.2f}s "
              f"ETA={elapsed*(epochs-epoch)/epoch:.2f}s {device.memory()}")
    return losses, scores
