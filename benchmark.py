"""Compare identical float32 SGD workloads without writing checkpoints."""
import argparse
from time import perf_counter

import numpy as np

from age_classifier import AgeClassifier
from core.backend import host
from training import batches


def model_for(device):
    return AgeClassifier(7688, 32, 20, 1, 0.001, device=device, dtype=np.float32)


def benchmark(device, images, labels, batch_size, epochs):
    model = model_for(device)
    backend = model.backend
    print(backend.name, backend.memory())
    order = np.arange(len(images))
    x, y = next(batches(model, images, labels, order, batch_size))
    for _ in range(5):
        model.forward(x, y)
        model.backward(x, y)
    backend.sync()

    # Separately synchronize phases so their barriers don't distort throughput.
    forward = backward = 0.0
    probes = 20
    for _ in range(probes):
        start = perf_counter()
        model.forward(x, y)
        backend.sync()
        mid = perf_counter()
        model.backward(x, y)
        backend.sync()
        end = perf_counter()
        forward += mid - start
        backward += end - mid
    del model, x, y

    # Reset parameters after warm-up. Transfers and shuffling are timed.
    model = model_for(device)
    rng = np.random.default_rng(7)
    backend.sync()
    start = perf_counter()
    for _ in range(epochs):
        order = rng.permutation(len(images))
        for x, y in batches(model, images, labels, order, batch_size):
            loss, _ = model.forward(x, y)
            model.backward(x, y)
    backend.sync()
    total = perf_counter() - start
    if not np.isfinite(host(loss)):
        raise FloatingPointError("Nonfinite benchmark loss")
    steps = epochs * ((len(images) + batch_size - 1) // batch_size)
    print(f"forward {1000*forward/probes:.3f} ms, backward {1000*backward/probes:.3f} ms, "
          f"batch {1000*total/steps:.3f} ms, "
          f"epoch {total/epochs:.4f} s, {epochs*len(images)/total:.1f} images/s, "
          f"total {total:.4f} s")
    if device == "gpu":
        del x, y, loss
        print(backend.memory())
        measure_pool(model, images, labels, order, batch_size)
    return total


def measure_pool(model, images, labels, order, batch_size):
    """Track live pool bytes on every allocation outside the timed section."""
    cp = model.xp
    pool = cp.get_default_memory_pool()

    class Peak(cp.cuda.MemoryHook):
        def malloc_postprocess(self, **kwargs):
            self.high = max(self.high, pool.used_bytes())

    hook = Peak()
    peaks = dict(transfer=0, forward=0, backward=0)
    # Replay an epoch, including transfers and overlapping allocations between steps.
    hook.high = pool.used_bytes()
    with hook:
        for x, y in batches(model, images, labels, order, batch_size):
            peaks["transfer"] = max(peaks["transfer"], hook.high)
            for phase, method in (("forward", model.forward), ("backward", model.backward)):
                hook.high = pool.used_bytes()
                method(x, y)
                peaks[phase] = max(peaks[phase], hook.high)
            hook.high = pool.used_bytes()
    model.backend.sync()
    for phase, peak in peaks.items():
        print(f"{phase} peak live GPU pool {peak/2**20:.2f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--faces", action="store_true", help="Use the entire Kaggle training split")
    args = parser.parse_args()
    if min(args.batch_size, args.batches, args.epochs) < 1:
        parser.error("batch size, batches and epochs must be positive")
    rng = np.random.default_rng(123)
    n = args.batch_size * args.batches
    if args.faces:
        from data import load_age_dataset
        images, _, labels, _ = load_age_dataset()
    else:
        images = rng.random((n, 64, 64), dtype=np.float32)
        labels = rng.integers(6, 99, (n, 1)).astype(np.float32)
    devices = ("cpu", "gpu") if args.device == "both" else (args.device,)
    kind = "face" if args.faces else "synthetic"
    print(f"{len(images)} {kind} images, batch {args.batch_size}, {args.epochs} epochs")
    times = [benchmark(d, images, labels, args.batch_size, args.epochs) for d in devices]
    if len(times) == 2:
        print(f"CPU time / GPU time = {times[0]/times[1]:.2f}x")
