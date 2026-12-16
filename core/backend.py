"""Lazy CUDA selection and explicit array transfer boundaries."""
from functools import wraps
import warnings

import numpy as np


def array_module(value):
    if hasattr(value, "__cuda_array_interface__"):
        import cupy
        return cupy
    return np


def host(value):
    return value.get() if array_module(value) is not np else value


def _probe():
    import cupy as cp

    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA device detected")
    # Exercise NVRTC, runtime and cuBLAS before committing to CUDA.
    a = cp.ones((4, 4), dtype=cp.float32)
    if (cp.maximum(a, 0) @ a)[0, 0].item() != 4:
        raise RuntimeError("CUDA matrix multiplication failed")
    return cp


def memory_guard(method):
    @wraps(method)
    def checked(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            if self.xp is not np and (
                isinstance(exc, self.xp.cuda.memory.OutOfMemoryError)
                or "out of memory" in str(exc).lower()
                or "ALLOC_FAILED" in str(exc)
            ):
                raise MemoryError(
                    "GPU out of memory. Reduce batch_size, close other GPU tasks "
                    "or restart with device='cpu'."
                ) from exc
            raise
    return checked


class Backend:
    def __init__(self, device: str = "auto"):
        if device not in ("auto", "cpu", "gpu"):
            raise ValueError("device must be auto, cpu or gpu")
        self.xp = np
        self.name = "NumPy CPU"
        if device != "cpu":
            try:
                cp = _probe()
                props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
                self.name = "CuPy GPU " + props["name"].decode()
                self.xp = cp
            except Exception as exc:
                message = f"CUDA initialization failed ({exc}). Check requirements-gpu.txt and NVIDIA driver."
                if device == "gpu":
                    raise RuntimeError(message) from exc
                warnings.warn(message + " Using NumPy CPU.", RuntimeWarning, stacklevel=2)

    @memory_guard
    def array(self, value, dtype=None):
        if self.xp is np:
            return np.asarray(host(value), dtype=dtype)
        return self.xp.asarray(value, dtype=dtype)

    def sync(self):
        if self.xp is not np:
            self.xp.cuda.get_current_stream().synchronize()

    def memory(self) -> str:
        if self.xp is np:
            return ""
        free, total = self.xp.cuda.runtime.memGetInfo()
        pool = self.xp.get_default_memory_pool()
        return (f"VRAM MiB used {(total-free)>>20}, free {free>>20}, "
                f"pool live {pool.used_bytes()>>20}, reserved {pool.total_bytes()>>20}")
