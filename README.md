# AgeClassifier

AgeClassifier estimates age in years from grayscale faces. The CNN, gradients,
SGD and fuzzy membership rules are written by hand. NumPy runs them on CPU and
optional CuPy runs the same equations on NVIDIA GPUs.

A 64 x 64 image passes through eight valid 3 x 3 filters at stride 2, ReLU,
flattening (31 x 31 x 8), two sigmoid layers (32 and 20 units) and a linear
output. Stride performs the downsampling. There is no pooling layer.
The convolution and its filter gradient use the same sliding windows flattened
into rows of nine values, so both contractions can use matrix multiplication.

## Windows setup

Run PowerShell from the project root. Use an existing 64-bit Python 3.12
environment or create one with `py -3.12 -m venv .venv`.

For CPU only, run

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For GPU, use this installation instead. It includes the CPU packages.

```powershell
nvidia-smi
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import cupy; cupy.show_config()"
.\.venv\Scripts\python.exe benchmark.py --device gpu
```

The GPU configuration requires a CUDA 13.1 compatible NVIDIA driver and GPU.
Tested on Windows 11, Python 3.12.10, RTX 5060 Laptop (8151 MiB, compute
capability 12.0), driver 591.84 and NumPy 2.5.4. The CUDA field in
`nvidia-smi` reports driver capability. Check `Get-Command nvcc` and
`$env:CUDA_PATH` for a separate Toolkit. This setup uses the
[CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)
wheel option, with CuPy 14.2.0 and the CUDA Toolkit 13.1.2.0 metapackage
supplying runtime libraries through pip. On the tested machine CuPy reported
a 13.2 build, local CUDA runtime 13.1 and NVRTC 13.1. No system nvcc was needed.

## Train and evaluate

Select the project's .venv kernel in Jupyter or VS Code. For an environment
without a notebook kernel, run `.\.venv\Scripts\python.exe -m pip install ipykernel`.
Restart the kernel after installing dependencies.

1. Open `main.ipynb`. Set `device`, `batch_size` and `epochs` in the settings
   cell. Defaults are `"auto"`, 32 and 30. Run all cells. The last cell writes
   `models/age_classifier.npz`, replacing any previous checkpoint at that path.
2. Run `evaluation.ipynb` to reload the weights, calculate test metrics and
   show an example. Set `device="cpu"` in its constructor for CPU inference.
3. To monitor GPU activity during training run `nvidia-smi -l 1` in another
   PowerShell window. Short kernels may finish between samples. Check the
   selected backend printed by the notebook and use the GPU tests below.

The equivalent training API is

```python
from age_classifier import AgeClassifier, age_memberships
from data import load_age_dataset
from training import train

X_train, X_test, y_train, y_test = load_age_dataset()
model = AgeClassifier(AgeClassifier.AGE_FEATURES, 32, 20, 1, 0.001, device="auto")
losses, mae = train(model, X_train, y_train, epochs=30, batch_size=32)
model.save()
estimate = model.predict(X_test[:1], on_device=True)
print(estimate.item(), {k: v.item() for k, v in age_memberships(estimate).items()})
```

- `auto` probes a kernel and matrix multiplication, warns and falls back to CPU
  on initialization failure. `gpu` raises on failure. `cpu` uses NumPy directly.
- CPU defaults to float64 for compatibility and GPU to float32. Pass
  `dtype="float32"` or `dtype="float64"` to match precision across devices.
  The same seeded NumPy initializer supplies both backends.
- Preprocessing and shuffling stay on CPU. Only the current batch moves to
  GPU. Parameters, forward caches and gradients stay on the chosen device.
  Call `backward` directly after `forward` on the same batch.
  Age predictions return NumPy arrays by default. Use `on_device=True`
  for GPU fuzzy calculations and `batch_size` to bound inference memory.
- The NPZ format stores host arrays. Instantiate the same architecture and
  call `model.load()` on either device. Loading casts to the selected precision.
  Existing checkpoints with numeric or string metadata retain those fields.
- Regression reports mean squared error and mean absolute error in years.
  The multiclass path reports cross-entropy and accuracy. To track validation,
  pass `validation=(X_val, y_val)` from a separate training split to `train`.
  The notebook reserves test data for final evaluation.

## Tests and benchmarks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe benchmark.py --device cpu
.\.venv\Scripts\python.exe benchmark.py --epochs 3 --batches 32 --batch-size 32
.\.venv\Scripts\python.exe benchmark.py --faces --epochs 3 --batch-size 32
```

GPU comparison tests skip if CUDA is unavailable. The default benchmark
requires both devices. It uses seeded synthetic images, or the full training
split with `--faces` (ignores `--batches`). It warms both backends and times
20 individually synchronized forward and backward passes. It then resets
weights and measures end-to-end SGD with identical float32 inputs, initialization,
shuffling and batch sizes. Total time includes transfers and updates, excludes
data loading, startup, warm-up, logging and serialization, and ends after stream
synchronization. Speedup is CPU time divided by GPU time. An extra untimed
epoch records peak live allocations in CuPy's default pool. This excludes driver,
library and other applications' memory. Device-wide VRAM figures are snapshots.

### Measured results on the RTX 5060 Laptop

One warmed run with `--faces --epochs 3 --batch-size 32` processed 7,277
training images per epoch. Results vary with laptop power and system load.

| Metric | NumPy CPU | CuPy GPU |
| --- | ---: | ---: |
| Forward probe (ms) | 2.983 | 1.259 |
| Backward probe (ms) | 4.225 | 1.757 |
| Average batch (ms) | 5.633 | 4.296 |
| Average epoch (s) | 1.2844 | 0.9794 |
| Images per second | 5,666 | 7,430 |
| Total (s) | 3.8532 | 2.9381 |

The measured speedup was 1.31x. Live CuPy allocations peaked at 5.44 MiB
during forward propagation and 7.45 MiB during backpropagation. After the
timed GPU run the device reported 1,193 MiB used and 6,957 MiB free.

## Troubleshooting and limitations

- For DLL, NVRTC, missing header or insufficient driver errors, inspect
  `cupy.show_config()`, update the NVIDIA driver and reinstall the GPU requirements
  in the same environment as the notebook. Install only one CuPy distribution.
  On incompatible hardware select CPU.
- For GPU memory errors, lower the training and prediction batch sizes,
  close other GPU workloads or restart the kernel. CuPy reuses freed blocks.
  Reserved memory can exceed live memory. To release unused blocks between
  workloads call `model.xp.get_default_memory_pool().free_all_blocks()` on GPU.
- First-use kernel compilation and transfers can make small jobs slower.
  Precision and reduction order can cause differences over many updates.
- The [Kaggle dataset](https://www.kaggle.com/datasets/rashikrahmanpritom/age-recognition-dataset)
  downloads on first use. The loader normalizes pixels to [0, 1], extracts ages
  from filenames and reserves 20% of images stratified by folder. The folders
  cover 6-20, 25-30, 42-48 and 60-98. The split cannot measure performance
  in the gaps. The adjustable teen and young adult memberships cover only
  part of the age range.

## License

MIT. See [LICENSE](LICENSE).
