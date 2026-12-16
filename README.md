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

## Train, select and evaluate

Select the .venv kernel in Jupyter or VS Code. Install a kernel if needed with
`.\.venv\Scripts\python.exe -m pip install ipykernel`. Restart it after installation.

1. Run `main.ipynb` from the project root. The defaults are device `auto`,
   100 maximum epochs, batches of 32, learning rate 0.001 and random seed 42.
   Choose `cpu` for NumPy or `gpu` to require CUDA. Automatic mode probes CUDA
   and warns before falling back. Monitor the GPU with `nvidia-smi -l 1`.
2. Set a different `root` for each experiment if you need to retain old files.
   Each run replaces its own artifact filenames. The legacy
   `models/age_classifier.npz` stays untouched.
3. The notebook selects weights on validation data, then evaluates the selected
   checkpoint once on the independent test split. Use `evaluation.ipynb` to
   reproduce the report without retraining. Use the same root. It checks the
   split fingerprints before scoring. Keep test results out of tuning decisions.

### Data and reproducibility

Set `train_ratio=0.70`, `validation_ratio=0.15`, `test_ratio=0.15` and
`random_seed=42` in the settings cell. Ratios must be positive and sum to one.
The loader sorts files, reads the age prefix, resizes grayscale images and
divides by 255. These operations fit no dataset statistics. Duplicate model
inputs are detected by SHA-256. One copy is retained unless labels conflict,
in which case all copies are removed. Two seeded splits stratify by age range
when sample counts permit. Rounding and groups can shift counts slightly.
Counts, distributions and input/label fingerprints appear in the metadata.

No reliable subject IDs are supplied. Distinct photos of one person or near
duplicates can cross splits. For labeled identities supply `subjects` in sorted
file order to `load_splits` for group-aware splitting and supply those same
IDs on reload. The compatibility API `load_age_dataset` still provides the
original two-way split. Use `load_splits` for validation and benchmarks.

Use the same dataset version, environment, backend, precision, split and seed
for reproduction. The model initializer retains its original fixed seed 42.
CPU defaults to float64 and GPU to float32. Reduction order can affect results.
For a script or notebook the equivalent training API is

```python
from age_classifier import AgeClassifier
from data import load_splits
from training import train
from evaluation import load_best, evaluate
from visualization.regression import training_plots

training, validation, test, split = load_splits(seed=42)
model = AgeClassifier(7688, 32, 20, 1, 0.001, device="auto")
rows, meta = train(model, *training, validation=validation, epochs=100,
                   batch_size=32, seed=42, monitor="val_mae", patience=10,
                   min_delta=0.01, early_stopping=True, restore_best_weights=True,
                   output_dir=".", split_info=split, return_history=True)
training_plots(rows, meta)
selected, rows, meta = load_best(".", device="cpu")
metrics = evaluate(selected, test, rows, meta)
```

### Early stopping and artifacts

Every strict minimum of `val_mae`, `val_mse` or `val_rmse` saves
`models/best_model.npz`. MAE in years is the default. Patience resets when
the score beats the last reset reference by more than `min_delta` in the
monitored units. Small gains can accumulate. After 10 consecutive epochs
without such a gain the default run stops. Disabling early stopping still
tracks the minimum. Nonfinite metrics raise an error before selection.

- `models/last_model.npz` captures the final epoch before restoration.
  Set `restore_best_weights=False` to keep that state in memory.
  NPZ files use host arrays for CPU/GPU interchange. File replacements
  are atomic individually. Keep checkpoints and metadata from the same run.
- `models/training_metadata.json` records the split, device, configuration,
  selected epoch metrics, timing and stop reason.
- `results/training_history.csv` and `results/training_history.json` contain
  the completed run's one-based epochs, errors, learning rate, timing and wait.
  Omitting `output_dir` keeps training in memory. The original two-list return
  is available by leaving `return_history=False`.
- `plots/` contains training and validation MSE, MAE, RMSE and the signed
  validation-minus-training MAE gap. Training metrics average online batch
  errors before each SGD update. Validation uses frozen end-of-epoch weights
  in batches with independent caches. A growing gap alongside rising validation
  error and falling training error suggests overfitting. Check both curves for
  plateaus or oscillations. A small gap alone does not establish a good fit.
- `results/evaluation_metrics.json` stores test metrics, age groups and trend
  analysis. MAE and median absolute error are in years. Squared error gives
  large misses more weight. RMSE returns to years. R-squared compares with a
  constant test mean and is undefined for constant labels. Signed error is
  estimate minus actual. Positive means overestimation. Inclusive percentages
  within 1, 3, 5 and 10 years measure regression tolerance. Groups below 30
  samples get a descriptive caution flag. Missing groups have no estimates.
  The scatter plot, error histogram and group chart show bias and spread.
  Fuzzy memberships remain separate from these age bands.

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

A historical benchmark on the previous 80% training split with `--faces --epochs 3 --batch-size 32` processed 7,277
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
  from filenames. The folders
  cover 6-20, 25-30, 42-48 and 60-98. The split cannot measure performance
  in the gaps. The adjustable teen and young adult memberships cover only
  part of the age range.

## License

MIT. See [LICENSE](LICENSE).
