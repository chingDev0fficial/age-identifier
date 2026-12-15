from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split


def load_age_dataset(path=None, *, test_size=0.2, seed=42):
    """Return X_train, X_test, y_train, y_test with grayscale faces and ages in years."""
    if path is None:
        import kagglehub

        path = kagglehub.dataset_download("rashikrahmanpritom/age-recognition-dataset")

    root = Path(path) / "Dataset"
    files = sorted(root.glob("*/*.jpg"))
    if not files:
        raise FileNotFoundError(f"No age-labeled images found under {root}")

    faces = np.empty((len(files), 64, 64), dtype=np.float32)
    ages = np.empty((len(files), 1), dtype=np.float32)
    for i, file in enumerate(files):
        # The first field is the individual age. The directory is a coarse range.
        age = int(file.name.split("_", 1)[0])
        low, high = map(int, file.parent.name.split("-"))
        if not low <= age <= high:
            raise ValueError(f"Age outside folder range in {file}")
        ages[i, 0] = age
        with Image.open(file) as image:
            faces[i] = image.convert("L").resize((64, 64), Image.Resampling.LANCZOS)

    faces /= 255.0
    return train_test_split(
        faces, ages, test_size=test_size, random_state=seed,
        stratify=[file.parent.name for file in files],
    )
