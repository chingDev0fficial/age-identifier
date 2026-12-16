from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def _read_faces(path):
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
    return faces, ages, files


def load_age_dataset(path=None, *, test_size=0.2, seed=42):
    """Original two-way loader for existing callers and benchmarks."""
    faces, ages, files = _read_faces(path)
    return train_test_split(
        faces, ages, test_size=test_size, random_state=seed,
        stratify=[file.parent.name for file in files],
    )



BINS = [0, 13, 20, 30, 40, 50, 60, 70]
GROUPS = ["0-12", "13-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]


def age_bins(ages):
    return np.digitize(np.asarray(ages).ravel(), BINS[1:])


def split_faces(images, ages, *, train_ratio=0.70, validation_ratio=0.15,
                test_ratio=0.15, seed=42, subjects=None):
    """Return train, validation and test index arrays plus reproducibility metadata."""
    ratios = np.array([train_ratio, validation_ratio, test_ratio])
    if not np.isclose(ratios.sum(), 1, rtol=0, atol=1e-9) or np.any(ratios <= 0):
        raise ValueError("Three positive split ratios must sum to one")
    if len(images) != len(ages) or (subjects is not None and len(subjects) != len(ages)):
        raise ValueError("Each image needs a label and, if supplied, a subject ID")
    # Compare the actual model inputs. Keep one copy, dropping conflicting labels.
    unique, conflicts = {}, set()
    for i, image in enumerate(images):
        key = sha256(np.ascontiguousarray(image)).digest()
        first = unique.setdefault(key, i)
        if not np.array_equal(ages[i], ages[first]):
            conflicts.add(key)
    ids = np.array([idx for key, idx in unique.items() if key not in conflicts], dtype=int)
    if len(ids) < 3:
        raise ValueError("Too few unique images for three splits")
    bins = age_bins(ages)

    def separate(indices, fraction):
        labels = bins[indices]
        if subjects is None:
            counts = np.bincount(labels)
            size = int(np.ceil(len(indices) * fraction))
            stratify = labels if (counts[counts > 0].min() >= 2 and
                                   min(size, len(indices)-size) >= np.count_nonzero(counts)) else None
            return train_test_split(indices, test_size=fraction, random_state=seed, stratify=stratify)
        groups = np.asarray(subjects)[indices]
        splitter = GroupShuffleSplit(64, test_size=fraction, random_state=seed)
        target = np.bincount(labels, minlength=len(GROUPS)) * fraction

        def distance(pair):
            actual = np.bincount(labels[pair[1]], minlength=len(GROUPS))
            return abs(actual - target).sum()

        a, b = min(splitter.split(indices, groups=groups), key=distance)
        return indices[a], indices[b]

    remaining, test = separate(ids, test_ratio)
    train, val = separate(remaining, validation_ratio / (train_ratio + validation_ratio))
    parts = dict(train=train, validation=val, test=test)
    info = dict(train_ratio=train_ratio, validation_ratio=validation_ratio, test_ratio=test_ratio,
                seed=seed, subject_grouping=subjects is not None, removed=len(images)-len(ids),
                conflicting_groups=len(conflicts), sizes={}, distribution={}, fingerprints={})
    hashes = {idx: key for key, idx in unique.items()}
    for name, subset in parts.items():
        info["sizes"][name] = len(subset)
        counts = np.bincount(bins[subset], minlength=len(GROUPS))
        info["distribution"][name] = dict(zip(GROUPS, counts.tolist()))
        digest = sha256()
        for i in subset:
            digest.update(hashes[i])
            digest.update(np.asarray(ages[i], dtype=np.float32).tobytes())
        info["fingerprints"][name] = digest.hexdigest()
    return train, val, test, info


def load_splits(path=None, **options):
    """Load normalized face/age pairs and describe each independent partition."""
    x, y, _ = _read_faces(path)
    train, val, test, info = split_faces(x, y, **options)
    print("Removed duplicate or conflicting images", info["removed"])
    for name, count in info["sizes"].items():
        print(name, count, info["distribution"][name])
    return (x[train], y[train]), (x[val], y[val]), (x[test], y[test]), info
