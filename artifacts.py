"""Atomic single-file writes in the destination directory."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else dict(encoding="utf-8", newline="")
    with NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                            delete=False, **options) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            tmp.replace(path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as f:
        json.dump(obj, f, allow_nan=False, indent=2)
