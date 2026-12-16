import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core.backend import Backend, host
from data.ages import split_faces
from evaluation import age_groups, evaluate, load_best, regression_metrics
from test_backend import cnn, sample
from training import EarlyStopping, train, validate
from visualization.regression import training_plots


class PipelineTests(unittest.TestCase):
    def test_split(self):
        x = np.arange(121)
        x[-1] = x[0]
        y = ((x % 3) * 20)[:, None]
        parts = split_faces(x, y)
        self.assertEqual(parts[-1]["sizes"], dict(train=84, validation=18, test=18))
        self.assertEqual(parts[-1]["removed"], 1)
        self.assertEqual(parts[-1], split_faces(x, y)[-1])
        self.assertNotEqual(parts[-1], split_faces(x, y, seed=1)[-1])
        self.assertEqual(len(set(x[np.concatenate(parts[:3])])), 120)
        subjects = x // 2
        grouped = split_faces(x, y, subjects=subjects)
        sets = [set(subjects[idx]) for idx in grouped[:3]]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        with self.assertRaises(ValueError):
            split_faces(x, y, train_ratio=.9)

    def test_delta_and_patience(self):
        stop = EarlyStopping(patience=2, min_delta=.5)
        for epoch, value in enumerate([6, 5.6, 5.4, 5.3, 5.2], 1):
            self.assertEqual(stop.update(value, epoch), (True, epoch == 5))
        self.assertEqual(stop.best_epoch, 5)
        self.assertEqual(stop.wait, 2)
        self.assertFalse(EarlyStopping(1, enabled=False).update(3, 1)[1])
        for value in [np.nan, np.inf, -np.inf]:
            with self.assertRaises(FloatingPointError):
                stop.update(value, 6)
            self.assertEqual(stop.best_epoch, 5)

    def test_validation(self):
        x, y = sample()
        m = cnn("cpu")
        m.forward(x, y)
        expected = regression_metrics(y, m.A3)
        params = {k: getattr(m, k).copy() for k in m.parameters}
        caches = {k: getattr(m, k) for k in ("A3", "features", "conv_z", "columns")}
        with patch.object(m, "backward", side_effect=AssertionError):
            result = validate(m, x, y, 3)
        for key in result:
            np.testing.assert_allclose(result[key], expected[key], rtol=1e-6)
        for key, value in params.items():
            np.testing.assert_array_equal(getattr(m, key), value)
        for key, value in caches.items():
            self.assertIs(getattr(m, key), value)
        with self.assertRaises(FloatingPointError):
            validate(m, x, np.full_like(y, np.nan))

    def test_metrics(self):
        y, p = [10, 20, 30, 40], [9, 23, 35, 29]
        scores = regression_metrics(y, p)
        self.assertEqual(scores["mae"], 5)
        self.assertEqual(scores["mse"], 39)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(39))
        self.assertEqual(scores["median_absolute_error"], 4)
        self.assertEqual(scores["mean_signed_error"], -1)
        self.assertAlmostEqual(scores["r2"], 1-39/125)
        self.assertEqual([scores[f"within_{i}_pct"] for i in (1, 3, 5, 10)], [25, 50, 75, 75])
        groups = age_groups(y, p)
        self.assertEqual(groups["20-29"]["mean_signed_error"], 3)
        self.assertEqual(groups["70+"], dict(count=0, support="missing"))
        self.assertIsNone(regression_metrics([1], [2])["r2"])

    def test_restore_and_artifacts(self):
        x, y = sample()
        m = cnn("cpu")
        vals = [dict(mae=v, mse=v*v, rmse=v) for v in (4, 3.999, 5, 6)]
        with TemporaryDirectory() as tmp, patch("training.validate", side_effect=vals):
            root = Path(tmp)
            rows, meta = train(m, x, y, validation=(x, y), epochs=5, patience=2, output_dir=root,
                               return_history=True, progress=False)
            self.assertEqual(meta["best_epoch"], 2)
            self.assertTrue(meta["stopped_early"])
            self.assertEqual(len(rows), 3)
            with (root/"results/training_history.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
            best, saved, info = load_best(root, "cpu")
            self.assertEqual(saved, rows)
            self.assertEqual(info, meta)
            np.testing.assert_array_equal(m.predict(x), best.predict(x))
            last = cnn("cpu")
            last.load(root/"models/last_model.npz")
            self.assertFalse(np.array_equal(last.W3, m.W3))
            training_plots(rows, meta, root/"plots")
            evaluate(best, (x, y), rows, meta, root)
            self.assertEqual(len(list((root/"plots").glob("*.png"))), 7)
            self.assertEqual(json.loads((root/"results/evaluation_metrics.json").read_text())["count"], 5)
            path = root/"models/best_model.npz"
            before = path.read_bytes()
            with patch("numpy.savez_compressed", side_effect=OSError), self.assertRaises(OSError):
                m.save(path)
            self.assertEqual(before, path.read_bytes())

    def test_disabled(self):
        x, y = sample()
        rows, meta = train(cnn("cpu"), x, y, epochs=3, validation=(x, y), early_stopping=False,
                           patience=1, min_delta=1000, monitor="val_rmse", return_history=True, progress=False)
        self.assertEqual(len(rows), 3)
        self.assertFalse(meta["stopped_early"])

    def test_gpu_selection(self):
        try:
            Backend("gpu")
        except RuntimeError as exc:
            self.skipTest(str(exc))
        x, y = sample()
        histories = []
        for device in ("cpu", "gpu"):
            with TemporaryDirectory() as tmp:
                model = cnn(device)
                rows, meta = train(model, x, y, validation=(x, y), batch_size=3, epochs=5,
                                   patience=2, min_delta=1000, output_dir=tmp, return_history=True, progress=False)
                self.assertTrue(meta["stopped_early"])
                other, _, _ = load_best(tmp, "cpu" if device == "gpu" else "gpu")
                np.testing.assert_allclose(model.predict(x), other.predict(x), atol=2e-5)
                histories.append([[r[k] for k in ("train_mae", "val_mae", "val_mse", "val_rmse")] for r in rows])
        np.testing.assert_allclose(*histories, rtol=1e-5)
