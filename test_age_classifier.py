import tempfile
import unittest
from pathlib import Path

import numpy as np

from age_classifier import AgeClassifier, age_memberships


class AgeTests(unittest.TestCase):
    def test_training_and_reload(self):
        model = AgeClassifier(AgeClassifier.AGE_FEATURES, 7, 4, 1, 0.001, device="cpu")
        images = np.random.default_rng(5).random((2, 64, 64))
        ages = np.array([[18], [42]])
        weights = model.conv_weights
        initial = weights.copy()
        epsilon = 1e-6
        weights[0, 1, 1] += epsilon
        plus = model.forward(images, ages)[0]
        weights[0, 1, 1] -= 2 * epsilon
        minus = model.forward(images, ages)[0]
        weights[:] = initial
        mse, mae = model.forward(images, ages)
        self.assertEqual(model.conv_z.shape, (2, 31, 31, 8))
        self.assertEqual(model.A3.shape, ages.shape)
        self.assertAlmostEqual(mse, np.mean((model.A3 - ages) ** 2))
        self.assertAlmostEqual(mae, np.mean(abs(model.A3 - ages)))
        model.backward(images, ages)
        gradient = (initial - weights) / model.lr
        self.assertTrue(np.any(gradient))
        self.assertAlmostEqual(gradient[0, 1, 1], (plus - minus) / (2 * epsilon), places=5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "age.npz"
            model.save(path)
            restored = AgeClassifier(AgeClassifier.AGE_FEATURES, 7, 4, 1, device="cpu")
            restored.load(path)
            np.testing.assert_allclose(restored.predict(images), model.predict(images))

    def test_overlap(self):
        groups = age_memberships([[18]])
        np.testing.assert_allclose(groups["teen"], [[2 / 3]])
        np.testing.assert_allclose(groups["young_adult"], [[1 / 3]])


if __name__ == "__main__":
    unittest.main()
