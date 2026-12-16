import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from age_classifier import AgeClassifier, age_memberships
from core.backend import Backend, host
from training import train


def cnn(device):
    return AgeClassifier(7688, 32, 20, 1, 0.001, device=device, dtype=np.float32)


def sample():
    x = np.random.default_rng(1).random((5, 64, 64), dtype=np.float32)
    return x, np.array([[7], [18], [26], [40], [55]], dtype=np.float32)


class BackendTests(unittest.TestCase):
    @patch("core.backend._probe", side_effect=RuntimeError("missing driver"))
    def test_modes(self, probe):
        self.assertIs(Backend("cpu").xp, np)
        probe.assert_not_called()
        with self.assertWarnsRegex(RuntimeWarning, "missing driver"):
            self.assertIs(Backend().xp, np)
        with self.assertRaisesRegex(RuntimeError, "missing driver"):
            Backend("gpu")
        with self.assertRaises(ValueError):
            Backend("cuda")

    def test_original_equations(self):
        x, y = sample()
        m = AgeClassifier(7688, 32, 20, 1, 0.001, device="cpu")
        mse, mae = m.forward(x, y)
        windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
        patches = windows[:, ::2, ::2]
        z = np.einsum("bhwij,fij->bhwf", patches, m.conv_weights) + m.conv_bias
        np.testing.assert_allclose(m.conv_z, z, atol=1e-12)
        self.assertAlmostEqual(mse, ((m.A3 - y)**2).mean())
        self.assertAlmostEqual(mae, abs(m.A3 - y).mean())
        g = m.gradients(y)
        delta = 2 * (m.A3 - y) / len(y)
        dz2 = (delta @ m.W3.T) * m.A2 * (1 - m.A2)
        dz1 = (dz2 @ m.W2.T) * m.A1 * (1 - m.A1)
        dz = (dz1 @ m.W1.T).reshape(z.shape) * (z > 0)
        np.testing.assert_allclose(g["conv_weights"], np.einsum("bhwij,bhwf->fij", patches, dz))
        for name in m.parameters:
            p = getattr(m, name)
            i = np.unravel_index(np.argmax(abs(g[name])), p.shape)
            prev = p[i]
            h = 1e-6
            p[i] = prev + h
            plus = m.forward(x, y)[0]
            p[i] = prev - h
            minus = m.forward(x, y)[0]
            p[i] = prev
            self.assertAlmostEqual(g[name][i], (plus-minus)/(2*h), delta=1e-5, msg=name)

    def test_multiclass(self):
        m = AgeClassifier(4, 5, 4, 3, device="cpu")
        x = np.eye(4)
        y = np.array([1, 0, 2, 0])
        loss, acc, pred, confidence = m.predict(x, y)
        self.assertAlmostEqual(loss, -np.log(m.A3[np.arange(4), y]).mean())
        self.assertEqual(acc, (pred == y).mean())
        np.testing.assert_allclose(confidence, m.A3.max(axis=1)*100)
        m.backward(x, y)

    def test_batched_training(self):
        m = cnn("cpu")
        x, y = sample()
        history = train(m, x, y, epochs=2, batch_size=3, validation=(x, y))
        self.assertTrue(np.isfinite(history).all())
        np.testing.assert_allclose(m.predict(x), m.predict(x, batch_size=2), atol=1e-5)
        with self.assertRaises(ValueError):
            m.forward(x, y.ravel())


class GPUComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.cp = Backend("gpu").xp
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc))

    def test_forward_gradients_sgd(self):
        self.assertIs(Backend().xp, self.cp)
        cpu, gpu = cnn("cpu"), cnn("gpu")
        x, y = sample()
        for name in cpu.parameters:
            np.testing.assert_array_equal(getattr(cpu, name), host(getattr(gpu, name)))
        a = cpu.forward(x, y)
        b = gpu.forward(x, y)
        for value in (gpu.conv_z, gpu.A3, *b):
            self.assertIsInstance(value, self.cp.ndarray)
        np.testing.assert_allclose(a, [host(v) for v in b], rtol=1e-5)
        np.testing.assert_allclose(cpu.conv_z, host(gpu.conv_z), atol=2e-6)
        np.testing.assert_allclose(cpu.A3, host(gpu.A3), atol=2e-6)
        gc, gg = cpu.gradients(y), gpu.gradients(y)
        expected = {k: getattr(cpu, k) - cpu.lr * gc[k] for k in gc}
        cpu.backward(x, y)
        gpu.backward(x, y)
        for k in cpu.parameters:
            self.assertIsInstance(gg[k], self.cp.ndarray)
            np.testing.assert_allclose(gc[k], host(gg[k]), rtol=2e-4, atol=2e-5, err_msg=k)
            np.testing.assert_array_equal(getattr(cpu, k), expected[k])
            np.testing.assert_allclose(host(getattr(gpu, k)), expected[k], atol=1e-6)

    def test_fuzzy_and_checkpoint(self):
        a = np.array([12, 13, 17, 18, 19, 20, 29, 35, 40])
        groups = age_memberships(self.cp.asarray(a))
        for k, v in age_memberships(a).items():
            self.assertIsInstance(groups[k], self.cp.ndarray)
            np.testing.assert_allclose(v, host(groups[k]))
        x, y = sample()
        cpu, gpu = cnn("cpu"), cnn("gpu")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            cpu.metadata["version"] = 1
            cpu.save(path)
            gpu.load(path)
            np.testing.assert_allclose(cpu.predict(x), gpu.predict(x), atol=2e-6)
            history = train(gpu, x, y, epochs=2, batch_size=3)
            self.assertTrue(np.isfinite(history).all())
            gpu.save(path)
            cpu.load(path)
            self.assertEqual(cpu.metadata["version"], 1)
            for k in cpu.parameters:
                np.testing.assert_array_equal(getattr(cpu, k), host(getattr(gpu, k)))
            np.testing.assert_allclose(cpu.predict(x), gpu.predict(x), atol=2e-6)

    def test_multiclass_gpu(self):
        x, y = np.eye(4), np.arange(4) % 3
        cpu, gpu = [AgeClassifier(4, 5, 4, 3, device=d) for d in ("cpu", "gpu")]
        for a, b in zip(cpu.predict(x, y), gpu.predict(x, y)):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        gpu.backward(x, y)

    def test_memory_and_oom_message(self):
        gpu = cnn("gpu")
        x, y = sample()
        pool = self.cp.get_default_memory_pool()
        sizes = []
        for _ in range(6):
            gpu.forward(x, y)
            gpu.backward(x, y)
            gpu.backend.sync()
            sizes.append(pool.used_bytes())
        self.assertEqual(sizes[-1], sizes[1])
        error = self.cp.cuda.memory.OutOfMemoryError(1024, 0)
        with patch.object(gpu, "_outputs", side_effect=error):
            with self.assertRaisesRegex(MemoryError, "batch_size"):
                gpu.predict(x)

    def test_legacy_float64_checkpoint(self):
        cpu = AgeClassifier(7688, 32, 20, 1, device="cpu")
        gpu = cnn("gpu")
        x, _ = sample()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.npz"
            np.savez(path, **{k: getattr(cpu, k) for k in cpu.parameters})
            gpu.load(path)
            np.testing.assert_allclose(gpu.predict(x), cpu.predict(x), atol=1e-5)
            self.assertIsInstance(gpu.predict(x, on_device=True), self.cp.ndarray)
