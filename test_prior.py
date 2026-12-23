import unittest

import numpy as np

from rinko import prior


class TestPrior(unittest.TestCase):
    def test_kernels(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        k = prior.kernels(x, x)
        self.assertEqual(k.shape, (8, 3, 3))
        np.testing.assert_allclose(k[:, 1, 1], [1, 4, 8, 1, 1, 1, 1, 1])
        t = np.sqrt(3.0)
        np.testing.assert_allclose(
            k[:, 0, 1],
            [
                0,
                1,
                1,
                np.exp(-2),
                np.exp(-0.5),
                np.exp(-0.125),
                (1 + t) * np.exp(-t),
                np.exp(-1),
            ],
        )
        self.assertTrue((np.linalg.eigvalsh(k) > -1e-10).all())
        np.testing.assert_allclose(prior.kernels(x[:2], x), k[:, :2])

    def test_invariance(self):
        x = np.random.default_rng(413).normal(size=(12, 4))
        y = x[:, 0] ** 2 + x[:, 1]
        w = prior.weights(x, y)
        self.assertEqual(w.shape, (8,))
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertTrue((w >= 0.0).all())
        np.testing.assert_allclose(
            prior.weights(x[::-1, ::-1] * 3.0 + 1.0, 5.0 - 2 * y[::-1]), w, atol=1e-6
        )
        self.assertGreater(np.linalg.norm(w - prior.weights(x, x[:, 0])), 0.1)

    def test_analytic_loo(self):
        x = np.linspace(-1, 1, 12)[:, None]
        y = np.sin(x[:, 0])
        xn, yn, *_ = prior._normalize(x[None], y[None])
        _, k, _, _, loss = prior._evidence(xn, yn)
        squared = []
        for i in range(len(x)):
            mask = np.arange(len(x)) != i
            alpha = np.linalg.solve(
                k[0][:, mask][:, :, mask] + prior.RIDGE * np.eye(mask.sum()),
                yn[0, mask, None],
            )
            squared.append(
                ((k[0, :, i][:, mask, None] * alpha).sum((1, 2)) - yn[0, i]) ** 2
            )
        np.testing.assert_allclose(loss[0], np.mean(squared, axis=0), atol=1e-9)

    def test_fallback_and_bad_data(self):
        np.testing.assert_allclose(
            prior.weights([1, 2, 3], [1, 1, 1]), np.full(8, 1 / 8)
        )
        np.testing.assert_allclose(
            prior.weights([1, 1, 1], [1, 2, 3]), np.full(8, 1 / 8)
        )
        with self.assertRaises(ValueError):
            prior.weights([1, 2], [1, np.nan])
        with self.assertRaises(ValueError):
            prior.kernels(np.ones((2, 3)), np.ones((3, 2)))
