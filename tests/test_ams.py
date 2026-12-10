"""Regression checks for finite-sample support, lag choices and study compatibility."""
from pathlib import Path
import sys
import unittest

import numpy as np

from src.ams import band_lag_grid, compute_ams_band, compute_ams_matrix_epoch, compute_ams_profile, encode_ordinal_d3


class AMSChecks(unittest.TestCase):
    def test_band_limits(self):
        np.testing.assert_array_equal(band_lag_grid(250, 10), [2, 3, 4, 5, 6])
        np.testing.assert_array_equal(band_lag_grid(160, 10), [1, 2, 3, 4])
        np.testing.assert_array_equal(band_lag_grid(300, 8), np.arange(2, 10))
        np.testing.assert_array_equal(band_lag_grid(100, 25), [1])
        with self.assertRaises(ValueError):
            band_lag_grid(100, 40)

    def test_shared_support_with_ties(self):
        motifs = np.array([[0, -1, 1, 0, 7], [0, 1, -1, 7, 0]])
        # Only the last comparison has four valid motifs, and it matches both ways.
        np.testing.assert_equal(compute_ams_matrix_epoch(motifs, 1), [[0., 0.], [0., 0.]])
        missing = compute_ams_matrix_epoch(motifs[:, :3], 1)
        np.testing.assert_equal(missing, [[0., np.nan], [np.nan, 0.]])
        np.testing.assert_equal(compute_ams_matrix_epoch(motifs, 0), np.zeros((2, 2)))

    def test_invalid_samples_and_lags(self):
        motifs = encode_ordinal_d3([[0., 1., 2., np.nan, 5.], [1., 1., 2., np.inf, 3.]])
        np.testing.assert_equal(motifs[0], [[7, -1, -1], [-1, -1, -1]])
        data = np.arange(40.).reshape(2, 2, 10)
        for lags in ([1.5], [], [0], [1, 1], [8]):
            with self.subTest(lags=lags), self.assertRaises(ValueError):
                compute_ams_band(data, 160, 10, lags=lags)

    def test_matches_reference_on_continuous_data(self):
        reference_dir = Path(__file__).resolve().parents[1] / "study" / "rosario" / "code"
        sys.path.insert(0, str(reference_dir))
        try:
            from benchmark_v2 import pair_ordinal_metrics
        finally:
            sys.path.remove(str(reference_dir))
        data = np.random.default_rng(791).normal(size=(7, 3, 181))
        lags = np.arange(1, 7)
        quadratic, signed, _ = compute_ams_band(data, 250, 10, lags=lags)
        for i, j in zip(*np.triu_indices(3, 1)):
            ref_quad, ref_signed, _, _ = pair_ordinal_metrics(data[:, [i, j]], 250, 10, lags=lags)
            self.assertAlmostEqual(quadratic[i, j], ref_quad, places=15)
            self.assertAlmostEqual(signed[i, j], ref_signed, places=15)
        np.testing.assert_allclose(quadratic, quadratic.T)
        np.testing.assert_allclose(signed, -signed.T)
        q_profile, a_profile, grid = compute_ams_profile(data, 250, 10, lags=lags)
        np.testing.assert_equal(grid, lags)
        np.testing.assert_array_equal(q_profile.mean(axis=0), quadratic)
        np.testing.assert_array_equal(a_profile.mean(axis=0), signed)


if __name__ == "__main__":
    unittest.main()
