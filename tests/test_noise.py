import unittest
import numpy as np
from Environment.noise import AR1Noise, compute_burn_in


class TestAR1Noise(unittest.TestCase):
    def test_compute_burn_in(self):
        self.assertEqual(compute_burn_in(0.0), 0)
        self.assertEqual(compute_burn_in(0.8), 62)
        self.assertEqual(compute_burn_in(0.95), 270)
        with self.assertRaises(ValueError):
            compute_burn_in(1.0)

    def test_stationarity_and_variance(self):
        """Check that mean is ~0 and variance is ~1 across all innovation types."""
        for dist in ["gaussian", "uniform", "student_t"]:
            rng = np.random.default_rng(42)
            noise = AR1Noise(rho=0.7, innovation=dist, rng=rng)
            
            samples = np.array([noise.step() for _ in range(50_000)])
            self.assertAlmostEqual(np.mean(samples), 0.0, delta=0.05)
            self.assertAlmostEqual(np.var(samples), 1.0, delta=0.08)

    def test_autocorrelation(self):
        """Check that lag-1 sample autocorrelation matches rho."""
        target_rho = 0.6
        rng = np.random.default_rng(42)
        noise = AR1Noise(rho=target_rho, rng=rng)

        samples = np.array([noise.step() for _ in range(50_000)])
        lag1_corr = np.corrcoef(samples[:-1], samples[1:])[0, 1]
        self.assertAlmostEqual(lag1_corr, target_rho, delta=0.02)

    def test_reproducibility(self):
        """Same seed should produce identical trajectories."""
        n1 = AR1Noise(rho=0.5)
        n1.reset(seed=123)
        seq1 = [n1.step() for _ in range(10)]

        n2 = AR1Noise(rho=0.5)
        n2.reset(seed=123)
        seq2 = [n2.step() for _ in range(10)]

        np.testing.assert_array_almost_equal(seq1, seq2)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            AR1Noise(rho=1.0)
        with self.assertRaises(ValueError):
            AR1Noise(rho=-1.0)
        with self.assertRaises(ValueError):
            AR1Noise(innovation="exponential")


if __name__ == "__main__":
    unittest.main()