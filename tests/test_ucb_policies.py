import unittest

import numpy as np

from Policies.batched_ucb import BatchedUCB
from Policies.standard_ucb import StandardUCB


class TestBatchedUCB(unittest.TestCase):
    def test_initialization_selects_each_arm_once(self):
        policy = BatchedUCB(k=3, batch_length=2, phi_norm=0.5)

        selected = []
        for _ in range(3):
            arm = policy.select_arm()
            selected.append(arm)
            for _ in range(2):
                policy.update(arm, float(arm))

        self.assertEqual(selected, [0, 1, 2])
        np.testing.assert_array_equal(policy.batch_counts, [1, 1, 1])
        np.testing.assert_allclose(policy.batch_values, [0.0, 1.0, 2.0])

    def test_commitment_and_batch_mean_update(self):
        policy = BatchedUCB(k=2, batch_length=3, phi_norm=0.0)
        arm = policy.select_arm()

        policy.update(arm, 0.0)
        policy.update(arm, 1.0)
        self.assertEqual(policy.select_arm(), arm)
        self.assertEqual(policy.batch_counts[arm], 0)
        self.assertEqual(policy.batch_values[arm], 0.0)

        policy.update(arm, 0.5)
        self.assertEqual(policy.steps_in_current_batch, 0)
        self.assertEqual(policy.batch_counts[arm], 1)
        self.assertAlmostEqual(policy.batch_values[arm], 0.5)

    def test_ucb_prefers_larger_observed_batch_value(self):
        policy = BatchedUCB(k=2, batch_length=1, phi_norm=0.0)
        for arm, reward in [(0, 0.0), (1, 1.0)]:
            selected = policy.select_arm()
            self.assertEqual(selected, arm)
            policy.update(selected, reward)

        self.assertEqual(policy.select_arm(), 1)

    def test_invalid_parameters_and_updates_are_rejected(self):
        with self.assertRaises(ValueError):
            BatchedUCB(k=0, batch_length=1, phi_norm=0.0)
        with self.assertRaises(ValueError):
            BatchedUCB(k=1, batch_length=0, phi_norm=0.0)
        with self.assertRaises(ValueError):
            BatchedUCB(k=1, batch_length=1, phi_norm=-1.0)

        policy = BatchedUCB(k=1, batch_length=1, phi_norm=0.0)
        with self.assertRaises(ValueError):
            policy.update(0, np.inf)
        with self.assertRaises(IndexError):
            policy.update(1, 0.0)

    def test_update_must_follow_current_batch_commitment(self):
        policy = BatchedUCB(k=2, batch_length=2, phi_norm=0.0)
        policy.select_arm()

        with self.assertRaises(ValueError):
            policy.update(1, 0.0)


class TestStandardUCB(unittest.TestCase):
    def test_initialization_and_running_mean(self):
        policy = StandardUCB(k=2)
        for arm, reward in [(0, 0.0), (1, 1.0)]:
            selected = policy.select_arm()
            self.assertEqual(selected, arm)
            policy.update(selected, reward)

        policy.update(0, 1.0)
        self.assertEqual(policy.counts.tolist(), [2.0, 1.0])
        self.assertAlmostEqual(policy.values[0], 0.5)

    def test_invalid_parameters_and_updates_are_rejected(self):
        with self.assertRaises(ValueError):
            StandardUCB(k=0)

        policy = StandardUCB(k=1)
        with self.assertRaises(IndexError):
            policy.update(1, 0.0)
        with self.assertRaises(ValueError):
            policy.update(0, np.nan)


if __name__ == "__main__":
    unittest.main()
