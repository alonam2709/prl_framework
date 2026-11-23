import unittest
from decimal import Decimal
import numpy as np

from Environment.rotation_env import (
    ALPHA_1,
    ALPHA_2,
    BinaryIrrationalRotationArm,
    IrrationalRotationArm,
    RestlessIrrationalBanditEnv,
    make_binary_rotation_arms,
    make_default_rotation_arms,
)


class TestIrrationalRotation(unittest.TestCase):
    def test_weyl_equidistribution_and_mean(self):
        """Verify Weyl's Equidistribution: exactly ~50% in [0, 0.5] and empirical mean matches."""
        rng = np.random.default_rng(42)
        arm = IrrationalRotationArm(
            alpha=ALPHA_1,
            u1_bounds=(0.0, 0.4),
            u2_bounds=(0.6, 1.0),
            rng=rng,
        )
        self.assertAlmostEqual(arm.mean, 0.50)

        n_steps = 100_000
        in_half_count = 0
        rewards = []

        for _ in range(n_steps):
            rewards.append(arm.step())
            if arm.r <= Decimal("0.5"):
                in_half_count += 1

        # Fraction in [0, 0.5] should be 0.50 by Weyl's theorem
        fraction = in_half_count / n_steps
        self.assertAlmostEqual(fraction, 0.50, delta=0.005)

        # Empirical mean should converge to analytical stationary mean 0.50
        empirical_mean = float(np.mean(rewards))
        self.assertAlmostEqual(empirical_mean, 0.50, delta=0.01)

    def test_restless_environment_advances_both_arms(self):
        """Verify that choosing arm 0 also advances arm 1's rotation phase."""
        rng = np.random.default_rng(123)
        env = RestlessIrrationalBanditEnv(make_default_rotation_arms(rng))

        r0_arm0 = env.arms[0].r
        r0_arm1 = env.arms[1].r

        # Pull arm 0 only
        env.step(chosen_arm=0)

        # Both arms must have updated phases
        self.assertNotEqual(env.arms[0].r, r0_arm0)
        self.assertNotEqual(env.arms[1].r, r0_arm1)
        self.assertEqual(env.arms[0].r, (r0_arm0 + ALPHA_1) % Decimal("1.0"))
        self.assertEqual(env.arms[1].r, (r0_arm1 + ALPHA_2) % Decimal("1.0"))

    def test_invalid_arm_count_rejected(self):
        with self.assertRaises(ValueError):
            RestlessIrrationalBanditEnv(arms=[])

    def test_binary_arm_outputs_only_zero_and_one(self):
        """Verify binary arm outputs strictly binary {0.0, 1.0} rewards."""
        arm = BinaryIrrationalRotationArm(alpha=ALPHA_1, p=0.60, r0=0.1)
        self.assertEqual(arm.mean, 0.60)
        rewards = {arm.step() for _ in range(500)}
        self.assertTrue(rewards.issubset({0.0, 1.0}))

    def test_binary_arm_weyl_equidistribution_and_mean(self):
        """Verify asymptotic mean matches p exactly via Weyl's theorem."""
        p = 0.60
        arm = BinaryIrrationalRotationArm(alpha=ALPHA_1, p=p, r0=0.0)
        n_steps = 100_000
        rewards = [arm.step() for _ in range(n_steps)]
        empirical_mean = sum(rewards) / n_steps
        self.assertAlmostEqual(empirical_mean, p, delta=0.005)

    def test_make_binary_rotation_arms_gap_and_validation(self):
        arms = make_binary_rotation_arms(delta=0.20, p_optimal=0.60)
        self.assertEqual(len(arms), 2)
        self.assertAlmostEqual(arms[0].mean, 0.60)
        self.assertAlmostEqual(arms[1].mean, 0.40)

        with self.assertRaises(ValueError):
            make_binary_rotation_arms(delta=0.70, p_optimal=0.60)
        with self.assertRaises(ValueError):
            make_binary_rotation_arms(delta=-0.05, p_optimal=0.60)

    def test_overlapping_arm_stationary_mean(self):
        """Verify overlapping arm U1=[0, 0.6], U2=[0.4, 1.0] has stationary mean exactly 0.50."""
        rng = np.random.default_rng(999)
        arm = IrrationalRotationArm(
            alpha=ALPHA_1,
            u1_bounds=(0.0, 0.6),
            u2_bounds=(0.4, 1.0),
            rng=rng,
        )
        self.assertAlmostEqual(arm.mean, 0.50)

        n_steps = 100_000
        rewards = [arm.step() for _ in range(n_steps)]
        empirical_mean = float(np.mean(rewards))
        self.assertAlmostEqual(empirical_mean, 0.50, delta=0.01)


if __name__ == "__main__":
    unittest.main()
