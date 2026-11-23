"""Restless 2-armed bandit driven by irrational circle rotations.

Each arm maintains an internal phase r_i in [0, 1) evolving according to:
    r_i = (r_{i-1} + alpha) mod 1
with full 22-digit precision via decimal.Decimal to prevent floating-point
rounding from inducing artificial periodicity.

By Weyl's Equidistribution Theorem, the orbit is uniformly distributed modulo 1,
spending exactly 50% of the time in [0, 0.5] and 50% in (0.5, 1].

Weyl's Equidistribution Theorem is also used to prove edgroicity when alpha is irrational, which is the case for the two arms in this benchmark.
"""

from collections.abc import Sequence
from decimal import Decimal, getcontext
import numpy as np

# Set precision to 35 digits to maintain the 22-digit without loss
getcontext().prec = 35

# Exact rotation frequencies specified for the 2 arms:
ALPHA_1 = Decimal("0.4547548451289368361836")
ALPHA_2 = Decimal("0.128352183512653127863")

HALF = Decimal("0.5")
ONE = Decimal("1.0")


class IrrationalRotationArm:
    """A single arm whose state evolves via an irrational circle rotation.

    At each step:
        r_i = (r_{i-1} + alpha) mod 1
        reward ~ U1 if r_i <= 0.5 else U2
    """

    def __init__(
        self,
        alpha: Decimal,
        u1_bounds: tuple[float, float],
        u2_bounds: tuple[float, float],
        r0: float | Decimal | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.alpha = alpha
        self.u1_low, self.u1_high = float(u1_bounds[0]), float(u1_bounds[1])
        self.u2_low, self.u2_high = float(u2_bounds[0]), float(u2_bounds[1])
        self.rng = rng if rng is not None else np.random.default_rng()

        # Analytical stationary mean: 0.5 * E[U1] + 0.5 * E[U2]
        # Uniform distribution mean is (low + high) / 2
        # using Weyl's Equidistribution Theorem, the orbit spends 50% of the time in each interval
        # We pick the zones to be [0, 0.5] and (0.5, 1] to ensure that the length of the interval is equal to 0.5 and thus 
        self.mean = 0.5 * (
            (self.u1_low + self.u1_high) / 2.0 + (self.u2_low + self.u2_high) / 2.0
        )

        # Added for init testing, to allow for deterministic initialization of the rotation phase
        # Initialize r_0 ~ Uniform[0, 1]
        # Defensily doing the Decimal String so we don't want to acummulate errors 
        # The mod 1 to ensure that the value is in [0, 1) and not 1.0 due to rounding.
        if r0 is not None:
            self.r = Decimal(str(r0)) % ONE
        else:
            self.r = Decimal(str(self.rng.uniform(0.0, 1.0))) % ONE

    def step(self) -> float:
        """Advance rotation phase by alpha mod 1 and generate reward."""
        self.r = (self.r + self.alpha) % ONE

        if self.r <= HALF:
            reward = self.rng.uniform(self.u1_low, self.u1_high)
        else:
            reward = self.rng.uniform(self.u2_low, self.u2_high)
        # using float() to convert Decimal to float for compatibility with other parts of the code requiring Numpy arrays like in LinUCB and even StandardUCB
        return float(reward)


class BinaryIrrationalRotationArm:
    """A restless arm emitting pure binary rewards Y_t in {0.0, 1.0} driven by circle rotation.

    At each step:
        r_t = (r_{t-1} + alpha) mod 1
        reward = 1.0 if r_t < p else 0.0

    By Weyl's Equidistribution Theorem, the asymptotic frequency of visits
    to [0, p) is exactly p. Thus the stationary mean is analytically mu = p
    with zero random distribution sampling.
    """

    def __init__(
        self,
        alpha: Decimal,
        p: float | Decimal,
        r0: float | Decimal | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.alpha = alpha
        p_dec = Decimal(str(p))
        if not (Decimal("0") <= p_dec <= ONE):
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p_dec
        self.mean = float(p)
        self.rng = rng if rng is not None else np.random.default_rng()

        if r0 is not None:
            self.r = Decimal(str(r0)) % ONE
        else:
            self.r = Decimal(str(self.rng.uniform(0.0, 1.0))) % ONE

    def step(self) -> float:
        """Advance rotation phase by alpha mod 1 and emit deterministic binary indicator."""
        self.r = (self.r + self.alpha) % ONE
        return 1.0 if self.r < self.p else 0.0


class RestlessIrrationalBanditEnv:
    """Restless 2-armed bandit environment driven by irrational circle rotations.

    Crucial Restless Property:
        All arms rotate forward in time simultaneously at every step,
        regardless of which arm the 'agent' chooses.
    """

    def __init__(
        self,
        arms: Sequence[IrrationalRotationArm | BinaryIrrationalRotationArm] | None = None,
        seed: int | None = None,
    ):
        self.rng = np.random.default_rng(seed)

        if arms is not None:
            if len(arms) != 2:
                raise ValueError("RestlessIrrationalBanditEnv requires exactly 2 arms.")
            self.arms = list(arms)
        else:
            self.arms = make_default_rotation_arms(self.rng)

        # Propagate the environment RNG to all arms
        for arm in self.arms:
            arm.rng = self.rng

        self.arm_means = [arm.mean for arm in self.arms]
        self.optimal_mean = max(self.arm_means)
        self.k = len(self.arms)

    def step(self, chosen_arm: int) -> float:
        """Advance all arms simultaneously and return the reward of chosen_arm."""
        rewards = [arm.step() for arm in self.arms]
        return rewards[chosen_arm]


def make_default_rotation_arms(
    rng: np.random.Generator | None = None,
    alpha_1: Decimal = ALPHA_1,
    alpha_2: Decimal = ALPHA_2,
    arm1_bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.6), (0.4, 1.0)),
    arm2_bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.2), (0.4, 0.8)),
) -> list[IrrationalRotationArm]:
    """Create the 2-arm asymmetric benchmark with specified rotation frequencies and reward ranges.

    Arm 1:
        alpha = alpha_1
        Default: U1 = [0.0, 0.6] (mean 0.3), U2 = [0.4, 1.0] (mean 0.7)
        Overlap on [0.4, 0.6]
        Stationary mean mu_1 = 0.5 * 0.3 + 0.5 * 0.7 = 0.50

    Arm 2:
        alpha = alpha_2
        Default: U1 = [0.0, 0.2] (mean 0.1), U2 = [0.4, 0.8] (mean 0.6)
        Stationary mean mu_2 = 0.5 * 0.1 + 0.5 * 0.6 = 0.35

    Suboptimality gap Delta = |mu_1 - mu_2|. Optimal arm is Arm 0 (index 0).
    """
    arm1 = IrrationalRotationArm(
        alpha=alpha_1,
        u1_bounds=arm1_bounds[0],
        u2_bounds=arm1_bounds[1],
        rng=rng,
    )
    arm2 = IrrationalRotationArm(
        alpha=alpha_2,
        u1_bounds=arm2_bounds[0],
        u2_bounds=arm2_bounds[1],
        rng=rng,
    )
    return [arm1, arm2]


def make_binary_rotation_arms(
    delta: float = 0.15,
    p_optimal: float = 0.60,
    rng: np.random.Generator | None = None,
    alpha_1: Decimal = ALPHA_1,
    alpha_2: Decimal = ALPHA_2,
) -> list[BinaryIrrationalRotationArm]:
    """Create a 2-arm pure binary restless bandit with gap Delta = mu_1 - mu_2.

    Arm 1 (Optimal):
        alpha = alpha_1, target zone p_1 = p_optimal (mean = p_optimal)
    Arm 2 (Suboptimal):
        alpha = alpha_2, target zone p_2 = p_optimal - delta (mean = p_optimal - delta)

    By Weyl's Equidistribution Theorem, rewards are deterministic binary indicators:
        Y_t = 1.0 if r_t < p else 0.0
    with analytical means exactly equal to p_1 and p_2.
    """
    if not (0.0 < delta < p_optimal <= 1.0):
        raise ValueError(
            f"Requires 0 < delta < p_optimal <= 1.0; got delta={delta}, p_optimal={p_optimal}"
        )

    arm1 = BinaryIrrationalRotationArm(
        alpha=ALPHA_1,
        p=p_optimal,
        rng=rng,
    )
    arm2 = BinaryIrrationalRotationArm(
        alpha=ALPHA_2,
        p=round(p_optimal - delta, 10),
        rng=rng,
    )
    return [arm1, arm2]
