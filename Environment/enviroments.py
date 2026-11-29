import numpy as np


class DeterministicArm:
    """An arm that returns the same reward at every round."""

    def __init__(self, value: int = 0):
        self.mean = value

    def step(self) -> int:
        return self.mean


class BinaryMarkovArm:
    """
    A single arm acting as a binary Markov chain with fading memory (phi-mixing).
    Supports symmetric transitions (epsilon) or asymmetric transitions (eps_0, eps_1).

    Transition matrix:
    [1 - eps_0,   eps_0  ]
    [  eps_1  , 1 - eps_1]
    """
    def __init__(
        self,
        epsilon: float | None = None,
        initial_state: int = 0,
        rng=None,
        eps_0: float | None = None,
        eps_1: float | None = None,
    ):
        if eps_0 is not None and eps_1 is not None:
            self.eps_0 = float(eps_0)
            self.eps_1 = float(eps_1)
        elif epsilon is not None:
            self.eps_0 = float(epsilon)
            self.eps_1 = float(epsilon)
        else:
            raise ValueError("Must provide either epsilon or both eps_0 and eps_1.")

        self.eps = epsilon if epsilon is not None else (self.eps_0 + self.eps_1) / 2.0
        self.state = initial_state
        self.rng = rng if rng is not None else np.random.default_rng()

    def step(self) -> int:
        """
        Transitions the state based on current state and transition rates:
        P(0 -> 1) = eps_0, P(1 -> 0) = eps_1.
        Returns the new state.
        """
        p_transition = self.eps_0 if self.state == 0 else self.eps_1
        if self.rng.random() < p_transition:
            self.state = 1 - self.state
        return self.state

class RestlessBanditEnv:
    """
    Wraps K Markov arms into a multi-armed bandit.
    """
    def __init__(self, arms: list, seed: int | None = None):
        self.arms = arms
        self.k = len(arms)
        self.rng = np.random.default_rng(seed)

        for arm in self.arms:
            arm.rng = self.rng

    def step(self, chosen_arm: int) -> int:
        """
        Crucial Restless Logic: All arms step forward in time simultaneously.
        """
        rewards = [arm.step() for arm in self.arms]
        return rewards[chosen_arm]