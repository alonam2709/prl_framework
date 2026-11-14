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
    """
    def __init__(self, epsilon: float, initial_state: int = 0, rng=None):
        self.eps = epsilon
        self.state = initial_state
        self.rng = rng if rng is not None else np.random.default_rng()

    def step(self) -> int:
        """
        Transitions the state based on the matrix:
        [1 - eps,   eps  ]
        [  eps  , 1 - eps]
        Returns the new state[cite: 1, 2].
        """
        if self.rng.random() < self.eps:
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