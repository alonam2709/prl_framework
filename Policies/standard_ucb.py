import numpy as np


class StandardUCB:
    """The baseline: UCB1 assumes rewards are independent and identically distributed."""

    def __init__(self, k: int):
        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer.")
        self.k = k
        self.counts = np.zeros(k)
        self.values = np.zeros(k)
        self.t = 0

    def select_arm(self) -> int:
        self.t += 1

        # Play each arm once for initialization.
        if self.t <= self.k:
            return self.t - 1

        # Standard i.i.d. UCB confidence bonus.
        bonus = np.sqrt((2 * np.log(self.t)) / self.counts)
        return int(np.argmax(self.values + bonus))

    def update(self, arm: int, reward: float) -> None:
        if not isinstance(arm, (int, np.integer)) or not 0 <= arm < self.k:
            raise IndexError(f"arm must be an integer in [0, {self.k}).")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite.")

        self.counts[arm] += 1
        count = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / count