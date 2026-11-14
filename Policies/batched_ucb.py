import numpy as np


class BatchedUCB:
    """Batched UCB using a phi-mixing confidence bonus.

    The policy commits to contiguous batches and updates its estimates only
    after a complete batch, using Rio's concentration-bound structure.
    """

    def __init__(self, k: int, batch_length: int, phi_norm: float):
        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer.")
        if not isinstance(batch_length, (int, np.integer)) or batch_length <= 0:
            raise ValueError("batch_length must be positive.")
        if not np.isfinite(phi_norm) or phi_norm < 0:
            raise ValueError("phi_norm must be a finite non-negative number.")

        self.k = k
        self.ell = batch_length
        self.phi_norm = phi_norm
        self.xi = 1 + 4 * phi_norm  # Dependence penalty factor.
        self.batch_counts = np.zeros(k)  # Number of completed batches per arm.
        self.batch_values = np.zeros(k)  # Running mean of batch means.

        # State trackers for the current batch commitment.
        self.current_arm = -1
        self.steps_in_current_batch = 0
        self.current_batch_reward_sum = 0.0
        self.total_batches_played = 0  # Total completed or active batches.

    def select_arm(self) -> int:
        # Stay on the current arm until its batch is complete.
        if 0 < self.steps_in_current_batch < self.ell:
            return self.current_arm

        # Choose a new arm only at a batch boundary.
        self.total_batches_played += 1

        # Initialization: play each arm for one complete batch.
        if self.total_batches_played <= self.k:
            self.current_arm = self.total_batches_played - 1
            return self.current_arm

        # Rio-style UCB formula for phi-mixing observations.
        log_term = np.sqrt(
            8 * self.xi * (0.125 + np.log(self.total_batches_played))
        )
        bonus_1 = log_term / (2 * self.batch_counts)
        bonus_2 = self.phi_norm / ((2 * self.batch_counts) - 1)
        ucb_scores = self.batch_values + bonus_1 + bonus_2
        self.current_arm = int(np.argmax(ucb_scores))
        return self.current_arm

    def update(self, arm: int, reward: float) -> None:
        if not isinstance(arm, (int, np.integer)) or not 0 <= arm < self.k:
            raise IndexError(f"arm must be an integer in [0, {self.k}).")
        if self.current_arm != arm:
            raise ValueError("update arm must match the currently committed arm.")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite.")

        # Accumulate rewards without updating the estimate mid-batch.
        self.steps_in_current_batch += 1
        self.current_batch_reward_sum += reward

        # Update the running batch mean only at the end of the batch.
        if self.steps_in_current_batch == self.ell:
            self.batch_counts[arm] += 1
            batch_mean = self.current_batch_reward_sum / self.ell
            batch_count = self.batch_counts[arm]
            self.batch_values[arm] += (
                (batch_mean - self.batch_values[arm]) / batch_count
            )

            # Reset the current batch trackers.
            self.steps_in_current_batch = 0
            self.current_batch_reward_sum = 0.0