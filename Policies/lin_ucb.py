import numpy as np

class LinUCB:
    """
    LinUCB 
    References: Chapter 19 (pp. 241-243, 252-253)
    """
    def __init__(
        self,
        d: int,
        alpha: float | None = None,
        lambda_reg: float = 1.0,
        confidence_delta: float = 0.05,
    ):
        """
        Args:
            d: Dimension of the action feature vectors.
            alpha: Optional constant exploration multiplier. If omitted, use the
                textbook time-dependent confidence radius.
            lambda_reg: Ridge regularization parameter \lambda (default = 1.0).
            confidence_delta: Failure probability used by the textbook radius.
        """
        self.d = d
        self.alpha = alpha
        self.lambda_reg = lambda_reg
        if d <= 0 or lambda_reg <= 0:
            raise ValueError("d and lambda_reg must be positive.")
        if not 0 < confidence_delta < 1:
            raise ValueError("confidence_delta must be in (0, 1).")
        self.confidence_delta = confidence_delta
        self.t = 0
        
        # Design matrix V_0 = \lambda * I_d and its explicit inverse
        self.V = lambda_reg * np.eye(d)
        self.V_inv = (1.0 / lambda_reg) * np.eye(d)
        
        # Cumulative feature-reward response vector: \sum_{s=1}^t X_s A_s
        self.b = np.zeros((d, 1))

    def select_action(self, action_set: np.ndarray) -> int:
        """
        Selects action At = argmax_{a in At} [ <a, \hat{\theta}_{t-1}> + \alpha * ||a||_{V_{t-1}^{-1}} ]
        
        Args:
            action_set: Array of shape (K, d), where each row is an action vector in R^d.
            
        Returns:
            Index of the chosen action in action_set.
        """
        # Ridge regression estimator: \hat{\theta}_{t-1} = V_{t-1}^{-1} b_{t-1}
        theta_hat = self.V_inv @ self.b  # Shape (d, 1)
        
        # Predicted expected rewards: <a, \hat{\theta}>
        predicted_means = action_set @ theta_hat  # Shape (K, 1)
        
        # Mahalanobis norm ||a||_{V^{-1}} = sqrt(a^T V^{-1} a)
        widths = np.sqrt(np.sum((action_set @ self.V_inv) * action_set, axis=1, keepdims=True))
        
        # Upper confidence bounds
        if self.alpha is None:
            sqrt_beta = np.sqrt(self.lambda_reg) + np.sqrt(
                2 * np.log(1 / self.confidence_delta)
                + self.d
                * np.log(
                    (self.d * self.lambda_reg + self.t)
                    / (self.d * self.lambda_reg)
                )
            )
        else:
            sqrt_beta = self.alpha
        ucb_scores = predicted_means + sqrt_beta * widths
        return int(np.argmax(ucb_scores))

    def update(self, action: np.ndarray, reward: float):
        """
        Updates V, b, and recursively updates V_inv via the Sherman-Morrison formula (Exercise 19.8).
        
        Args:
            action: Feature vector of the selected action, shape (d,) or (d, 1).
            reward: Observed scalar reward X_t.
        """
        x = action.reshape(-1, 1) # So its a column vector of shape (d, 1)
        self.V += x @ x.T
        self.b += x * reward
        self.t += 1
        
        # 3. Use Sherman-Morrison to update V_inv from V_{t-1}^{-1} in O(d^2) time:
        Vx = self.V_inv @ x # Computes the d x 1 vector: V_{t-1}^{-1} x
        denominator = 1.0 + (x.T @ Vx).item() # Computes the scalar: 1 + x^\top V_{t-1}^{-1} x
        self.V_inv -= (Vx @ Vx.T) / denominator  # Subtracts the rank-1 correction matrix