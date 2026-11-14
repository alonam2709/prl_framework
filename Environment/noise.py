# Environment/noise.py
from typing import Literal
import numpy as np

def compute_burn_in(rho: float, tol: float = 1e-6) -> int:
    """Compute the minimum burn-in steps so that memory |rho|^k <= tol."""
    if not (-1.0 < rho < 1.0):
        raise ValueError("Stationarity requires |rho| < 1.")
    if abs(rho) == 0.0:
        return 0
    return int(np.ceil(np.log(tol) / np.log(abs(rho))))

class AR1Noise:
    """Stationary AR(1) Noise Process.
    - For now no MA(q) component, but could be added in the future, not of the most importance as the shocks are iid.
    X_t = rho * X_{t-1} + sqrt(1 - rho^2) * eps_t
    - rho (corresponding to -B_1) is a single scalar constant.
    - Condition S requires determinant polynomal roots to be outside the unit circle, which is equivalent to |rho| < 1.

    Properties for Gaussian innovations with |rho| < 1:
        - Stationary marginal: N(0, 1)
        - Geometrically alpha-mixing and beta-mixing 
        - NOT phi-mixing (infinite memory Gaussian)
        - Scaling by sqrt(1 - rho^2) ensures variance is 1 so that the noise is comparable across different rho values.
        - Covariance: Cov(X_t, X_{t+k}) = rho^k so shift invariant

    """

    def __init__(
        self,
        rho: float = 0.0,
        innovation: Literal["gaussian", "uniform", "student_t"] = "gaussian",
        rng: np.random.Generator | None = None,
        burn_in: int | None = None,
    ):
        if not (-1.0 < rho < 1.0):
            raise ValueError("Stationarity requires |rho| < 1.")
        valid_innovations = {"gaussian", "uniform", "student_t"}
        if innovation not in valid_innovations:
            raise ValueError(
                f"Unknown innovation distribution: '{innovation}'. Must be one of {valid_innovations}."
            )
        self.rho = rho
        self.scale = np.sqrt(1.0 - rho**2)
        self.innovation = innovation
        self.burn_in = compute_burn_in(rho) if burn_in is None else burn_in
        self.rng = rng if rng is not None else np.random.default_rng()

        self.state: float = 0.0
        self.reset()

    def _sample_innovation(self) -> float:
        """Draw zero-mean, unit-variance innovation eps_t."""
        if self.innovation == "gaussian":
            return float(self.rng.normal(0.0, 1.0))
        elif self.innovation == "uniform":
            # Uniform with mean 0, variance 1: U(-sqrt(3), sqrt(3))
            bound = np.sqrt(3.0)
            return float(self.rng.uniform(-bound, bound))
        elif self.innovation == "student_t":
            # Standardized Student-t with df=5: Var = df / (df - 2) = 5/3
            df = 5.0
            raw = self.rng.standard_t(df)
            return float(raw / np.sqrt(df / (df - 2.0)))
        else:
            raise ValueError(f"Unknown innovation distribution: {self.innovation}")

    def step(self) -> float:
        """Advance the process one step and return the noise value."""
        eps_t = self._sample_innovation()
        self.state = self.rho * self.state + self.scale * eps_t
        return self.state

    def reset(self, seed: int | None = None) -> None:
        """Reset the noise generator to its stationary distribution."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.innovation == "gaussian":
            # Exact stationary distribution for Gaussian AR(1) is N(0, 1)
            self.state = float(self.rng.normal(0.0, 1.0))
        else:
            # For non-Gaussian innovations, run a burn-in to reach stationarity
            self.state = 0.0
            for _ in range(self.burn_in):
                self.step()