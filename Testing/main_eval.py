import matplotlib.pyplot as plt
import numpy as np

from Environment.enviroments import (
    BinaryMarkovArm,
    DeterministicArm,
    RestlessBanditEnv,
)
from Policies.batched_ucb import BatchedUCB
from Policies.standard_ucb import StandardUCB
from Testing.simulation import run_simulation

"""
    Computes the geometric phi-mixing norm ||phi|| = sum_{h=1}^infty phi_h
    for a symmetric 2-state Markov chain with transition parameter epsilon.

    The transition matrix P = [[1-eps, eps], [eps, 1-eps]] has eigenvalues
    lambda_1 = 1 (stationary) and lambda_2 = 1 - 2*eps (rate of decay)
    
    Dependence at lag h decays as (lambda_2)^h. Summing over all lags h >= 1:
        ||phi|| = sum_{h=1}^infty (lambda_2)^h = lambda_2 / (1 - lambda_2)
                = (1 - 2*eps) / (2*eps)

    """
def phi_norm_from_epsilon(epsilon: float) -> float:
    """Return the geometric phi-mixing sum for the symmetric Markov chain."""
    # Choose 0 < epsilon < 0.5 so state changes are infrequent, creating long
    # runs of 0s or 1s. In this sticky regime, lambda_2 = 1 - 2*epsilon >= 0,
    # so temporal dependence decays geometrically 
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be in the interval (0, 0.5).")

    second_eigenvalue = 1 - 2 * epsilon
    return second_eigenvalue / (1 - second_eigenvalue)

def make_arms(epsilon: float) -> list:
    return [
        DeterministicArm(value=0),
        BinaryMarkovArm(epsilon=epsilon, initial_state=0),
    ]


def average_regret(make_agent, epsilon, horizon, arm_means, runs, batch_length=None):
    curves = []
    phi_norm = phi_norm_from_epsilon(epsilon)

    for _ in range(runs):
        env = RestlessBanditEnv(make_arms(epsilon))
        if batch_length is None:
            agent = make_agent(k=2)
        else:
            agent = make_agent(
                k=2,
                batch_length=batch_length,
                phi_norm=phi_norm,
            )
        curves.append(
            run_simulation(
                env,
                agent,
                horizon,
                arm_means=arm_means,
                optimal_mean=0.5,
            )
        )

    return np.mean(np.asarray(curves), axis=0)

if __name__ == "__main__":
    HORIZON = 10000
    MONTE_CARLO_RUNS = 100
    EPSILONS = [0.01, 0.05, 0.10, 0.20, 0.25, 0.49]
    BATCH_LENGTHS = [25, 50, 100, 200]

    # Create one graph for each dependence level, using the same horizon and
    # batch lengths in every graph.
    fig, axes = plt.subplots(3, 2, figsize=(14, 15), sharex=True)
    axes = axes.flatten()

    for axis, epsilon in zip(axes, EPSILONS):
        regret_standard = average_regret(
            StandardUCB,
            epsilon,
            HORIZON,
            arm_means=[0.0, 0.5],
            runs=MONTE_CARLO_RUNS,
        )

        axis.plot(
            regret_standard,
            label="Standard UCB (i.i.d. assumption)",
            color="purple",
        )

        for batch_length in BATCH_LENGTHS:
            regret = average_regret(
                BatchedUCB,
                epsilon,
                HORIZON,
                arm_means=[0.0, 0.5],
                runs=MONTE_CARLO_RUNS,
                batch_length=batch_length,
            )
            axis.plot(regret, label=f"Batched UCB (ell={batch_length})")

        axis.set_title(f"Cumulative Pseudo-Regret, epsilon={epsilon}")
        axis.set_ylabel("Pseudo-regret")
        axis.grid(True)
        axis.legend()

    axes[-1].set_xlabel("Rounds (t)")
    fig.tight_layout()
    plt.show()