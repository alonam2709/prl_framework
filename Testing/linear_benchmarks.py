import numpy as np
import matplotlib.pyplot as plt

from Policies.lin_ucb import LinUCB
from Policies.standard_ucb import StandardUCB
from Testing.plot_utils import save_figure



def run_linear_bandit(
    agent,
    actions: np.ndarray,
    theta: np.ndarray,
    horizon: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run one Gaussian linear-bandit trial."""
    optimal_expected_reward = np.max(actions @ theta)

    cumulative_regret = np.zeros(horizon)
    total_regret = 0.0

    for t in range(horizon):
        # LinUCB chooses an action index.
        action_index = agent.select_action(actions)
        action = actions[action_index]

        # Generate the observed noisy reward.
        expected_reward = action @ theta
        noise = rng.normal(0.0, 1.0)
        observed_reward = expected_reward + noise

        # Give the noisy reward to LinUCB.
        agent.update(action, observed_reward)

        # Regret uses expected rewards, not random noise.
        total_regret += optimal_expected_reward - expected_reward
        cumulative_regret[t] = total_regret

    return cumulative_regret


def run_ucb(
    agent,
    actions: np.ndarray,
    theta: np.ndarray,
    horizon: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run one standard (one-arm-per-action) Gaussian-UCB trial."""
    expected_rewards = actions @ theta
    optimal_expected_reward = np.max(expected_rewards)
    cumulative_regret = np.zeros(horizon)
    total_regret = 0.0

    for t in range(horizon):
        # Standard UCB returns an arm index and does not need feature vectors.
        action_index = agent.select_arm()
        expected_reward = expected_rewards[action_index]
        observed_reward = expected_reward + rng.normal(0.0, 1.0)
        agent.update(action_index, observed_reward)

        total_regret += optimal_expected_reward - expected_reward
        cumulative_regret[t] = total_regret

    return cumulative_regret


def compare_ucb_linucb(
    ucb_factory,
    linucb_factory,
    actions: np.ndarray,
    theta: np.ndarray,
    horizon: int,
    runs: int = 50,
    seed: int = 0,
):
    """Plot mean cumulative regret over independent Gaussian-noise trials.

    ``ucb_factory`` and ``linucb_factory`` must return fresh, untrained agents.
    Each pair of trials receives the same noise sequence for a fair comparison.
    Returns ``(figure, axis, mean_ucb_regret, mean_linucb_regret)``.
    """
    if runs <= 0:
        raise ValueError("runs must be positive.")

    ucb_curves = []
    linucb_curves = []
    for run in range(runs):
        trial_seed = seed + run
        ucb_curves.append(
            run_ucb(
                ucb_factory(),
                actions,
                theta,
                horizon,
                np.random.default_rng(trial_seed),
            )
        )
        linucb_curves.append(
            run_linear_bandit(
                linucb_factory(),
                actions,
                theta,
                horizon,
                np.random.default_rng(trial_seed),
            )
        )

    ucb_curves = np.asarray(ucb_curves)
    linucb_curves = np.asarray(linucb_curves)
    mean_ucb_regret = np.mean(ucb_curves, axis=0)
    mean_linucb_regret = np.mean(linucb_curves, axis=0)
    ucb_error = np.std(ucb_curves, axis=0, ddof=1) / np.sqrt(runs)
    linucb_error = np.std(linucb_curves, axis=0, ddof=1) / np.sqrt(runs)
    rounds = np.arange(1, horizon + 1)

    figure, axis = plt.subplots()
    axis.plot(rounds, mean_ucb_regret, label="UCB")
    axis.fill_between(
        rounds,
        mean_ucb_regret - ucb_error,
        mean_ucb_regret + ucb_error,
        alpha=0.2,
    )
    axis.plot(rounds, mean_linucb_regret, label="LinUCB")
    axis.fill_between(
        rounds,
        mean_linucb_regret - linucb_error,
        mean_linucb_regret + linucb_error,
        alpha=0.2,
    )
    axis.set_xlabel("Round")
    axis.set_ylabel("Mean cumulative pseudo-regret")
    axis.set_title(f"UCB vs. LinUCB ({runs} trials)")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure, axis, mean_ucb_regret, mean_linucb_regret


def compare_gap_sweep(
    deltas: np.ndarray,
    horizon: int = 1000,
    runs: int = 50,
    seed: int = 0,
    return_errors: bool = False,
):
    """Plot final regret against the gap for the canonical two-arm benchmark."""
    deltas = np.asarray(deltas, dtype=float)
    if deltas.ndim != 1 or len(deltas) == 0:
        raise ValueError("deltas must be a non-empty one-dimensional array.")
    if np.any((deltas <= 0) | (deltas > 1)):
        raise ValueError("every delta must be in (0, 1].")
    if horizon <= 0 or runs <= 0:
        raise ValueError("horizon and runs must be positive.")

    actions = np.eye(2)
    ucb_means = []
    linucb_means = []
    ucb_errors = []
    linucb_errors = []

    for delta_index, delta in enumerate(deltas):
        theta = np.array([0.0, -delta])
        ucb_final = []
        linucb_final = []

        for run in range(runs):
            trial_seed = seed + delta_index * runs + run
            ucb_final.append(
                run_ucb(
                    StandardUCB(k=2),
                    actions,
                    theta,
                    horizon,
                    np.random.default_rng(trial_seed),
                )[-1]
            )
            linucb_final.append(
                run_linear_bandit(
                    LinUCB(d=2, confidence_delta=0.05),
                    actions,
                    theta,
                    horizon,
                    np.random.default_rng(trial_seed),
                )[-1]
            )

        ucb_means.append(np.mean(ucb_final))
        linucb_means.append(np.mean(linucb_final))
        ucb_errors.append(np.std(ucb_final, ddof=1) / np.sqrt(runs))
        linucb_errors.append(np.std(linucb_final, ddof=1) / np.sqrt(runs))

    figure, axis = plt.subplots()
    axis.errorbar(deltas, ucb_means, yerr=ucb_errors, marker="o", label="UCB")
    axis.errorbar(
        deltas,
        linucb_means,
        yerr=linucb_errors,
        marker="o",
        label="LinUCB",
    )
    axis.set_xlabel("Gap Δ")
    axis.set_ylabel(f"Final cumulative pseudo-regret R({horizon})")
    axis.set_title(f"Canonical two-arm benchmark ({runs} trials per gap)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    if return_errors:
        return (
            figure,
            axis,
            np.asarray(ucb_means),
            np.asarray(linucb_means),
            np.asarray(ucb_errors),
            np.asarray(linucb_errors),
        )
    return figure, axis, np.asarray(ucb_means), np.asarray(linucb_means)


def sample_unit_sphere(rng: np.random.Generator, count: int, dimension: int):
    """Sample ``count`` vectors uniformly from the unit sphere."""
    vectors = rng.normal(size=(count, dimension))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def compare_k_sweep(
    k_values: np.ndarray,
    dimension: int = 5,
    horizon: int = 5000,
    runs: int = 50,
    seed: int = 0,
    return_errors: bool = False,
):
    """Plot final UCB and LinUCB regret against spherical action count."""
    k_values = np.asarray(k_values, dtype=int)
    if k_values.ndim != 1 or len(k_values) == 0:
        raise ValueError("k_values must be a non-empty one-dimensional array.")
    if np.any(k_values < 2):
        raise ValueError("every k must be at least 2.")
    if dimension <= 0 or horizon <= 0 or runs <= 0:
        raise ValueError("dimension, horizon, and runs must be positive.")

    problem_rng = np.random.default_rng(seed)
    theta = sample_unit_sphere(problem_rng, 1, dimension)[0]
    ucb_means = []
    linucb_means = []
    ucb_errors = []
    linucb_errors = []

    for k_index, k in enumerate(k_values):
        actions = sample_unit_sphere(problem_rng, k, dimension)
        ucb_final_regrets = []
        linucb_final_regrets = []

        for run in range(runs):
            trial_seed = seed + k_index * runs + run
            ucb_final_regrets.append(
                run_ucb(
                    StandardUCB(k=k),
                    actions,
                    theta,
                    horizon,
                    np.random.default_rng(trial_seed),
                )[-1]
            )
            linucb_final_regrets.append(
                run_linear_bandit(
                    LinUCB(d=dimension, confidence_delta=0.05),
                    actions,
                    theta,
                    horizon,
                    np.random.default_rng(trial_seed),
                )[-1]
            )

        ucb_means.append(np.mean(ucb_final_regrets))
        linucb_means.append(np.mean(linucb_final_regrets))
        ucb_errors.append(
            np.std(ucb_final_regrets, ddof=1) / np.sqrt(runs)
        )
        linucb_errors.append(
            np.std(linucb_final_regrets, ddof=1) / np.sqrt(runs)
        )

    figure, axis = plt.subplots()
    axis.errorbar(
        k_values,
        ucb_means,
        yerr=ucb_errors,
        marker="o",
        capsize=3,
        label="UCB",
    )
    axis.errorbar(
        k_values,
        linucb_means,
        yerr=linucb_errors,
        marker="o",
        capsize=3,
        label="LinUCB",
    )
    axis.set_xlabel("Number of actions k")
    axis.set_ylabel(f"Final cumulative pseudo-regret R({horizon})")
    axis.set_title(f"Sphere benchmark: d={dimension}, {runs} trials per k")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    if return_errors:
        return (
            figure,
            axis,
            np.asarray(ucb_means),
            np.asarray(linucb_means),
            np.asarray(ucb_errors),
            np.asarray(linucb_errors),
        )
    return figure, axis, np.asarray(ucb_means), np.asarray(linucb_means)


if __name__ == "__main__":
    figure, axis, ucb_regrets, linucb_regrets = compare_k_sweep(
        k_values=np.array([2, 10, 50, 100, 250, 500, 1000]),
        dimension=5,
        horizon=5000,
        runs=50,
        seed=0,
    )

    print("UCB final regrets:", ucb_regrets)
    print("LinUCB final regrets:", linucb_regrets)
    print(
        "All values finite:",
        np.isfinite(ucb_regrets).all() and np.isfinite(linucb_regrets).all(),
    )
    save_figure(plt, "Graph_C_testing_LinUCB_sphere.png")
    plt.show()