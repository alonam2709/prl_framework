"""Main evaluation script for Restless Markov Bandits.

Compares Standard UCB against Batched UCB across multiple mixing regimes.
Generates:
  1. Main Report Figure (1x2 side-by-side): Extreme regimes (epsilon=0.01 vs. epsilon=0.49)
     saved to Graphs/Graph_A_main_restless_markov_batched_vs_standard.png
  2. Appendix Figure (3x2 full grid): Parameter sweep across all 6 mixing regimes
     saved to Appendix_Graphs/Graph_A_appendix_restless_markov_batched_vs_standard.png
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from Environment.enviroments import (
    BinaryMarkovArm,
    RestlessBanditEnv,
)
from Policies.batched_ucb import BatchedUCB
from Policies.standard_ucb import StandardUCB
from Testing.plot_utils import save_figure
from Testing.simulation import run_simulation


def phi_norm_from_epsilon(epsilon: float) -> float:
    """Return the geometric phi-mixing sum for Markov arms with persistence lambda_2 = 1 - eps.

    Both arms share the exact same second eigenvalue lambda_2 = 1 - (eps_0 + eps_1) = 1 - eps.
    Dependence at lag h decays as (lambda_2)^h. Summing over all lags h >= 1:
        ||phi|| = sum_{h=1}^infty (lambda_2)^h = lambda_2 / (1 - lambda_2)
                = (1 - eps) / eps
    """
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be in the interval (0, 0.5).")

    return (1.0 - epsilon) / epsilon


def make_arms(epsilon: float) -> list[BinaryMarkovArm]:
    """Create two asymmetric binary Markov arms with equal persistence lambda_2 = 1 - eps.

    Arm 0 (Suboptimal, mu_0 = 0.30):
        eps_0 = 0.3*eps, eps_1 = 0.7*eps, initialized in state=1.
        Starts with a sticky streak of 1s to deceptively appear optimal early on.

    Arm 1 (Optimal, mu_1 = 0.70):
        eps_0 = 0.7*eps, eps_1 = 0.3*eps, initialized in state=0.
        Starts with a sticky streak of 0s to deceptively appear useless early on.

    Suboptimality gap Delta = 0.70 - 0.30 = 0.40.
    """
    return [
        BinaryMarkovArm(
            eps_0=0.3 * epsilon,
            eps_1=0.7 * epsilon,
            initial_state=1,
        ),
        BinaryMarkovArm(
            eps_0=0.7 * epsilon,
            eps_1=0.3 * epsilon,
            initial_state=0,
        ),
    ]


def average_regret_with_sem(
    make_agent,
    epsilon: float,
    horizon: int,
    arm_means: list[float],
    optimal_mean: float,
    runs: int,
    batch_length: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute average cumulative pseudo-regret and standard error across Monte Carlo runs."""
    curves = []
    phi_norm = phi_norm_from_epsilon(epsilon)

    for run in range(runs):
        trial_seed = seed + run
        env = RestlessBanditEnv(make_arms(epsilon), seed=trial_seed)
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
                optimal_mean=optimal_mean,
            )
        )

    arr = np.asarray(curves)
    mean_curve = np.mean(arr, axis=0)
    sem_curve = np.std(arr, axis=0, ddof=1) / np.sqrt(runs)
    return mean_curve, sem_curve


def average_regret(
    make_agent,
    epsilon: float,
    horizon: int,
    arm_means: list[float],
    optimal_mean: float,
    runs: int,
    batch_length: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Compute average cumulative pseudo-regret across Monte Carlo runs."""
    mean_curve, _ = average_regret_with_sem(
        make_agent=make_agent,
        epsilon=epsilon,
        horizon=horizon,
        arm_means=arm_means,
        optimal_mean=optimal_mean,
        runs=runs,
        batch_length=batch_length,
        seed=seed,
    )
    return mean_curve


def _eval_single_regime(args: tuple) -> tuple[float, dict[str, np.ndarray]]:
    """Helper worker for multiprocessing across mixing regimes."""
    eps_idx, epsilon, horizon, runs, batch_lengths, arm_means, optimal_mean, seed = args
    phi_norm = phi_norm_from_epsilon(epsilon)
    print(f"Evaluating epsilon = {epsilon:.2f} (||phi|| = {phi_norm:.1f})...")

    regime_seed = seed + eps_idx * 100_000
    results: dict[str, np.ndarray] = {}

    # Evaluate Standard UCB (i.i.d. assumption)
    mean_std, sem_std = average_regret_with_sem(
        StandardUCB,
        epsilon,
        horizon,
        arm_means=arm_means,
        optimal_mean=optimal_mean,
        runs=runs,
        seed=regime_seed,
    )
    results["standard"] = mean_std
    results["standard_sem"] = sem_std

    # Evaluate Batched UCB across batch lengths (paired environments per trial)
    for ell in batch_lengths:
        mean_bat, sem_bat = average_regret_with_sem(
            BatchedUCB,
            epsilon,
            horizon,
            arm_means=arm_means,
            optimal_mean=optimal_mean,
            runs=runs,
            batch_length=ell,
            seed=regime_seed,
        )
        results[f"batched_{ell}"] = mean_bat
        results[f"batched_{ell}_sem"] = sem_bat

    return epsilon, results


def run_full_evaluation(
    epsilons: list[float],
    batch_lengths: list[int],
    horizon: int,
    runs: int,
    arm_means: list[float],
    optimal_mean: float,
    seed: int = 42,
) -> dict[float, dict[str, np.ndarray]]:
    """Run all regime evaluations in parallel using ProcessPoolExecutor."""
    tasks = [
        (eps_idx, eps, horizon, runs, batch_lengths, arm_means, optimal_mean, seed)
        for eps_idx, eps in enumerate(epsilons)
    ]

    all_results: dict[float, dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor() as executor:
        for eps, regime_results in executor.map(_eval_single_regime, tasks):
            all_results[eps] = regime_results

    return all_results


def plot_main_figure(
    results: dict[float, dict[str, np.ndarray]],
    batch_lengths: list[int],
    folder: str = "Graphs",
    filename: str = "Graph_A_main_restless_markov_batched_vs_standard.png",
) -> Path:
    """Plot side-by-side (1x2) figure comparing slow mixing (eps=0.01) and fast mixing (eps=0.49)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=False)

    regimes = [
        (axes[0], 0.01, "Slow Mixing Regime (ε=0.01, ||φ||=99.0)"),
        (axes[1], 0.49, "Fast Mixing Regime (ε=0.49, ||φ||=1.0)"),
    ]

    for ax, eps, title in regimes:
        regime_data = results[eps]
        ax.plot(
            regime_data["standard"],
            label="Standard UCB (i.i.d. assumption)",
            color="purple",
            linewidth=2.2,
        )
        for ell in batch_lengths:
            ax.plot(
                regime_data[f"batched_{ell}"],
                label=f"Batched UCB (ℓ={ell})",
                linewidth=1.6,
            )

        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xlabel("Rounds (t)", fontsize=11)
        ax.set_ylabel("Cumulative Pseudo-Regret", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc="upper left")

    fig.tight_layout()

    # Save to Graphs/
    save_path = save_figure(fig, filename, folder=folder, overwrite=True)

    # Also save as legacy/root name for backwards compatibility
    legacy_path = save_figure(
        fig,
        "Graph_A_restless_markov_batched_vs_standard.png",
        folder=folder,
        overwrite=True,
    )
    plt.close(fig)
    return save_path


def plot_appendix_figure(
    results: dict[float, dict[str, np.ndarray]],
    epsilons: list[float],
    batch_lengths: list[int],
    folder: str = "Appendix_Graphs",
    filename: str = "Graph_A_appendix_restless_markov_batched_vs_standard.png",
) -> Path:
    """Plot full 3x2 grid figure sweeping across all 6 mixing regimes for the report appendix."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 15), sharex=True)
    axes_flat = axes.flatten()

    for ax, eps in zip(axes_flat, epsilons):
        phi_norm = phi_norm_from_epsilon(eps)
        regime_data = results[eps]

        ax.plot(
            regime_data["standard"],
            label="Standard UCB (i.i.d. assumption)",
            color="purple",
            linewidth=2.0,
        )
        for ell in batch_lengths:
            ax.plot(
                regime_data[f"batched_{ell}"],
                label=f"Batched UCB (ℓ={ell})",
                linewidth=1.4,
            )

        ax.set_title(
            f"Cumulative Pseudo-Regret (ε={eps}, ||φ||={phi_norm:.1f})",
            fontsize=12,
        )
        ax.set_ylabel("Pseudo-regret", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")

    axes_flat[-2].set_xlabel("Rounds (t)", fontsize=11)
    axes_flat[-1].set_xlabel("Rounds (t)", fontsize=11)

    fig.tight_layout()

    save_path = save_figure(fig, filename, folder=folder, overwrite=True)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    HORIZON = 10000
    MONTE_CARLO_RUNS = 100
    EPSILONS = [0.01, 0.05, 0.10, 0.20, 0.25, 0.49]
    BATCH_LENGTHS = [25, 50, 100, 200]
    ARM_MEANS = [0.30, 0.70]
    OPTIMAL_MEAN = 0.70

    print("=" * 70)
    print("Starting Graph A Evaluation: Restless Markov Bandits")
    print(f"Horizon T = {HORIZON}, Monte Carlo Runs = {MONTE_CARLO_RUNS}")
    print(f"Epsilons = {EPSILONS}")
    print(f"Batch Lengths = {BATCH_LENGTHS}")
    print("=" * 70)

    # Run simulations
    results = run_full_evaluation(
        epsilons=EPSILONS,
        batch_lengths=BATCH_LENGTHS,
        horizon=HORIZON,
        runs=MONTE_CARLO_RUNS,
        arm_means=ARM_MEANS,
        optimal_mean=OPTIMAL_MEAN,
    )

    # 1. Generate Main Report Side-by-Side Figure (1x2)
    print("\nGenerating Main Report Figure (1x2 side-by-side)...")
    main_fig_path = plot_main_figure(
        results,
        batch_lengths=BATCH_LENGTHS,
        folder="Graphs",
        filename="Graph_A_main_restless_markov_batched_vs_standard.png",
    )

    # 2. Generate Appendix Full Grid Figure (3x2)
    print("Generating Appendix Full Grid Figure (3x2)...")
    appendix_fig_path = plot_appendix_figure(
        results,
        epsilons=EPSILONS,
        batch_lengths=BATCH_LENGTHS,
        folder="Appendix_Graphs",
        filename="Graph_A_appendix_restless_markov_batched_vs_standard.png",
    )

    print("\nGraph A Evaluation Completed Successfully:")
    print(f"  - Main figure:     {main_fig_path}")
    print(f"  - Appendix figure: {appendix_fig_path}")
