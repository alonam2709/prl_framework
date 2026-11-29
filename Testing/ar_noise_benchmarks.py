"""Benchmarks for LinUCB under stationary AR(1) dependent noise.

This benchmark evaluates LinUCB under weakly dependent noise (alpha-mixing
and beta-mixing, non-phi-mixing) to study how temporal correlation and
non-Gaussian innovations affect regret compared to the standard i.i.d. baseline.

Artifacts:
  - Graph D (Main): Graphs/Graph_D_LinUCB_AR1_regret_curves.png (Gaussian, Student-t)
  - Graph D (Appendix): Appendix_Graphs/Graph_D_appendix_LinUCB_AR1_regret_curves.png (Gaussian, Uniform, Student-t)
  - Graph E (Main): Graphs/Graph_E_LinUCB_AR1_rho_sweep.png (all 3 innovation curves in 1 plot)
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal
import matplotlib.pyplot as plt
import numpy as np

from Environment.noise import AR1Noise
from Policies.lin_ucb import LinUCB
from Testing.linear_benchmarks import sample_unit_sphere
from Testing.plot_utils import save_figure


def run_linear_bandit_with_noise(
    agent: LinUCB,
    actions: np.ndarray,
    theta: np.ndarray,
    horizon: int,
    noise_gen: AR1Noise,
) -> np.ndarray:
    """Run one trial of LinUCB with a given noise generator.

    Args:
        agent: LinUCB policy instance.
        actions: Array of shape (K, d) containing action feature vectors.
        theta: Ground-truth parameter vector of shape (d,).
        horizon: Number of rounds to simulate.
        noise_gen: Noise generator instance (e.g. AR1Noise).

    Returns:
        cumulative_regret: Array of length ``horizon`` with cumulative pseudo-regret.
    """
    optimal_expected_reward = np.max(actions @ theta)
    cumulative_regret = np.zeros(horizon)
    total_regret = 0.0

    noise_gen.reset()

    for t in range(horizon):
        action_index = agent.select_action(actions)
        action = actions[action_index]
        expected_reward = float(action @ theta)

        noise = noise_gen.step()
        observed_reward = expected_reward + noise

        agent.update(action, observed_reward)

        total_regret += optimal_expected_reward - expected_reward
        cumulative_regret[t] = total_regret

    return cumulative_regret


INNOVATION_SEED_OFFSETS = {"gaussian": 0, "uniform": 1, "student_t": 2}


def _eval_single_curve_condition(args: tuple):
    """Worker task for parallel curve evaluation."""
    dist, rho_idx, rho, horizon, runs, dimension, num_actions, confidence_delta, seed = args
    problem_rng = np.random.default_rng(seed)
    theta = sample_unit_sphere(problem_rng, count=1, dimension=dimension)[0]
    actions = sample_unit_sphere(problem_rng, count=num_actions, dimension=dimension)

    dist_idx = INNOVATION_SEED_OFFSETS[dist]
    trial_curves = []
    for run in range(runs):
        trial_seed = seed + dist_idx * 1_000_000 + rho_idx * 10_000 + run
        trial_rng = np.random.default_rng(trial_seed)

        agent = LinUCB(d=dimension, confidence_delta=confidence_delta)
        noise_gen = AR1Noise(rho=rho, innovation=dist, rng=trial_rng)

        regret = run_linear_bandit_with_noise(
            agent=agent,
            actions=actions,
            theta=theta,
            horizon=horizon,
            noise_gen=noise_gen,
        )
        trial_curves.append(regret)

    curves_array = np.asarray(trial_curves)
    mean_regret = np.mean(curves_array, axis=0)
    std_error = np.std(curves_array, axis=0, ddof=1) / np.sqrt(runs)
    return dist, rho, mean_regret, std_error


def compute_all_rho_curves(
    rhos: list[float],
    innovations: list[Literal["gaussian", "uniform", "student_t"]],
    dimension: int = 5,
    num_actions: int = 20,
    horizon: int = 10000,
    runs: int = 25,
    confidence_delta: float = 0.05,
    seed: int = 100,
) -> dict:
    """Compute regret curves across all requested innovations and rho values in parallel."""
    tasks = []
    for dist in innovations:
        for rho_idx, rho in enumerate(rhos):
            tasks.append((
                dist,
                rho_idx,
                rho,
                horizon,
                runs,
                dimension,
                num_actions,
                confidence_delta,
                seed,
            ))

    results = {dist: {} for dist in innovations}
    with ProcessPoolExecutor() as executor:
        for dist, rho, mean_regret, std_error in executor.map(_eval_single_curve_condition, tasks):
            results[dist][rho] = {"mean": mean_regret, "sem": std_error}

    return results


def plot_rho_curves(
    results: dict,
    rhos: list[float],
    innovations: list[Literal["gaussian", "uniform", "student_t"]],
    horizon: int = 10000,
    folder: str = "Graphs",
    filename: str = "Graph_D_LinUCB_AR1_regret_curves.png",
) -> tuple[plt.Figure, Path]:
    """Plot cumulative pseudo-regret subplots for the specified innovations."""
    num_subplots = len(innovations)
    fig, axes = plt.subplots(
        1, num_subplots, figsize=(7.0 * num_subplots, 5.0), sharey=True
    )
    if num_subplots == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(rhos)))
    rounds = np.arange(1, horizon + 1)

    for ax_idx, (axis, dist) in enumerate(zip(axes, innovations)):
        for rho_idx, rho in enumerate(rhos):
            mean_regret = results[dist][rho]["mean"]
            std_error = results[dist][rho]["sem"]
            label = f"ρ = {rho:.2f}" if rho > 0 else "ρ = 0.00 (i.i.d.)"

            axis.plot(rounds, mean_regret, label=label, color=colors[rho_idx], linewidth=1.8)
            axis.fill_between(
                rounds,
                mean_regret - std_error,
                mean_regret + std_error,
                color=colors[rho_idx],
                alpha=0.15,
            )

        axis.set_xlabel("Round (t)", fontsize=11)
        if ax_idx == 0:
            axis.set_ylabel("Mean Cumulative Pseudo-Regret R(t)", fontsize=11)
        axis.set_title(f"{dist.capitalize()} Innovation", fontsize=12)
        axis.legend(title="Correlation ρ", fontsize=9, title_fontsize=9)
        axis.grid(alpha=0.3)

    fig.tight_layout()
    save_path = save_figure(fig, filename, folder=folder, overwrite=True)
    plt.close(fig)
    return fig, save_path


def compare_rho_curves(
    rhos: list[float],
    innovations: list[Literal["gaussian", "uniform", "student_t"]] | None = None,
    dimension: int = 5,
    num_actions: int = 20,
    horizon: int = 10000,
    runs: int = 25,
    confidence_delta: float = 0.05,
    seed: int = 100,
):
    """Legacy interface wrapper for computing and plotting rho curves."""
    if innovations is None:
        innovations = ["gaussian", "student_t"]

    results = compute_all_rho_curves(
        rhos=rhos,
        innovations=innovations,
        dimension=dimension,
        num_actions=num_actions,
        horizon=horizon,
        runs=runs,
        confidence_delta=confidence_delta,
        seed=seed,
    )
    fig, _ = plot_rho_curves(
        results=results,
        rhos=rhos,
        innovations=innovations,
        horizon=horizon,
    )
    return fig, None, results


def _eval_single_sweep_condition(args: tuple):
    """Worker task for parallel rho-sweep evaluation."""
    dist, rho_idx, rho, horizon, runs, dimension, num_actions, seed = args
    problem_rng = np.random.default_rng(seed)
    theta = sample_unit_sphere(problem_rng, count=1, dimension=dimension)[0]
    actions = sample_unit_sphere(problem_rng, count=num_actions, dimension=dimension)

    dist_idx = INNOVATION_SEED_OFFSETS[dist]
    final_regrets = []
    for run in range(runs):
        trial_seed = seed + dist_idx * 1_000_000 + rho_idx * 10_000 + run
        trial_rng = np.random.default_rng(trial_seed)

        agent = LinUCB(d=dimension, confidence_delta=0.05)
        noise_gen = AR1Noise(rho=float(rho), innovation=dist, rng=trial_rng)

        regret = run_linear_bandit_with_noise(
            agent=agent,
            actions=actions,
            theta=theta,
            horizon=horizon,
            noise_gen=noise_gen,
        )
        final_regrets.append(regret[-1])

    mean_val = float(np.mean(final_regrets))
    sem_val = float(np.std(final_regrets, ddof=1) / np.sqrt(runs))
    return dist, rho, mean_val, sem_val


def compare_rho_sweep_innovations(
    rhos: np.ndarray,
    innovations: list[Literal["gaussian", "uniform", "student_t"]] | None = None,
    dimension: int = 5,
    num_actions: int = 20,
    horizon: int = 10000,
    runs: int = 20,
    seed: int = 200,
    folder: str = "Graphs",
    filename: str = "Graph_E_LinUCB_AR1_rho_sweep.png",
):
    """Plot final regret R(T) as a function of rho for all innovation distributions on one plot.

    Args:
        rhos: Array of correlation parameters rho to evaluate.
        innovations: List of innovation types (defaults to Gaussian, Uniform, Student-t).
        dimension: Feature dimension d.
        num_actions: Number of actions K.
        horizon: Horizon T.
        runs: Monte Carlo runs per (rho, innovation) pair.
        seed: Random seed.
        folder: Target directory.
        filename: Target filename.

    Returns:
        figure, axis, sweep_results
    """
    if innovations is None:
        innovations = ["gaussian", "uniform", "student_t"]

    tasks = []
    for dist in innovations:
        for rho_idx, rho in enumerate(rhos):
            tasks.append((dist, rho_idx, float(rho), horizon, runs, dimension, num_actions, seed))

    sweep_results = {dist: {"mean": {}, "sem": {}} for dist in innovations}
    with ProcessPoolExecutor() as executor:
        for dist, rho, mean_val, sem_val in executor.map(_eval_single_sweep_condition, tasks):
            sweep_results[dist]["mean"][rho] = mean_val
            sweep_results[dist]["sem"][rho] = sem_val

    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    markers = {"gaussian": "o", "uniform": "s", "student_t": "^"}
    colors = {"gaussian": "#1f77b4", "uniform": "#2ca02c", "student_t": "#d62728"}

    for dist in innovations:
        mean_list = [sweep_results[dist]["mean"][float(r)] for r in rhos]
        sem_list = [sweep_results[dist]["sem"][float(r)] for r in rhos]

        for r, m, s in zip(rhos, mean_list, sem_list):
            print(f"  [{dist.capitalize()}] ρ={r:0.2f} -> Final Regret: {m:.2f} ± {s:.2f}")

        axis.errorbar(
            rhos,
            mean_list,
            yerr=sem_list,
            marker=markers.get(dist, "o"),
            color=colors.get(dist, None),
            linewidth=1.8,
            capsize=3,
            label=f"{dist.capitalize()} innovation",
        )

    axis.set_xlabel("Autocorrelation parameter ρ", fontsize=11)
    axis.set_ylabel(f"Final cumulative pseudo-regret R({horizon:,})", fontsize=11)
    axis.set_title(
        f"LinUCB Regret Degradation vs. Temporal Correlation ρ (d={dimension}, K={num_actions})",
        fontsize=12,
    )
    axis.legend(fontsize=10)
    axis.grid(alpha=0.3)
    figure.tight_layout()

    save_figure(figure, filename, folder=folder, overwrite=True)
    plt.close(figure)
    return figure, axis, sweep_results


if __name__ == "__main__":
    HORIZON = 10000
    RHOS = [0.0, 0.3, 0.6, 0.8, 0.95]
    ALL_INNOVATIONS = ["gaussian", "uniform", "student_t"]

    print("=" * 70)
    print(f"Running Experiment 1: Cumulative Regret Curves (Horizon={HORIZON:,})")
    print("=" * 70)

    # Compute regret curves for all three innovations in parallel
    curve_results = compute_all_rho_curves(
        rhos=RHOS,
        innovations=ALL_INNOVATIONS,
        dimension=5,
        num_actions=20,
        horizon=HORIZON,
        runs=25,
        seed=100,
    )

    # Print summary statistics
    for dist in ALL_INNOVATIONS:
        print(f"\n[{dist.capitalize()} Innovations]")
        for rho in RHOS:
            mean_final = curve_results[dist][rho]["mean"][-1]
            sem_final = curve_results[dist][rho]["sem"][-1]
            print(f"  ρ={rho:0.2f} -> Final Regret R({HORIZON:,}): {mean_final:.2f} ± {sem_final:.2f}")

    # 1. Main Graph D (2 subplots: Gaussian, Student-t) -> Graphs/
    print("\nGenerating Graph D (Main, 2-panel: Gaussian vs Student-t)...")
    plot_rho_curves(
        results=curve_results,
        rhos=RHOS,
        innovations=["gaussian", "student_t"],
        horizon=HORIZON,
        folder="Graphs",
        filename="Graph_D_LinUCB_AR1_regret_curves.png",
    )

    # 2. Appendix Graph D (3 subplots: Gaussian, Uniform, Student-t) -> Appendix_Graphs/
    print("Generating Graph D (Appendix, 3-panel: Gaussian, Uniform, Student-t)...")
    plot_rho_curves(
        results=curve_results,
        rhos=RHOS,
        innovations=["gaussian", "uniform", "student_t"],
        horizon=HORIZON,
        folder="Appendix_Graphs",
        filename="Graph_D_appendix_LinUCB_AR1_regret_curves.png",
    )

    print("\n" + "=" * 70)
    print(f"Running Experiment 2: Final Regret vs. Detailed ρ Sweep (Horizon={HORIZON:,})")
    print("=" * 70)
    # Fine-grained rho grid (step size 0.05-0.10, with extra density near 1.0)
    RHO_SWEEP = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98
    ])

    # 3. Graph E (All 3 innovation curves in one plot) -> Graphs/
    compare_rho_sweep_innovations(
        rhos=RHO_SWEEP,
        innovations=ALL_INNOVATIONS,
        dimension=5,
        num_actions=20,
        horizon=HORIZON,
        runs=20,
        seed=200,
        folder="Graphs",
        filename="Graph_E_LinUCB_AR1_rho_sweep.png",
    )

    print("\nAll AR(1) benchmarks completed successfully!")
