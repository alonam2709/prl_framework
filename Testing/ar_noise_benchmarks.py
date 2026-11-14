"""Benchmarks for LinUCB under stationary AR(1) dependent noise.

This benchmark evaluates LinUCB under weakly dependent noise (alpha-mixing
and beta-mixing, non-phi-mixing) to study how temporal correlation and
non-Gaussian innovations affect regret compared to the standard i.i.d. baseline.
"""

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


def compare_rho_curves(
    rhos: list[float],
    innovations: list[Literal["gaussian", "uniform", "student_t"]] | None = None,
    dimension: int = 5,
    num_actions: int = 20,
    horizon: int = 10000,
    runs: int = 30,
    confidence_delta: float = 0.05,
    seed: int = 42,
):
    """Plot cumulative pseudo-regret of LinUCB over rounds for different rho values and innovations.

    Args:
        rhos: List of AR(1) correlation parameters to evaluate (each in (-1, 1)).
        innovations: List of innovation types to compare (defaults to ["gaussian", "student_t"]).
        dimension: Feature dimension d.
        num_actions: Number of actions K on the unit sphere.
        horizon: Number of rounds T (default 10000).
        runs: Number of Monte Carlo trials per (rho, innovation) pair.
        confidence_delta: Failure probability for LinUCB.
        seed: Random seed for reproducibility.

    Returns:
        figure, axes, results: Matplotlib figure, axes array, and results dictionary.
    """
    if innovations is None:
        innovations = ["gaussian", "student_t"]

    for rho in rhos:
        if not (-1.0 < rho < 1.0):
            raise ValueError(f"Every rho must satisfy |rho| < 1. Got: {rho}")
    if runs <= 0 or horizon <= 0:
        raise ValueError("runs and horizon must be positive.")

    problem_rng = np.random.default_rng(seed)
    theta = sample_unit_sphere(problem_rng, count=1, dimension=dimension)[0]
    actions = sample_unit_sphere(problem_rng, count=num_actions, dimension=dimension)

    results = {dist: {} for dist in innovations}
    num_subplots = len(innovations)
    figure, axes = plt.subplots(
        1, num_subplots, figsize=(7.5 * num_subplots, 5.5), sharey=True
    )
    if num_subplots == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(rhos)))

    for ax_idx, (axis, dist) in enumerate(zip(axes, innovations)):
        for rho_idx, rho in enumerate(rhos):
            trial_curves = []
            for run in range(runs):
                trial_seed = seed + hash((dist, rho_idx, run)) % (2**31)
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
            results[dist][rho] = {"mean": mean_regret, "sem": std_error}

            label = f"ρ = {rho:.2f}" if rho > 0 else "ρ = 0.00 (i.i.d.)"
            rounds = np.arange(1, horizon + 1)
            axis.plot(rounds, mean_regret, label=label, color=colors[rho_idx])
            axis.fill_between(
                rounds,
                mean_regret - std_error,
                mean_regret + std_error,
                color=colors[rho_idx],
                alpha=0.15,
            )

        axis.set_xlabel("Round (t)")
        if ax_idx == 0:
            axis.set_ylabel(f"Mean cumulative pseudo-regret R(t)")
        axis.set_title(f"{dist.capitalize()} Innovation")
        axis.legend(title="Correlation ρ")
        axis.grid(alpha=0.3)

    figure.suptitle(
        f"LinUCB Regret Curves (Horizon T={horizon:,}, d={dimension}, K={num_actions}, {runs} trials)",
        fontsize=13,
    )
    figure.tight_layout()
    return figure, axes, results


def compare_rho_sweep_innovations(
    rhos: np.ndarray,
    innovations: list[Literal["gaussian", "uniform", "student_t"]] | None = None,
    dimension: int = 5,
    num_actions: int = 20,
    horizon: int = 10000,
    runs: int = 30,
    seed: int = 42,
):
    """Plot final regret R(T) as a function of rho for multiple innovation distributions.

    Args:
        rhos: Array of correlation parameters rho to evaluate.
        innovations: List of innovation types (defaults to Gaussian and Student-t).
        dimension: Feature dimension d.
        num_actions: Number of actions K.
        horizon: Horizon T.
        runs: Monte Carlo runs per (rho, innovation) pair.
        seed: Random seed.

    Returns:
        figure, axis, sweep_results
    """
    if innovations is None:
        innovations = ["gaussian", "student_t"]

    problem_rng = np.random.default_rng(seed)
    theta = sample_unit_sphere(problem_rng, count=1, dimension=dimension)[0]
    actions = sample_unit_sphere(problem_rng, count=num_actions, dimension=dimension)

    sweep_results = {dist: {"mean": [], "sem": []} for dist in innovations}
    figure, axis = plt.subplots(figsize=(8, 5))

    markers = {"gaussian": "o", "uniform": "s", "student_t": "^"}

    for dist in innovations:
        for rho_idx, rho in enumerate(rhos):
            final_regrets = []
            for run in range(runs):
                trial_seed = seed + hash((dist, rho_idx, run)) % (2**31)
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

            mean_val = np.mean(final_regrets)
            sem_val = np.std(final_regrets, ddof=1) / np.sqrt(runs)
            sweep_results[dist]["mean"].append(mean_val)
            sweep_results[dist]["sem"].append(sem_val)
            print(f"  [{dist.capitalize()}] ρ={rho:0.2f} -> Final Regret: {mean_val:.2f} ± {sem_val:.2f}")

        axis.errorbar(
            rhos,
            sweep_results[dist]["mean"],
            yerr=sweep_results[dist]["sem"],
            marker=markers.get(dist, "o"),
            capsize=3,
            label=f"{dist.capitalize()} innovation",
        )

    axis.set_xlabel("Autocorrelation parameter ρ")
    axis.set_ylabel(f"Final cumulative pseudo-regret R({horizon})")
    axis.set_title(
        f"LinUCB Regret Degradation vs. Temporal Correlation ρ\n"
        f"d={dimension}, K={num_actions}, {runs} trials per point"
    )
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure, axis, sweep_results


if __name__ == "__main__":
    HORIZON = 10000  # Extended to 10,000 rounds
    INNOVATIONS = ["gaussian", "student_t"]

    print("=" * 60)
    print(f"Running Experiment 1: Cumulative Regret Curves (Horizon={HORIZON:,})")
    print("=" * 60)
    RHOS = [0.0, 0.3, 0.6, 0.8, 0.95]
    fig1, _, results1 = compare_rho_curves(
        rhos=RHOS,
        innovations=INNOVATIONS,
        dimension=5,
        num_actions=20,
        horizon=HORIZON,
        runs=25,
        seed=100,
    )
    for dist in INNOVATIONS:
        print(f"\n[{dist.capitalize()} Innovations]")
        for rho in RHOS:
            mean_final = results1[dist][rho]["mean"][-1]
            sem_final = results1[dist][rho]["sem"][-1]
            print(f"  ρ={rho:0.2f} -> Final Regret R({HORIZON:,}): {mean_final:.2f} ± {sem_final:.2f}")

    print("\n")
    save_figure(fig1, "Graph_C_LinUCB_AR1_regret_curves.png")

    print("\n" + "=" * 60)
    print(f"Running Experiment 2: Final Regret vs. Detailed ρ Sweep (Horizon={HORIZON:,})")
    print("=" * 60)
    # Fine-grained rho grid (step size 0.05-0.10, with extra density near 1.0)
    RHO_SWEEP = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98
    ])
    fig2, _, results2 = compare_rho_sweep_innovations(
        rhos=RHO_SWEEP,
        innovations=INNOVATIONS,
        dimension=5,
        num_actions=20,
        horizon=HORIZON,
        runs=20,
        seed=200,
    )
    print("\n")
    save_figure(fig2, "Graph_D_LinUCB_AR1_rho_sweep.png")

    print("\nBenchmark completed successfully!")
    plt.show()
