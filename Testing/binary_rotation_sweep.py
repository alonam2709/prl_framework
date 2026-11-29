"""Benchmark for restless binary bandits driven by irrational circle rotations.

Sweeps the suboptimality gap Delta in [0.02, 0.50] under pure binary rewards
Y_t in {0.0, 1.0} generated via indicator functions on the rotation phase:
    Y_t = 1.0 if r_t < p else 0.0
By Weyl's Equidistribution Theorem, the stationary mean is analytically mu = p
with zero random uniform distribution noise.
"""

from decimal import Decimal
import matplotlib.pyplot as plt
import numpy as np

from Environment.rotation_env import (
    ALPHA_1,
    ALPHA_2,
    BinaryIrrationalRotationArm,
    RestlessIrrationalBanditEnv,
    make_binary_rotation_arms,
)
from Policies.batched_ucb import BatchedUCB
from Policies.lin_ucb import LinUCB
from Policies.standard_ucb import StandardUCB
from Testing.plot_utils import save_figure

CANONICAL_ACTIONS = np.eye(2)


def run_trial_standard_ucb(
    env: RestlessIrrationalBanditEnv,
    horizon: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    agent = StandardUCB(k=env.k)
    cumulative_regret = np.zeros(horizon)
    arm_pulls = np.zeros(horizon, dtype=int)
    total_regret = 0.0

    for t in range(horizon):
        arm = agent.select_arm()
        reward = env.step(chosen_arm=arm)
        agent.update(arm, reward)

        total_regret += env.optimal_mean - env.arm_means[arm]
        cumulative_regret[t] = total_regret
        arm_pulls[t] = arm

    return cumulative_regret, arm_pulls


def run_trial_lin_ucb(
    env: RestlessIrrationalBanditEnv,
    actions: np.ndarray = CANONICAL_ACTIONS,
    horizon: int = 10000,
    confidence_delta: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    agent = LinUCB(d=2, confidence_delta=confidence_delta)
    cumulative_regret = np.zeros(horizon)
    arm_pulls = np.zeros(horizon, dtype=int)
    total_regret = 0.0

    for t in range(horizon):
        arm = agent.select_action(actions)
        action = actions[arm]
        reward = env.step(chosen_arm=arm)
        agent.update(action, reward)

        total_regret += env.optimal_mean - env.arm_means[arm]
        cumulative_regret[t] = total_regret
        arm_pulls[t] = arm

    return cumulative_regret, arm_pulls


def run_trial_batched_ucb(
    env: RestlessIrrationalBanditEnv,
    batch_length: int = 50,
    phi_norm: float = 1.0,
    horizon: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    agent = BatchedUCB(k=env.k, batch_length=batch_length, phi_norm=phi_norm)
    cumulative_regret = np.zeros(horizon)
    arm_pulls = np.zeros(horizon, dtype=int)
    total_regret = 0.0

    for t in range(horizon):
        arm = agent.select_arm()
        reward = env.step(chosen_arm=arm)
        agent.update(arm, reward)

        total_regret += env.optimal_mean - env.arm_means[arm]
        cumulative_regret[t] = total_regret
        arm_pulls[t] = arm

    return cumulative_regret, arm_pulls


def sweep_binary_rotation_gap(
    deltas: list[float] | None = None,
    p_optimal: float = 0.60,
    horizon: int = 10000,
    runs: int = 25,
    seed: int = 42,
    alpha_1: Decimal | str = ALPHA_1,
    alpha_2: Decimal | str = ALPHA_2,
    plot_filename: str = "Graph_G_binary_rotation_delta_sweep.png",
):
    """Sweep suboptimality gap Delta across binary irrational rotation bandits.

    Args:
        deltas: List of suboptimality gaps Delta = mu_1 - mu_2.
        p_optimal: Target threshold for the optimal arm (Arm 0).
        horizon: Horizon T.
        runs: Monte Carlo trials per gap Delta.
        seed: Random seed.
        alpha_1: Rotation frequency of optimal Arm 0.
        alpha_2: Rotation frequency of suboptimal Arm 1.
        plot_filename: Target filename for the saved figure.
    """
    if deltas is None:
        deltas = [0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]

    a1 = Decimal(str(alpha_1))
    a2 = Decimal(str(alpha_2))

    print("=" * 70)
    print("Pure Binary Restless Bandit (Irrational Rotation Dynamics)")
    print(f"Sweeping Suboptimality Gap Δ across: {deltas}")
    print(f"Optimal Arm p1 = {p_optimal}, Horizon T = {horizon:,}, Runs = {runs}")
    print(f"alpha_1 = {a1}, alpha_2 = {a2} (Diff: {abs(a1 - a2)})")
    print("Rewards: Deterministic Binary Indicator Y_t = 1(r_t < p)")
    print("=" * 70)

    policies = ["Standard UCB", "LinUCB (e1, e2)", "Batched UCB (ℓ=50)"]
    results = {
        pol: {"mean": [], "sem": [], "curves_by_delta": {}}
        for pol in policies
    }

    for d_idx, delta in enumerate(deltas):
        std_final = []
        lin_final = []
        bat_final = []

        std_traj_list = []
        lin_traj_list = []
        bat_traj_list = []

        for run in range(runs):
            trial_seed = seed + d_idx * 10000 + run * 37

            env_std = RestlessIrrationalBanditEnv(
                arms=make_binary_rotation_arms(
                    delta=delta, p_optimal=p_optimal, rng=np.random.default_rng(trial_seed), alpha_1=a1, alpha_2=a2
                ),
                seed=trial_seed,
            )
            env_lin = RestlessIrrationalBanditEnv(
                arms=make_binary_rotation_arms(
                    delta=delta, p_optimal=p_optimal, rng=np.random.default_rng(trial_seed), alpha_1=a1, alpha_2=a2
                ),
                seed=trial_seed,
            )
            env_bat = RestlessIrrationalBanditEnv(
                arms=make_binary_rotation_arms(
                    delta=delta, p_optimal=p_optimal, rng=np.random.default_rng(trial_seed), alpha_1=a1, alpha_2=a2
                ),
                seed=trial_seed,
            )

            std_reg, _ = run_trial_standard_ucb(env_std, horizon=horizon)
            lin_reg, _ = run_trial_lin_ucb(env_lin, horizon=horizon)
            bat_reg, _ = run_trial_batched_ucb(env_bat, batch_length=50, horizon=horizon)

            std_final.append(std_reg[-1])
            lin_final.append(lin_reg[-1])
            bat_final.append(bat_reg[-1])

            std_traj_list.append(std_reg)
            lin_traj_list.append(lin_reg)
            bat_traj_list.append(bat_reg)

        for pol_name, final_arr, traj_list in [
            ("Standard UCB", std_final, std_traj_list),
            ("LinUCB (e1, e2)", lin_final, lin_traj_list),
            ("Batched UCB (ℓ=50)", bat_final, bat_traj_list),
        ]:
            m = float(np.mean(final_arr))
            s = float(np.std(final_arr, ddof=1) / np.sqrt(runs))
            results[pol_name]["mean"].append(m)
            results[pol_name]["sem"].append(s)
            results[pol_name]["curves_by_delta"][delta] = np.mean(traj_list, axis=0)

        print(
            f"Δ = {delta:0.2f} (μ2 = {p_optimal - delta:0.2f}) | "
            f"Std UCB: {results['Standard UCB']['mean'][-1]:6.1f} ± {results['Standard UCB']['sem'][-1]:4.1f} | "
            f"LinUCB: {results['LinUCB (e1, e2)']['mean'][-1]:6.1f} ± {results['LinUCB (e1, e2)']['sem'][-1]:4.1f} | "
            f"Batched: {results['Batched UCB (ℓ=50)']['mean'][-1]:6.1f} ± {results['Batched UCB (ℓ=50)']['sem'][-1]:4.1f}"
        )

    # Visualization: 2 Subplots (Final Regret vs Delta, and Regret over Time)
    fig, (ax_sweep, ax_traj) = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = {
        "Standard UCB": "#7E22CE",      # Purple
        "LinUCB (e1, e2)": "#0D9488",    # Teal
        "Batched UCB (ℓ=50)": "#EA580C", # Orange
    }
    markers = {
        "Standard UCB": "o",
        "LinUCB (e1, e2)": "s",
        "Batched UCB (ℓ=50)": "^",
    }

    # Left Subplot: Final Regret vs Delta
    for pol in policies:
        ax_sweep.errorbar(
            deltas,
            results[pol]["mean"],
            yerr=results[pol]["sem"],
            label=pol,
            color=colors[pol],
            marker=markers[pol],
            capsize=4,
            linewidth=2,
        )

    ax_sweep.set_xlabel("Suboptimality Gap Δ", fontsize=11)
    ax_sweep.set_ylabel(f"Final Cumulative Regret R({horizon:,})", fontsize=11)
    ax_sweep.set_title("Regret Scaling vs. Gap Δ (Pure Binary Rewards)", fontsize=12)
    ax_sweep.grid(alpha=0.3)
    ax_sweep.legend()

    # Right Subplot: Regret trajectories over time for selected small vs large gaps
    rounds = np.arange(1, horizon + 1)
    sample_gaps = [0.05, 0.25]
    line_styles = {0.05: "--", 0.25: "-"}

    for delta in sample_gaps:
        if delta in deltas:
            for pol in policies:
                curve = results[pol]["curves_by_delta"][delta]
                ax_traj.plot(
                    rounds,
                    curve,
                    label=f"{pol} (Δ={delta})",
                    color=colors[pol],
                    linestyle=line_styles[delta],
                    alpha=0.85,
                )

    ax_traj.set_xlabel("Round (t)", fontsize=11)
    ax_traj.set_ylabel("Cumulative Pseudo-Regret R(t)", fontsize=11)
    ax_traj.set_title("Regret Trajectories for Small (Δ=0.05) vs Large (Δ=0.25) Gaps", fontsize=12)
    ax_traj.grid(alpha=0.3)
    ax_traj.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    save_path = save_figure(fig, plot_filename, overwrite=True)
    plt.close(fig)
    return fig, (ax_sweep, ax_traj), results, save_path


if __name__ == "__main__":
    # --- Experiment Configuration: change these whenever you want to test new alphas ---
    ALPHA_1 = Decimal("0.153627718381910387219")
    ALPHA_2 = Decimal("0.13882837393947728")
    PLOT_FILENAME = "Graph_G_binary_rotation_close_alphas.png"

    fig, axes, res, path = sweep_binary_rotation_gap(
        deltas=[0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50],
        p_optimal=0.60,
        horizon=10000,
        runs=25,
        seed=42,
        alpha_1=ALPHA_1,
        alpha_2=ALPHA_2,
        plot_filename=PLOT_FILENAME,
    )
    plt.show()
