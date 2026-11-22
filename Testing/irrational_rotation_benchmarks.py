"""Irrational circle rotation restless bandit benchmark: UCB vs. LinUCB.

Evaluates sequential decision-making algorithms when reward dynamics are
stationary and strictly ergodic (via Weyl's Equidistribution Theorem),
but have ZERO MIXING (violating phi-mixing, beta-mixing, and alpha-mixing).

Arms evolve via irrational rotation on [0, 1):
    r_i^(k) = (r_{i-1}^(k) + alpha_k) mod 1

"""

from decimal import Decimal
import matplotlib.pyplot as plt
import numpy as np

from Environment.rotation_env import (
    ALPHA_1,
    ALPHA_2,
    RestlessIrrationalBanditEnv,
    make_default_rotation_arms,
)
from Policies.batched_ucb import BatchedUCB
from Policies.lin_ucb import LinUCB
from Policies.standard_ucb import StandardUCB
from Testing.plot_utils import save_figure

# Canonical standard basis actions in R^2 for LinUCB:
CANONICAL_ACTIONS = np.array([
    [1.0, 0.0],  # Arm 0 (Optimal, stationary mean mu_1 = 0.50)
    [0.0, 1.0],  # Arm 1 (Suboptimal, stationary mean mu_2 = 0.35)
])


def run_trial_standard_ucb(
    env: RestlessIrrationalBanditEnv,
    horizon: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one trial of StandardUCB on the restless irrational rotation environment.

    Returns:
        cumulative_regret: Array of length ``horizon``.
        arm_pulls: Array of shape (horizon,) recording chosen arm at each round.
    """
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
    """Run one trial of LinUCB with canonical basis vectors e1, e2."""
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
    """Run one trial of BatchedUCB with contiguous batch commitments."""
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


def compare_irrational_rotation_policies(
    horizon: int = 10000,
    runs: int = 30,
    seed: int = 42,
    alpha_1: Decimal | str = ALPHA_1,
    alpha_2: Decimal | str = ALPHA_2,
    plot_filename: str = "Graph_E_irrational_rotation_LinUCB_vs_UCB.png",
):
    """Compare StandardUCB, LinUCB, and BatchedUCB on the irrational rotation benchmark."""
    a1 = Decimal(str(alpha_1))
    a2 = Decimal(str(alpha_2))

    print("=" * 70)
    print("Irrational Circle Rotation Benchmark (Ergodic, Non-Mixing)")
    print(f"Horizon T = {horizon:,}, Monte Carlo runs = {runs}")
    print(f"Arm 1: alpha_1 = {a1}, mu_1 = 0.50 (Optimal)")
    print(f"Arm 2: alpha_2 = {a2}, mu_2 = 0.35 (Suboptimal)")
    print(f"Alpha difference |alpha_1 - alpha_2| = {abs(a1 - a2)}")
    print("Suboptimality Gap Delta = 0.15")
    print("=" * 70)

    standard_curves = []
    linucb_curves = []
    batched_curves = []

    for run in range(runs):
        trial_seed = seed + run * 1000

        # Each trial gets fresh arms with independent starting positions r0 ~ U[0, 1]
        env_standard = RestlessIrrationalBanditEnv(
            arms=make_default_rotation_arms(alpha_1=a1, alpha_2=a2),
            seed=trial_seed,
        )
        env_linucb = RestlessIrrationalBanditEnv(
            arms=make_default_rotation_arms(alpha_1=a1, alpha_2=a2),
            seed=trial_seed,
        )
        env_batched = RestlessIrrationalBanditEnv(
            arms=make_default_rotation_arms(alpha_1=a1, alpha_2=a2),
            seed=trial_seed,
        )

        std_reg, _ = run_trial_standard_ucb(env_standard, horizon=horizon)
        lin_reg, _ = run_trial_lin_ucb(env_linucb, horizon=horizon)
        bat_reg, _ = run_trial_batched_ucb(env_batched, batch_length=50, horizon=horizon)

        standard_curves.append(std_reg)
        linucb_curves.append(lin_reg)
        batched_curves.append(bat_reg)

        if (run + 1) % 5 == 0 or (run + 1) == runs:
            print(f"Completed {run + 1}/{runs} trials...")

    # Compute statistics
    def get_stats(curves):
        arr = np.asarray(curves)
        mean = np.mean(arr, axis=0)
        sem = np.std(arr, axis=0, ddof=1) / np.sqrt(runs)
        return mean, sem

    mean_std, sem_std = get_stats(standard_curves)
    mean_lin, sem_lin = get_stats(linucb_curves)
    mean_bat, sem_bat = get_stats(batched_curves)

    print(f"\n--- Summary Results at Horizon T = {horizon:,} ---")
    print(f"Standard UCB: Final Regret = {mean_std[-1]:.2f} ± {sem_std[-1]:.2f}")
    print(f"LinUCB (e1, e2): Final Regret = {mean_lin[-1]:.2f} ± {sem_lin[-1]:.2f}")
    print(f"Batched UCB (ell=50): Final Regret = {mean_bat[-1]:.2f} ± {sem_bat[-1]:.2f}")

    # Plot
    fig, axis = plt.subplots(figsize=(9, 5.5))
    rounds = np.arange(1, horizon + 1)

    axis.plot(rounds, mean_std, label="Standard UCB (i.i.d. assumption)", color="purple")
    axis.fill_between(rounds, mean_std - sem_std, mean_std + sem_std, color="purple", alpha=0.15)

    axis.plot(rounds, mean_lin, label="LinUCB (canonical basis e1, e2)", color="teal")
    axis.fill_between(rounds, mean_lin - sem_lin, mean_lin + sem_lin, color="teal", alpha=0.15)

    axis.plot(rounds, mean_bat, label="Batched UCB (batch length ℓ=50)", color="orange")
    axis.fill_between(rounds, mean_bat - sem_bat, mean_bat + sem_bat, color="orange", alpha=0.15)

    axis.set_xlabel("Round (t)")
    axis.set_ylabel(f"Mean cumulative pseudo-regret R(t)")
    axis.set_title(
        f"Bandits under Non-Mixing Irrational Circle Rotation\n"
        f"Δ=0.15, α1={str(a1)[:8]}..., α2={str(a2)[:8]}..., {runs} trials"
    )
    axis.legend()
    axis.grid(alpha=0.3)
    fig.tight_layout()

    save_path = save_figure(fig, plot_filename)
    return fig, axis, save_path


if __name__ == "__main__":
    # --- Experiment Configuration: change these whenever you want to test new alphas ---
    ALPHA_1 = Decimal("0.153627718381910387219")
    ALPHA_2 = Decimal("0.13882837393947728")
    PLOT_FILENAME = "Graph_E_irrational_rotation_close_alphas.png"

    fig, ax, path = compare_irrational_rotation_policies(
        horizon=10000,
        runs=30,
        seed=42,
        alpha_1=ALPHA_1,
        alpha_2=ALPHA_2,
        plot_filename=PLOT_FILENAME,
    )
    plt.show()
