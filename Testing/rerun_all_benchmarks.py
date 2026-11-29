"""Master reproducible runner for all report & appendix benchmarks.

Regenerates every PNG in Graphs/ and Appendix_Graphs/ in place (exact same
filenames, overwrite=True) using deterministic seeding, and writes complete
exact (mean +/- SE) summary tables to results_tables.md.
"""

from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Environment.rotation_env import ALPHA_1 as DEFAULT_ALPHA_1, ALPHA_2 as DEFAULT_ALPHA_2
from Testing.ar_noise_benchmarks import (
    compare_rho_sweep_innovations,
    compute_all_rho_curves,
    plot_rho_curves,
)
from Testing.binary_rotation_sweep import sweep_binary_rotation_gap
from Testing.irrational_rotation_benchmarks import compare_irrational_rotation_policies
from Testing.linear_benchmarks import compare_gap_sweep, compare_k_sweep
from Testing.main_eval import (
    phi_norm_from_epsilon,
    plot_appendix_figure,
    plot_main_figure,
    run_full_evaluation,
)
from Testing.plot_utils import save_figure


CLOSE_ALPHA_1 = Decimal("0.153627718381910387219")
CLOSE_ALPHA_2 = Decimal("0.13882837393947728")


def fmt_md(mean: float, sem: float) -> str:
    return f"{mean:.2f} ± {sem:.2f}"


def main() -> None:
    summary: dict = {}

    # =========================================================================
    # 1. Graph A (Main + Appendix): Restless Binary Markov Chains
    # =========================================================================
    print("\n" + "=" * 72)
    print("[1/6] Running Graph A: Restless Binary Markov Chains (T=10,000, 100 runs)")
    print("=" * 72)
    epsilons = [0.01, 0.05, 0.10, 0.20, 0.25, 0.49]
    batch_lengths = [25, 50, 100, 200]
    markov_results = run_full_evaluation(
        epsilons=epsilons,
        batch_lengths=batch_lengths,
        horizon=10000,
        runs=100,
        arm_means=[0.30, 0.70],
        optimal_mean=0.70,
        seed=42,
    )
    plot_main_figure(
        markov_results,
        batch_lengths=batch_lengths,
        folder="Graphs",
        filename="Graph_A_main_restless_markov_batched_vs_standard.png",
    )
    plot_appendix_figure(
        markov_results,
        epsilons=epsilons,
        batch_lengths=batch_lengths,
        folder="Appendix_Graphs",
        filename="Graph_A_appendix_restless_markov_batched_vs_standard.png",
    )
    summary["graph_a_markov"] = {}
    for eps in epsilons:
        reg = markov_results[eps]
        row = {
            "phi_norm": phi_norm_from_epsilon(eps),
            "standard": {"mean": float(reg["standard"][-1]), "sem": float(reg["standard_sem"][-1])},
        }
        for ell in batch_lengths:
            row[f"batched_{ell}"] = {
                "mean": float(reg[f"batched_{ell}"][-1]),
                "sem": float(reg[f"batched_{ell}_sem"][-1]),
            }
        summary["graph_a_markov"][f"{eps:.2f}"] = row

    # =========================================================================
    # 2. Graph B & Graph C: Canonical Linear Bandit Baselines
    # =========================================================================
    print("\n" + "=" * 72)
    print("[2/6] Running Graph B & C: Canonical Linear Bandit Baselines")
    print("=" * 72)
    deltas_b = np.round(np.arange(0.05, 1.0, 0.05), 2)
    fig_b, _, ucb_m_b, lin_m_b, ucb_s_b, lin_s_b = compare_gap_sweep(
        deltas=deltas_b,
        horizon=1000,
        runs=200,
        seed=0,
        return_errors=True,
    )
    save_figure(fig_b, "Graph_B_testing_LinUCB_vs_UCB.png", folder="Graphs", overwrite=True)
    plt.close(fig_b)
    summary["graph_b_linear_gap"] = {
        f"{d:.2f}": {
            "ucb": {"mean": float(um), "sem": float(us)},
            "linucb": {"mean": float(lm), "sem": float(ls)},
        }
        for d, um, us, lm, ls in zip(deltas_b, ucb_m_b, ucb_s_b, lin_m_b, lin_s_b)
    }

    k_values_c = np.array([2, 10, 50, 100, 250, 500, 1000])
    fig_c, _, ucb_m_c, lin_m_c, ucb_s_c, lin_s_c = compare_k_sweep(
        k_values=k_values_c,
        dimension=5,
        horizon=5000,
        runs=50,
        seed=0,
        return_errors=True,
    )
    save_figure(fig_c, "Graph_C_testing_LinUCB_sphere.png", folder="Graphs", overwrite=True)
    plt.close(fig_c)
    summary["graph_c_linear_sphere"] = {
        str(int(k)): {
            "ucb": {"mean": float(um), "sem": float(us)},
            "linucb": {"mean": float(lm), "sem": float(ls)},
        }
        for k, um, us, lm, ls in zip(k_values_c, ucb_m_c, ucb_s_c, lin_m_c, lin_s_c)
    }

    # =========================================================================
    # 3. Graph D (Main + Appendix): AR(1) Regret Curves
    # =========================================================================
    print("\n" + "=" * 72)
    print("[3/6] Running Graph D: AR(1) Regret Curves (T=10,000, 25 runs)")
    print("=" * 72)
    rhos_d = [0.0, 0.3, 0.6, 0.8, 0.95]
    all_innovations = ["gaussian", "uniform", "student_t"]
    curve_results = compute_all_rho_curves(
        rhos=rhos_d,
        innovations=all_innovations,
        dimension=5,
        num_actions=20,
        horizon=10000,
        runs=25,
        seed=100,
    )
    plot_rho_curves(
        results=curve_results,
        rhos=rhos_d,
        innovations=["gaussian", "student_t"],
        horizon=10000,
        folder="Graphs",
        filename="Graph_D_LinUCB_AR1_regret_curves.png",
    )
    plot_rho_curves(
        results=curve_results,
        rhos=rhos_d,
        innovations=all_innovations,
        horizon=10000,
        folder="Appendix_Graphs",
        filename="Graph_D_appendix_LinUCB_AR1_regret_curves.png",
    )
    summary["graph_d_ar1_curves"] = {
        f"{rho:.2f}": {
            dist: {
                "mean": float(curve_results[dist][rho]["mean"][-1]),
                "sem": float(curve_results[dist][rho]["sem"][-1]),
            }
            for dist in all_innovations
        }
        for rho in rhos_d
    }

    # =========================================================================
    # 4. Graph E: AR(1) High-Resolution Rho Sweep
    # =========================================================================
    print("\n" + "=" * 72)
    print("[4/6] Running Graph E: AR(1) Rho Sweep (T=10,000, 20 runs)")
    print("=" * 72)
    rho_sweep = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98
    ])
    _, _, sweep_results = compare_rho_sweep_innovations(
        rhos=rho_sweep,
        innovations=all_innovations,
        dimension=5,
        num_actions=20,
        horizon=10000,
        runs=20,
        seed=200,
        folder="Graphs",
        filename="Graph_E_LinUCB_AR1_rho_sweep.png",
    )
    summary["graph_e_ar1_sweep"] = {
        f"{float(rho):.2f}": {
            dist: {
                "mean": float(sweep_results[dist]["mean"][float(rho)]),
                "sem": float(sweep_results[dist]["sem"][float(rho)]),
            }
            for dist in all_innovations
        }
        for rho in rho_sweep
    }

    # =========================================================================
    # 5. Graph F (3 variants): Irrational Circle Rotation (Continuous Uniform)
    # =========================================================================
    print("\n" + "=" * 72)
    print("[5/6] Running Graph F: Irrational Circle Rotation (3 variants, 30 runs)")
    print("=" * 72)
    f_variants = [
        (
            "baseline_disjoint",
            "Graph_F_irrational_rotation_LinUCB_vs_UCB.png",
            DEFAULT_ALPHA_1,
            DEFAULT_ALPHA_2,
            ((0.0, 0.4), (0.6, 1.0)),
            ((0.0, 0.2), (0.4, 0.8)),
        ),
        (
            "close_alphas_disjoint",
            "Graph_F_irrational_rotation_close_alphas.png",
            CLOSE_ALPHA_1,
            CLOSE_ALPHA_2,
            ((0.0, 0.4), (0.6, 1.0)),
            ((0.0, 0.2), (0.4, 0.8)),
        ),
        (
            "overlapping_rewards",
            "Graph_F_irrational_rotation_overlapping_rewards.png",
            CLOSE_ALPHA_1,
            CLOSE_ALPHA_2,
            ((0.0, 0.6), (0.4, 1.0)),
            ((0.0, 0.2), (0.4, 0.8)),
        ),
    ]
    summary["graph_f_rotation_uniform"] = {}
    for key, fname, a1, a2, b1, b2 in f_variants:
        _, _, _, stats = compare_irrational_rotation_policies(
            horizon=10000,
            runs=30,
            seed=42,
            alpha_1=a1,
            alpha_2=a2,
            arm1_bounds=b1,
            arm2_bounds=b2,
            plot_filename=fname,
            overwrite=True,
            return_stats=True,
        )
        summary["graph_f_rotation_uniform"][key] = stats

    # =========================================================================
    # 6. Graph G (2 variants): Pure Binary Rotation Gap Sweep
    # =========================================================================
    print("\n" + "=" * 72)
    print("[6/6] Running Graph G: Pure Binary Rotation Gap Sweep (2 variants, 25 runs)")
    print("=" * 72)
    deltas_g = [0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]
    g_variants = [
        ("baseline", "Graph_G_binary_rotation_delta_sweep.png", DEFAULT_ALPHA_1, DEFAULT_ALPHA_2),
        ("close_alphas", "Graph_G_binary_rotation_close_alphas.png", CLOSE_ALPHA_1, CLOSE_ALPHA_2),
    ]
    summary["graph_g_binary_rotation"] = {}
    for key, fname, a1, a2 in g_variants:
        _, _, res_g, _ = sweep_binary_rotation_gap(
            deltas=deltas_g,
            p_optimal=0.60,
            horizon=10000,
            runs=25,
            seed=42,
            alpha_1=a1,
            alpha_2=a2,
            plot_filename=fname,
        )
        summary["graph_g_binary_rotation"][key] = {
            f"{d:.2f}": {
                "standard": {"mean": float(res_g["Standard UCB"]["mean"][i]), "sem": float(res_g["Standard UCB"]["sem"][i])},
                "linucb": {"mean": float(res_g["LinUCB (e1, e2)"]["mean"][i]), "sem": float(res_g["LinUCB (e1, e2)"]["sem"][i])},
                "batched_50": {"mean": float(res_g["Batched UCB (ℓ=50)"]["mean"][i]), "sem": float(res_g["Batched UCB (ℓ=50)"]["sem"][i])},
            }
            for i, d in enumerate(deltas_g)
        }

    # =========================================================================
    # Save Markdown summary tables
    # =========================================================================
    write_markdown_tables(summary, Path("results_tables.md"))

    print("\n" + "=" * 72)
    print("ALL BENCHMARKS COMPLETED SUCCESSFULLY!")
    print("Saved: results_tables.md")
    print("=" * 72)


def write_markdown_tables(s: dict, path: Path) -> None:
    lines: list[str] = ["# Complete Empirical Summary Tables (Exact Mean ± SE)", ""]

    # Table A
    lines += [
        "## Table 1: Restless Binary Markov Chains (Graph A, $T = 10{,}000$, 100 trials)",
        "",
        "| $\\epsilon$ | $\\|\\phi\\|$ | Standard UCB1 | Batched ($\\ell=25$) | Batched ($\\ell=50$) | Batched ($\\ell=100$) | Batched ($\\ell=200$) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for eps_str, r in s["graph_a_markov"].items():
        lines.append(
            f"| {eps_str} | {r['phi_norm']:.1f} | {fmt_md(**r['standard'])} | "
            f"{fmt_md(**r['batched_25'])} | {fmt_md(**r['batched_50'])} | "
            f"{fmt_md(**r['batched_100'])} | {fmt_md(**r['batched_200'])} |"
        )
    lines.append("")

    # Table B
    lines += [
        "## Table 2: Canonical 2-Arm Linear Benchmark (Graph B, $T = 1{,}000$, 200 trials)",
        "",
        "| $\\Delta$ | Standard UCB1 | LinUCB |",
        "| :---: | :---: | :---: |",
    ]
    for d_str, r in s["graph_b_linear_gap"].items():
        lines.append(f"| {d_str} | {fmt_md(**r['ucb'])} | {fmt_md(**r['linucb'])} |")
    lines.append("")

    # Table C
    lines += [
        "## Table 3: Unit Sphere Action Sweep (Graph C, $d=5$, $T = 5{,}000$, 50 trials)",
        "",
        "| $K$ | Standard UCB1 | LinUCB |",
        "| :---: | :---: | :---: |",
    ]
    for k_str, r in s["graph_c_linear_sphere"].items():
        lines.append(f"| {k_str} | {fmt_md(**r['ucb'])} | {fmt_md(**r['linucb'])} |")
    lines.append("")

    # Table D
    lines += [
        "## Table 4: LinUCB under AR(1) Noise — Regret Curves Final Values (Graph D, $T = 10{,}000$, 25 trials)",
        "",
        "| $\\rho$ | Gaussian $\\mathcal{N}(0,1)$ | Uniform $\\mathcal{U}(-\\sqrt{3},\\sqrt{3})$ | Student-$t$ ($\\nu=5$) |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for rho_str, r in s["graph_d_ar1_curves"].items():
        lines.append(
            f"| {rho_str} | {fmt_md(**r['gaussian'])} | {fmt_md(**r['uniform'])} | {fmt_md(**r['student_t'])} |"
        )
    lines.append("")

    # Table E
    lines += [
        "## Table 5: LinUCB under AR(1) Noise — High-Resolution $\\rho$ Sweep (Graph E, $T = 10{,}000$, 20 trials)",
        "",
        "| $\\rho$ | Gaussian $\\mathcal{N}(0,1)$ | Uniform $\\mathcal{U}(-\\sqrt{3},\\sqrt{3})$ | Student-$t$ ($\\nu=5$) |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for rho_str, r in s["graph_e_ar1_sweep"].items():
        lines.append(
            f"| {rho_str} | {fmt_md(**r['gaussian'])} | {fmt_md(**r['uniform'])} | {fmt_md(**r['student_t'])} |"
        )
    lines.append("")

    # Table F
    lines += [
        "## Table 6: Irrational Circle Rotation — Continuous Uniform Emissions (Graph F, $T = 10{,}000$, 30 trials, $\\Delta=0.15$)",
        "",
        "| Variant | Standard UCB1 | LinUCB ($e_1, e_2$) | Batched UCB ($\\ell=50$) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    labels_f = {
        "baseline_disjoint": "Baseline ($\\alpha_1 \\approx 0.4548, \\alpha_2 \\approx 0.1284$, disjoint)",
        "close_alphas_disjoint": "Close frequencies ($\\alpha_1 \\approx 0.1536, \\alpha_2 \\approx 0.1388$, disjoint)",
        "overlapping_rewards": "Overlapping supports ($\\mathcal{U}_1=[0,0.6], \\mathcal{U}_2=[0.4,1.0]$)",
    }
    for key, r in s["graph_f_rotation_uniform"].items():
        lines.append(
            f"| {labels_f[key]} | {fmt_md(**r['standard'])} | {fmt_md(**r['linucb'])} | {fmt_md(**r['batched_50'])} |"
        )
    lines.append("")

    # Table G
    for key, title in [
        ("baseline", "Table 7a: Pure Binary Rotation Gap Sweep — Baseline Frequencies (Graph G, $T = 10{,}000$, 25 trials)"),
        ("close_alphas", "Table 7b: Pure Binary Rotation Gap Sweep — Close Frequencies (Graph G Appendix, $T = 10{,}000$, 25 trials)"),
    ]:
        lines += [
            f"## {title}",
            "",
            "| $\\Delta$ | Standard UCB1 | LinUCB ($e_1, e_2$) | Batched UCB ($\\ell=50$) |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for d_str, r in s["graph_g_binary_rotation"][key].items():
            lines.append(
                f"| {d_str} | {fmt_md(**r['standard'])} | {fmt_md(**r['linucb'])} | {fmt_md(**r['batched_50'])} |"
            )
        lines.append("")

    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
