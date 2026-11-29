# PRL Framework: Multi-Armed and Linear Bandits Under Dependent Processes

A modular research framework for studying sequential decision-making algorithms (Multi-Armed Bandits and Linear Contextual Bandits) under **non-i.i.d., dependent, and weakly mixing reward environments**.

This repository investigates theoretical and empirical performance when reward generation violates classical independence assumptions, focusing on:
1. **Restless Markovian Bandits** governed by $\phi$-mixing processes .
2. **Linear Bandits (LinUCB)** operating under temporally correlated AR(1) noise satisfying weaker mixing conditions ($\alpha$-mixing, $\beta$-mixing, non-$\phi$-mixing) and heavy-tailed innovations.

---

## Table of Contents
- [Project Overview & Research Questions](#project-overview--research-questions)
- [Repository Structure](#repository-structure)
- [Core Modules](#core-modules)
  - [1. Policies (`Policies/`)](#1-policies-policies)
  - [2. Environments & Noise Processes (`Environment/`)](#2-environments--noise-processes-environment)
  - [3. Benchmarks & Evaluation (`Testing/`)](#3-benchmarks--evaluation-testing)
  - [4. Test Suite (`tests/`)](#4-test-suite-tests)
- [Experimental Results & Generated Graphs (`Graphs/`)](#experimental-results--generated-graphs-graphs)
- [Installation & Quickstart](#installation--quickstart)
- [Running Benchmarks & Tests](#running-benchmarks--tests)

---

## Project Overview & Research Questions

Standard bandit theory relies heavily on independent and identically distributed (i.i.d.) observations or martingale difference sequences. Real-world systems exhibit temporal memory.

This framework investigates:
- **$\phi$-Mixing Restless Bandits**
- **LinUCB under Weaker Mixing Conditions**

---

## Repository Structure

```text
prl_framework/
├── Environment/                # Stochastic processes & bandit environments
│   ├── __init__.py             # Package exports
│   ├── enviroments.py          # DeterministicArm, BinaryMarkovArm, RestlessBanditEnv
│   ├── noise.py                # AR1Noise generator and adaptive burn-in calculation
│   └── rotation_env.py         # Irrational circle rotation restless environment (Decimal precision)
├── Policies/                   # Sequential decision-making policies
│   ├── __init__.py             # Package exports
│   ├── standard_ucb.py         # Standard UCB1 (i.i.d. baseline)
│   ├── batched_ucb.py          # Batched UCB with concentration bonuses for phi-mixing
│   └── lin_ucb.py              # LinUCB with Sherman-Morrison rank-1 updates
├── Testing/                    # Simulation scripts and benchmark suites
│   ├── __init__.py
│   ├── simulation.py           # Core simulation harness for restless trials
│   ├── main_eval.py            # Restless Markov bandit evaluation (Batched vs. Standard UCB)
│   ├── linear_benchmarks.py    # Canonical linear bandit benchmarks (UCB vs. LinUCB)
│   ├── ar_noise_benchmarks.py  # LinUCB under AR(1) dependent noise (curves & rho-sweep)
│   ├── irrational_rotation_benchmarks.py # Non-mixing irrational rotation evaluation
│   ├── binary_rotation_sweep.py # Pure binary restless bandits & suboptimality gap sweep
│   ├── rerun_all_benchmarks.py # Deterministic master runner for all figures & summary tables
│   └── plot_utils.py           # Collision-safe figure saving utility to Graphs/
├── Graphs/                     # Primary report figures
│   ├── Graph_A_main_restless_markov_batched_vs_standard.png # Side-by-side 1x2 (slow vs fast mixing)
│   ├── Graph_B_testing_LinUCB_vs_UCB.png
│   ├── Graph_C_testing_LinUCB_sphere.png
│   ├── Graph_D_LinUCB_AR1_regret_curves.png
│   ├── Graph_E_LinUCB_AR1_rho_sweep.png
│   ├── Graph_F_irrational_rotation_LinUCB_vs_UCB.png
│   └── Graph_G_binary_rotation_delta_sweep.png
├── Appendix_Graphs/            # Appendix parameter sweeps and full grid figures
│   ├── Graph_A_appendix_restless_markov_batched_vs_standard.png # Full 3x2 sweep grid
│   └── Graph_D_appendix_LinUCB_AR1_regret_curves.png # 3-panel regret curves (Gaussian, Uniform, Student-t)
├── tests/                      # Automated unit test suite
│   ├── test_ucb_policies.py    # Unit tests for StandardUCB and BatchedUCB
│   ├── test_noise.py           # Unit tests for AR1Noise and stationarity
│   └── test_rotation_env.py    # Unit tests for irrational rotation & Weyl equidistribution
├── notes.txt                   
├── requirements.txt            # Python environment dependencies
└── README.md                   # Project documentation
```

---

## Core Modules

### 1. Policies (`Policies/`)

- **`StandardUCB`** ([`Policies/standard_ucb.py`](Policies/standard_ucb.py)):
  - Classic UCB1 algorithm (Auer et al., 2002) for $K$-armed bandits.
  - Computes empirical arm means and adds an exploration bonus: $\sqrt{\frac{2 \ln t}{N_i(t)}}$.
  - Includes robust input validation, unpulled-arm safety, and error checking.

- **`BatchedUCB`** ([`Policies/batched_ucb.py`](Policies/batched_ucb.py)):
  - Designed for dependent, $\phi$-mixing reward streams.
  - Commits to playing the chosen arm for a contiguous block of length $\ell$ before re-evaluating, reducing dependency across decisions.
  - Updates estimates only at batch boundaries using the mean of completed batch means.

- **`LinUCB`** ([`Policies/lin_ucb.py`](Policies/lin_ucb.py)):
  - Ridge-regression contextual linear bandit policy (Lattimore & Szepesvári, Ch. 19).
  - Maintains design matrix $V_t = \lambda I_d + \sum_{s=1}^t A_s A_s^\top$ and cumulative response $b_t = \sum_{s=1}^t A_s X_s$.
  - Uses the **Sherman-Morrison formula** to update $V_t^{-1}$ recursively in $\mathcal{O}(d^2)$ time per step instead of $\mathcal{O}(d^3)$ matrix inversion.
  - Supports both constant exploration $\alpha \|a\|_{V^{-1}}$ and theoretical time-dependent confidence radii $\sqrt{\beta_t} \|a\|_{V^{-1}}$.

---

### 2. Environments & Noise Processes (`Environment/`)

- **`DeterministicArm` & `BinaryMarkovArm`** ([`Environment/enviroments.py`](Environment/enviroments.py)):
  - `BinaryMarkovArm`: Symmetric 2-state Markov chain with transition probability $\epsilon$. In the sticky regime ($0 < \epsilon < 0.5$), the second eigenvalue is $\lambda_2 = 1 - 2\epsilon$, yielding geometric $\phi$-mixing with norm $\|\phi\| = \frac{1 - 2\epsilon}{2\epsilon}$.
  - `RestlessBanditEnv`: Multi-armed bandit wrapper where *all* arms step forward in time simultaneously regardless of which arm was chosen.

- **`AR1Noise`** ([`Environment/noise.py`](Environment/noise.py)):
  - Stationary Auto-Regressive process of order 1:
    $$X_t = \rho X_{t-1} + \sqrt{1 - \rho^2} \epsilon_t$$
  - Normalized by $\sqrt{1 - \rho^2}$ to ensure $\mathrm{Var}(X_t) = 1.0$ across all $\rho \in (-1, 1)$, isolating correlation effects from noise variance.
  - Supports multiple zero-mean, unit-variance innovation distributions:
    - `"gaussian"`: $\mathcal{N}(0, 1)$.
    - `"uniform"`: $\mathcal{U}(-\sqrt{3}, \sqrt{3})$.
    - `"student_t"`: Heavy-tailed Student-$t$ ($\nu=5$, standardized by $\sqrt{\nu / (\nu - 2)}$).
  - **`compute_burn_in(rho, tol)`**: Dynamically computes the exact burn-in steps $k \ge \frac{\ln(\text{tol})}{\ln(|\rho|)}$ required to decay initialization transients below $10^{-6}$.

- **`IrrationalRotationArm`, `BinaryIrrationalRotationArm` & `RestlessIrrationalBanditEnv`** ([`Environment/rotation_env.py`](Environment/rotation_env.py)):
  - Restless 2-armed bandit driven by irrational circle rotations: $r_i^{(k)} = (r_{i-1}^{(k)} + \alpha_k) \bmod 1$.
  - Uses full 22-digit precision via `decimal.Decimal` ($\alpha_1 = 0.4547548451289368361836, \alpha_2 = 0.128352183512653127863$).
  - Evaluates ergodic, stationary environments with **zero mixing decay**.
  - **`BinaryIrrationalRotationArm`**: Generates pure binary rewards $Y_t \in \{0.0, 1.0\}$ via indicator function $Y_t = \mathbb{I}(r_t < p)$ with zero uniform noise, whose stationary mean is analytically $\mu = p$ by Weyl's Equidistribution Theorem.
  - **`make_binary_rotation_arms(delta, p_optimal)`**: Helper creating a 2-arm binary restless bandit with exact analytical gap $\Delta = \mu_1 - \mu_2$.

---

### 3. Benchmarks & Evaluation (`Testing/`)

- **`Testing/binary_rotation_sweep.py`**:
  - Sweeps the suboptimality gap $\Delta \in [0.02, 0.50]$ under pure binary observations $Y_t \in \{0.0, 1.0\}$.
  - Evaluates Standard UCB, LinUCB ($e_1, e_2$), and Batched UCB ($\ell=50$) across 25 Monte Carlo runs per gap.
  - Produces a 2-panel figure: Final Regret $R(T)$ vs. Gap $\Delta$ and regret trajectories $R(t)$ over time.

- **`Testing/ar_noise_benchmarks.py`**:
  - Investigates LinUCB under stationary AR(1) dependent noise across Gaussian, Uniform, and Student-$t$ innovations.
  - **Experiment 1 (`compute_all_rho_curves`)**: Traces cumulative pseudo-regret $R(t)$ over $T = 10{,}000$ rounds for $\rho \in [0.0, 0.3, 0.6, 0.8, 0.95]$.
    - Generates **Main Graph D (`Graphs/Graph_D_LinUCB_AR1_regret_curves.png`)**: 2-panel comparison (Gaussian vs. Student-$t$).
    - Generates **Appendix Graph D (`Appendix_Graphs/Graph_D_appendix_LinUCB_AR1_regret_curves.png`)**: 3-panel comparison including Uniform innovations.
  - **Experiment 2 (`compare_rho_sweep_innovations`)**: High-resolution 14-point sweep of $\rho \in [0.0, 0.98]$ plotting final regret $R(10{,}000)$ with standard error bars.
    - Generates **Graph E (`Graphs/Graph_E_LinUCB_AR1_rho_sweep.png`)**: Single comprehensive plot overlaying all three innovation distributions (Gaussian, Uniform, Student-$t$).

- **`Testing/linear_benchmarks.py`**:
  - Baseline linear bandit evaluations reproducing Chapter 19 benchmarks.
  - `compare_ucb_linucb`: Standard UCB vs. LinUCB cumulative regret over time.
  - `compare_gap_sweep`: Final regret across varying suboptimality gaps $\Delta$.
  - `compare_k_sweep`: Final regret across action set sizes $K \in [2, 10, 50, 100, 250, 500, 1000]$ on a 5D unit sphere.

- **`Testing/main_eval.py`**:
  - Monte Carlo evaluation of `StandardUCB` versus `BatchedUCB` in restless Markov environments across 6 geometric mixing regimes $\epsilon \in [0.01, 0.49]$ and batch lengths $\ell \in [25, 50, 100, 200]$.
  - Arms feature deceptive initial states ($\mu_0 = 0.30$ initialized in state 1; $\mu_1 = 0.70$ initialized in state 0) to expose Standard UCB's vulnerability under slow mixing.
  - Automatically generates:
    1. **Main Report Figure (`Graphs/Graph_A_main_restless_markov_batched_vs_standard.png`)**: A clean $1 \times 2$ side-by-side comparison of extreme regimes (slow mixing $\epsilon = 0.01, \|\phi\| = 99.0$ vs. fast mixing $\epsilon = 0.49, \|\phi\| = 1.0$).
    2. **Appendix Figure (`Appendix_Graphs/Graph_A_appendix_restless_markov_batched_vs_standard.png`)**: A full $3 \times 2$ grid covering all six evaluated regimes $\epsilon \in [0.01, 0.05, 0.10, 0.20, 0.25, 0.49]$.

- **`Testing/irrational_rotation_benchmarks.py`**:
  - Compares StandardUCB, LinUCB (canonical basis $e_1, e_2$), and BatchedUCB on the non-mixing irrational circle rotation benchmark.
  - Generates cumulative pseudo-regret trajectories over $T = 10{,}000$ rounds.

- **`Testing/plot_utils.py`**:
  - Safe plotting utility that automatically saves figures to `Graphs/` and generates non-colliding filenames (e.g., `Graph_C_1.png`) so existing experimental outputs are never overwritten.

---

### 4. Test Suite (`tests/`)

Unit tests implemented using Python's built-in `unittest` framework:
- **`tests/test_ucb_policies.py`**: Tests `StandardUCB` and `BatchedUCB` initialization, batch commitments, running mean updates, and parameter validation.
- **`tests/test_noise.py`**: Verifies `AR1Noise` stationarity ($\mathbb{E}[X] \approx 0, \mathrm{Var}(X) \approx 1$), lag-1 sample autocorrelation ($\mathrm{Corr}(X_t, X_{t+1}) \approx \rho$), adaptive burn-in formulas, seed reproducibility, and error handling.
- **`tests/test_rotation_env.py`**: Verifies 22-digit precision for $\alpha_1, \alpha_2$, Weyl's Equidistribution Theorem ($50\%$ duty cycle in $[0, 0.5]$), stationary means, and simultaneous restless arm evolution.

---

## Experimental Results & Generated Graphs (`Graphs/`)

All generated visual artifacts are stored in the [`Graphs/`](Graphs/) directory:

| Artifact | Benchmark Description | Key Research Finding |
| :--- | :--- | :--- |
| **`Graph_A_main_restless_markov_batched_vs_standard.png`** (Main, Side-by-Side $1 \times 2$) | Restless Markov Bandits ($\phi$-Mixing): Extreme Regimes ($\epsilon=0.01$ vs. $\epsilon=0.49$) | Exposes Standard UCB's vulnerability to sticky initial states under slow mixing ($\epsilon=0.01, \|\phi\|=99$), where regret reaches $403.31 \pm 30.39$, versus rapid recovery under fast mixing ($\epsilon=0.49, \|\phi\|=1, R(T) = 71.68 \pm 2.20$). |
| **`Appendix_Graphs/Graph_A_appendix_restless_markov_batched_vs_standard.png`** (Appendix, Full $3 \times 2$ Grid) | Restless Markov Bandits: Complete Parameter Sweep across $\epsilon \in [0.01, 0.49]$ | Full progression across intermediate mixing rates ($\epsilon \in \{0.01, 0.05, 0.10, 0.20, 0.25, 0.49\}$), highlighting the trade-off between contiguous batch commitment and Rio bonus over-conservatism. |
| **`Graph_B_testing_LinUCB_vs_UCB.png`** | 2-Arm Canonical Linear Benchmark | Establishes the baseline regret curves under standard i.i.d. Gaussian noise. |
| **`Graph_C_testing_LinUCB_sphere.png`** | Spherical Action Sweep ($d=5, K \le 1000$) | Confirms LinUCB scales with feature dimension $d$ rather than action count $K$, outperforming standard UCB as $K$ grows large. |
| **`Graph_D_LinUCB_AR1_regret_curves.png`** (Main, 2-panel) | LinUCB Regret Curves over $T=10{,}000$ (Gaussian vs. Student-$t$) | Sublinear regret persists across all $\rho \le 0.95$. Shaded confidence bands widen significantly at $\rho = 0.95$ due to persistent correlated noise. |
| **`Appendix_Graphs/Graph_D_appendix_LinUCB_AR1_regret_curves.png`** (Appendix, 3-panel) | LinUCB Regret Curves with Uniform Innovations | Extends Graph D to bounded Uniform innovations, showing similar robustness across correlation levels. |
| **`Graph_E_LinUCB_AR1_rho_sweep.png`** | Regret Breakdown vs. Correlation $\rho \in [0.0, 0.98]$ (All 3 Innovations) | **Two-phase transition**: Regret is stable for $\rho \in [0.0, 0.80]$, followed by a sharp degradation for $\rho > 0.85$ as the effective sample size collapses ($N_{\text{eff}} \approx N \frac{1-\rho}{1+\rho}$). Demonstrates consistent behavior across Gaussian, Uniform, and heavy-tailed Student-$t$ noise. |
| **`Graph_F_irrational_rotation_LinUCB_vs_UCB.png`** | Non-Mixing Irrational Circle Rotation ($T=10{,}000$) | Evaluates StandardUCB, LinUCB, and BatchedUCB under deterministic, zero-mixing ergodic reward streams. |
| **`Graph_F_irrational_rotation_close_alphas.png`** | Non-Mixing Rotation with Close Frequencies ($|\Delta\alpha| \approx 0.015$) | Assesses the effect of slow relative phase drift on arm differentiation under irrational dynamics. |
| **`Graph_F_irrational_rotation_overlapping_rewards.png`** | Non-Mixing Rotation with Overlapping Rewards ($U_1=[0, 0.6], U_2=[0.4, 1]$) | Tests algorithm resilience when emission distributions overlap and internal rotation state is ambiguous. |
| **`Graph_G_binary_rotation_delta_sweep.png`** | Pure Binary Restless Bandits: Gap Sweep $\Delta \in [0.02, 0.50]$ | Confirms unimodal regret curve peaking at $\Delta \approx 0.10$ and scaling down as $\mathcal{O}(\frac{\ln T}{\Delta})$ for large gaps, while highlighting the batch commitment penalty of BatchedUCB. |
| **`Graph_G_binary_rotation_close_alphas.png`** | Pure Binary Gap Sweep with Close Frequencies ($|\Delta\alpha| \approx 0.015$) | Confirms robustness of the unimodal regret scaling curve when arms rotate at nearly identical frequencies. |

---

## Installation & Quickstart

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Virtual environment tool (`venv`)

### Setup
```bash
# 1. Clone or navigate to the repository
cd prl_framework

# 2. Activate virtual environment
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running Benchmarks & Tests

All commands should be executed from the **project root directory** (`prl_framework/`):

### 1. Run Automated Unit Tests
```bash
python3 -m unittest discover tests
```

### 2. Run Restless Markov Bandit Evaluation (Graph A)
```bash
python3 -m Testing.main_eval
```
*Outputs:*
- *Main Report (Side-by-Side $1 \times 2$): `Graphs/Graph_A_main_restless_markov_batched_vs_standard.png`*
- *Appendix Grid (Full $3 \times 2$ Sweep): `Appendix_Graphs/Graph_A_appendix_restless_markov_batched_vs_standard.png`*

### 3. Run the Canonical Linear Bandit Benchmarks (Graphs B & C)
```bash
python3 -m Testing.linear_benchmarks
```
*Outputs: `Graphs/Graph_C_testing_LinUCB_sphere.png`.*

### 4. Run the AR(1) Dependent Noise Benchmarks (Graphs D & E)
```bash
python3 -m Testing.ar_noise_benchmarks
```
*Outputs:*
- *Main Regret Curves (2-panel): `Graphs/Graph_D_LinUCB_AR1_regret_curves.png`*
- *Appendix Regret Curves (3-panel): `Appendix_Graphs/Graph_D_appendix_LinUCB_AR1_regret_curves.png`*
- *Autocorrelation Parameter Sweep (All 3 Innovations): `Graphs/Graph_E_LinUCB_AR1_rho_sweep.png`*

### 5. Run the Irrational Circle Rotation Benchmark (Graph F)
```bash
python3 -m Testing.irrational_rotation_benchmarks
```
*Outputs: `Graphs/Graph_F_irrational_rotation_LinUCB_vs_UCB.png`.*

### 6. Run the Pure Binary Gap Sweep Benchmark (Graph G)
```bash
python3 -m Testing.binary_rotation_sweep
```
*Outputs: `Graphs/Graph_G_binary_rotation_delta_sweep.png`.*

### 7. Reproduce All Figures & Exact Summary Tables (Deterministic)
```bash
python3 -m Testing.rerun_all_benchmarks
```
*Deterministically regenerates all 13 PNGs in `Graphs/` and `Appendix_Graphs/` in place and writes the complete `mean ± SE` summary tables to `results_tables.md`.*
