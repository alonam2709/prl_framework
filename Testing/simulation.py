from Environment.enviroments import RestlessBanditEnv


def run_simulation(
    env: RestlessBanditEnv,
    agent,
    horizon: int,
    arm_means: list[float],
    optimal_mean: float = 0.5,
) -> list[float]:
    """Run one trial and return its cumulative pseudo-regret curve."""
    cumulative_regret = []
    total_pseudo_regret = 0.0

    for _ in range(horizon):
        arm = agent.select_arm()
        reward = env.step(arm)
        agent.update(arm, reward)
        total_pseudo_regret += optimal_mean - arm_means[arm]
        cumulative_regret.append(total_pseudo_regret)

    return cumulative_regret