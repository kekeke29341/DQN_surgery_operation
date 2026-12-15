"""Baseline policies for the arm-reach task: random and greedy one-step lookahead."""
from __future__ import annotations

import numpy as np

from .env import ArmReachEnv

ACTION_DELTAS = {
    0: (-1.0, 0.0),  # shoulder_ccw
    1: (1.0, 0.0),   # shoulder_cw
    2: (0.0, -1.0),  # elbow_ccw
    3: (0.0, 1.0),   # elbow_cw
    4: (0.0, 0.0),   # hold
}


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: ArmReachEnv) -> int:
        return int(self.rng.integers(env.n_actions))


class GreedyReachPolicy:
    """Pick the action that minimises the immediate end-effector distance.

    Ties (e.g. hold or a clipped joint) are broken in favour of ``hold`` then
    lower action index, which makes the policy deterministic.
    """

    def act(self, env: ArmReachEnv) -> int:
        p = env.params
        best_action = 4
        best_dist = np.inf
        for action in range(env.n_actions):
            d1, d2 = ACTION_DELTAS[action]
            t1 = float(np.clip(env.theta1 + d1 * p.joint_delta, -p.theta1_limit, p.theta1_limit))
            t2 = float(np.clip(env.theta2 + d2 * p.joint_delta, -p.theta2_limit, p.theta2_limit))
            ee = env.forward_kinematics(t1, t2)
            dist = float(np.linalg.norm(ee - env.target))
            if dist < best_dist - 1e-12 or (abs(dist - best_dist) <= 1e-12 and action == 4):
                best_dist = dist
                best_action = action
        return best_action


def evaluate_policy(policy, *, episodes: int = 100, seed: int = 1000) -> tuple[float, float]:
    """Run a policy greedily (no exploration) and return (success_rate, mean_steps)."""
    env = ArmReachEnv(seed=seed)
    successes = 0
    steps_total = 0
    for _ in range(episodes):
        env.reset()
        for _step in range(env.params.max_steps):
            action = policy.act(env)
            _obs, _reward, done, info = env.step(action)
            if done:
                successes += int(info["success"])
                steps_total += info["steps"]
                break
    return successes / max(episodes, 1), steps_total / max(episodes, 1)
