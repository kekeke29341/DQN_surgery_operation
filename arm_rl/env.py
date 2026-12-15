"""Planar two-link arm reaching task with discrete joint actions.

The original 2017 experiment moved a simulated arm through discrete joint
commands and learned a Q-function from rendered images.  This environment
keeps the discrete joint-action structure, drops the hand-drawn 800x1024
images as the training input, and asks the end effector to reach a random
target in the workspace.  Observations are a compact state vector; a small
image renderer is provided for visualisation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTION_NAMES = ("shoulder_ccw", "shoulder_cw", "elbow_ccw", "elbow_cw", "hold")


@dataclass(frozen=True)
class ArmParams:
    link1: float = 0.45
    link2: float = 0.35
    joint_delta: float = 0.15
    theta1_limit: float = 2.4
    theta2_limit: float = 2.8
    success_radius: float = 0.05
    max_steps: int = 30


class ArmReachEnv:
    """Minimal Gym-style environment (``reset()``, ``step(action)``)."""

    n_actions = len(ACTION_NAMES)
    obs_dim = 9

    def __init__(self, *, seed: int = 0, params: ArmParams | None = None) -> None:
        self.params = params or ArmParams()
        self.rng = np.random.default_rng(seed)
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.target = np.zeros(2)
        self.steps = 0

    # ------------------------------------------------------------- kinematics
    def forward_kinematics(self, theta1: float | None = None, theta2: float | None = None) -> np.ndarray:
        t1 = self.theta1 if theta1 is None else theta1
        t2 = self.theta2 if theta2 is None else theta2
        p = self.params
        x = p.link1 * np.cos(t1) + p.link2 * np.cos(t1 + t2)
        y = p.link1 * np.sin(t1) + p.link2 * np.sin(t1 + t2)
        return np.array([x, y], dtype=np.float64)

    def _distance(self) -> float:
        return float(np.linalg.norm(self.forward_kinematics() - self.target))

    def _observation(self) -> np.ndarray:
        ee = self.forward_kinematics()
        dist = float(np.linalg.norm(ee - self.target))
        return np.array(
            [
                np.sin(self.theta1),
                np.cos(self.theta1),
                np.sin(self.theta2),
                np.cos(self.theta2),
                self.target[0] / (self.params.link1 + self.params.link2),
                self.target[1] / (self.params.link1 + self.params.link2),
                ee[0] / (self.params.link1 + self.params.link2),
                ee[1] / (self.params.link1 + self.params.link2),
                dist / (self.params.link1 + self.params.link2),
            ],
            dtype=np.float64,
        )

    # ---------------------------------------------------------------------- API
    def reset(self, *, theta1: float | None = None, theta2: float | None = None, target: np.ndarray | None = None) -> np.ndarray:
        p = self.params
        if target is None:
            # Sample a reachable target pose, then start the arm a bounded
            # random joint offset away from it so every episode needs a few
            # coordinated shoulder/elbow moves.
            t1 = self.rng.uniform(-p.theta1_limit * 0.75, p.theta1_limit * 0.75)
            t2 = self.rng.uniform(-p.theta2_limit * 0.75, p.theta2_limit * 0.75)
            self.target = self.forward_kinematics(t1, t2)
            if theta1 is None or theta2 is None:
                self.theta1 = float(np.clip(t1 + self.rng.uniform(-0.8, 0.8), -p.theta1_limit, p.theta1_limit))
                self.theta2 = float(np.clip(t2 + self.rng.uniform(-0.8, 0.8), -p.theta2_limit, p.theta2_limit))
            else:
                self.theta1, self.theta2 = float(theta1), float(theta2)
        else:
            self.target = np.asarray(target, dtype=np.float64)
            if theta1 is None or theta2 is None:
                self.theta1 = float(self.rng.uniform(-p.theta1_limit * 0.8, p.theta1_limit * 0.8))
                self.theta2 = float(self.rng.uniform(-p.theta2_limit * 0.8, p.theta2_limit * 0.8))
            else:
                self.theta1, self.theta2 = float(theta1), float(theta2)
        self.steps = 0
        return self._observation()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if action not in range(self.n_actions):
            raise ValueError(f"action must be in 0..{self.n_actions - 1}")
        p = self.params
        prev_dist = self._distance()
        delta = p.joint_delta
        if action == 0:
            self.theta1 -= delta
        elif action == 1:
            self.theta1 += delta
        elif action == 2:
            self.theta2 -= delta
        elif action == 3:
            self.theta2 += delta
        self.theta1 = float(np.clip(self.theta1, -p.theta1_limit, p.theta1_limit))
        self.theta2 = float(np.clip(self.theta2, -p.theta2_limit, p.theta2_limit))
        self.steps += 1
        dist = self._distance()
        success = dist <= p.success_radius
        reward = (prev_dist - dist) * 10.0 - 0.01
        if success:
            reward += 5.0
        done = bool(success or self.steps >= p.max_steps)
        info = {"success": success, "distance": dist, "steps": self.steps}
        return self._observation(), float(reward), done, info
