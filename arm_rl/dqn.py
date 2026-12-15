"""Small Q-network and DQN learner written in NumPy.

Two hidden ReLU layers, a replay buffer, a periodically synchronised target
network, Huber loss and Adam.  It is intentionally compact so the whole
training loop is readable in one file and needs no deep-learning framework.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _huber(err: np.ndarray, delta: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    abs_err = np.abs(err)
    loss = np.where(abs_err <= delta, 0.5 * err**2, delta * (abs_err - 0.5 * delta))
    grad = np.clip(err, -delta, delta)
    return loss, grad


@dataclass
class QNetwork:
    obs_dim: int
    n_actions: int
    hidden: tuple[int, ...] = (64, 64)
    learning_rate: float = 1e-3
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        dims = [self.obs_dim, *self.hidden, self.n_actions]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-limit, limit, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self._m = [np.zeros_like(p) for p in self._flat_params()]
        self._v = [np.zeros_like(p) for p in self._flat_params()]
        self._step = 0

    def _flat_params(self) -> list[np.ndarray]:
        """Parameters in the same order as ``loss_and_grads`` returns gradients."""
        flat: list[np.ndarray] = []
        for w, b in zip(self.weights, self.biases):
            flat.extend([w, b])
        return flat

    def copy_from(self, other: "QNetwork") -> None:
        self.weights = [w.copy() for w in other.weights]
        self.biases = [b.copy() for b in other.biases]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Forward pass; returns ``(q_values, activations)``."""
        activations = [np.asarray(x, dtype=np.float64)]
        a = activations[0]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            if i < len(self.weights) - 1:
                a = _relu(z)
            else:
                a = z
            activations.append(a)
        return activations[-1], activations

    def q_values(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    def to_dict(self) -> dict:
        return {
            "obs_dim": int(self.obs_dim),
            "n_actions": int(self.n_actions),
            "hidden": list(self.hidden),
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QNetwork":
        net = cls(
            obs_dim=int(data["obs_dim"]),
            n_actions=int(data["n_actions"]),
            hidden=tuple(int(h) for h in data["hidden"]),
            seed=0,
        )
        weights = [np.asarray(w, dtype=np.float64) for w in data["weights"]]
        biases = [np.asarray(b, dtype=np.float64) for b in data["biases"]]
        if len(weights) != len(net.weights) or any(w.shape != p.shape for w, p in zip(weights, net.weights)):
            raise ValueError("parameter shapes do not match the network definition")
        net.weights = weights
        net.biases = biases
        return net

    def save(self, path) -> None:
        import json
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "QNetwork":
        import json
        from pathlib import Path

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def loss_and_grads(
        self, states: np.ndarray, actions: np.ndarray, targets: np.ndarray
    ) -> tuple[float, list[np.ndarray]]:
        q, activations = self.forward(states)
        bsz = states.shape[0]
        pred = q[np.arange(bsz), actions]
        err = pred - targets
        losses, d_pred = _huber(err)
        loss = float(losses.mean())
        d_q = np.zeros_like(q)
        d_q[np.arange(bsz), actions] = d_pred / bsz
        grads: list[np.ndarray] = [np.empty(0)] * (2 * len(self.weights))
        # Backpropagate through the MLP.
        d = d_q
        for i in range(len(self.weights) - 1, -1, -1):
            grads[2 * i] = activations[i].T @ d
            grads[2 * i + 1] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.weights[i].T) * (activations[i] > 0.0)
        return loss, grads

    def apply_grads(self, grads: list[np.ndarray], beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self._step += 1
        params = self._flat_params()
        for i, (param, grad) in enumerate(zip(params, grads)):
            self._m[i] = beta1 * self._m[i] + (1.0 - beta1) * grad
            self._v[i] = beta2 * self._v[i] + (1.0 - beta2) * grad**2
            m_hat = self._m[i] / (1.0 - beta1**self._step)
            v_hat = self._v[i] / (1.0 - beta2**self._step)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self._size = 0
        self._pos = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        i = self._pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        idx = self._rng.integers(0, self._size, size=batch_size)
        return {
            "states": self.states[idx].astype(np.float64),
            "actions": self.actions[idx],
            "rewards": self.rewards[idx].astype(np.float64),
            "next_states": self.next_states[idx].astype(np.float64),
            "dones": self.dones[idx].astype(np.float64),
        }


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        *,
        hidden: tuple[int, ...] = (64, 64),
        learning_rate: float = 1e-3,
        gamma: float = 0.97,
        buffer_size: int = 5000,
        batch_size: int = 32,
        warmup_steps: int = 150,
        target_update_every: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 3000,
        double_dqn: bool = False,
        seed: int = 0,
    ) -> None:
        self.n_actions = n_actions
        self.double_dqn = bool(double_dqn)
        self.hidden = tuple(hidden)
        self.obs_dim = int(obs_dim)
        self.gamma = gamma
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.target_update_every = target_update_every
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.rng = np.random.default_rng(seed + 17)
        self.online = QNetwork(obs_dim, n_actions, hidden=hidden, learning_rate=learning_rate, seed=seed)
        self.target = QNetwork(obs_dim, n_actions, hidden=hidden, learning_rate=learning_rate, seed=seed)
        self.target.copy_from(self.online)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed=seed + 5)
        self.total_steps = 0
        self.grad_steps = 0

    def epsilon(self) -> float:
        frac = min(self.total_steps / max(self.epsilon_decay_steps, 1), 1.0)
        return float(self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start))

    def act(self, state: np.ndarray, *, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        q = self.online.q_values(state[None, :])[0]
        return int(np.argmax(q))

    def observe(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> float | None:
        self.buffer.add(state, action, reward, next_state, done)
        self.total_steps += 1
        if len(self.buffer) < max(self.warmup_steps, self.batch_size):
            return None
        batch = self.buffer.sample(self.batch_size)
        next_q_target_all = self.target.q_values(batch["next_states"])
        if self.double_dqn:
            # Double DQN: online network selects the action, target network scores it.
            next_actions = self.online.q_values(batch["next_states"]).argmax(axis=1)
            next_q_target = next_q_target_all[np.arange(next_actions.size), next_actions]
        else:
            next_q_target = next_q_target_all.max(axis=1)
        targets = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_q_target
        loss, grads = self.online.loss_and_grads(batch["states"], batch["actions"], targets)
        self.online.apply_grads(grads)
        self.grad_steps += 1
        if self.grad_steps % self.target_update_every == 0:
            self.target.copy_from(self.online)
        return loss

    def save(self, path) -> None:
        """Save the online network and configuration (greedy evaluation only)."""
        import json
        from pathlib import Path

        payload = {
            "format": "arm_rl_dqn_v1",
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "hidden": list(self.hidden),
            "gamma": self.gamma,
            "double_dqn": self.double_dqn,
            "online": self.online.to_dict(),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "DQNAgent":
        import json
        from pathlib import Path

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "arm_rl_dqn_v1":
            raise ValueError("unsupported model format")
        agent = cls(
            obs_dim=int(payload["obs_dim"]),
            n_actions=int(payload["n_actions"]),
            hidden=tuple(int(h) for h in payload["hidden"]),
            gamma=float(payload["gamma"]),
            double_dqn=bool(payload.get("double_dqn", False)),
            seed=0,
        )
        agent.online = QNetwork.from_dict(payload["online"])
        agent.target.copy_from(agent.online)
        return agent
