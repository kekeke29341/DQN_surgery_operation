"""Train a DQN agent on ArmReachEnv and evaluate greedy success rate."""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from .dqn import DQNAgent
from .env import ArmReachEnv


@dataclass
class TrainResult:
    agent: DQNAgent
    eval_success_rate: float
    eval_mean_steps: float
    episode_success_rate: list[float]
    elapsed_seconds: float


def evaluate(agent: DQNAgent, *, episodes: int = 50, seed: int = 1000) -> tuple[float, float]:
    env = ArmReachEnv(seed=seed)
    successes = 0
    steps_total = 0
    for _ in range(episodes):
        state = env.reset()
        for _step in range(env.params.max_steps):
            action = agent.act(state, greedy=True)
            state, _reward, done, info = env.step(action)
            if done:
                successes += int(info["success"])
                steps_total += info["steps"]
                break
    return successes / max(episodes, 1), steps_total / max(episodes, 1)


def train(
    *,
    episodes: int = 1200,
    seed: int = 0,
    eval_episodes: int = 100,
    hidden: tuple[int, ...] = (64, 64),
    double_dqn: bool = False,
    verbose: bool = True,
) -> TrainResult:
    t0 = time.time()
    env = ArmReachEnv(seed=seed)
    agent = DQNAgent(env.obs_dim, env.n_actions, hidden=hidden, double_dqn=double_dqn, seed=seed)
    episode_successes: list[float] = []
    losses: list[float] = []
    for episode in range(episodes):
        state = env.reset()
        done = False
        info = {"success": False}
        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            loss = agent.observe(state, action, reward, next_state, done)
            if loss is not None:
                losses.append(loss)
            state = next_state
        episode_successes.append(float(info["success"]))
        if verbose and (episode + 1) % 20 == 0:
            recent = float(np.mean(episode_successes[-20:]))
            mean_loss = float(np.mean(losses[-200:])) if losses else float("nan")
            print(
                f"episode {episode + 1:4d}  train_success(20)={recent:.2f} "
                f"epsilon={agent.epsilon():.2f} loss={mean_loss:.3f}",
                flush=True,
            )
    eval_success, eval_steps = evaluate(agent, episodes=eval_episodes, seed=seed + 1000)
    return TrainResult(
        agent=agent,
        eval_success_rate=eval_success,
        eval_mean_steps=eval_steps,
        episode_success_rate=episode_successes,
        elapsed_seconds=time.time() - t0,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DQN on the planar arm reaching task")
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--double-dqn", action="store_true", help="use Double DQN targets")
    parser.add_argument("--save-model", default=None, help="write the trained Q-network as JSON")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    print("Arm reach DQN (NumPy reference implementation)")
    result = train(
        episodes=args.episodes,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
        double_dqn=args.double_dqn,
        verbose=not args.quiet,
    )
    if args.save_model:
        result.agent.save(args.save_model)
        print(f"saved model to {args.save_model}")
    print(
        f"\ngreedy evaluation: success {result.eval_success_rate:.2f} "
        f"({args.eval_episodes} episodes), mean steps {result.eval_mean_steps:.1f}, "
        f"elapsed {result.elapsed_seconds:.1f}s"
    )


if __name__ == "__main__":
    main()
