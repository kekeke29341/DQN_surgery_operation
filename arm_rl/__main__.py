"""CLI: ``python -m arm_rl`` trains a DQN; ``python -m arm_rl render`` draws a state."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .dqn import DQNAgent
from .env import ArmReachEnv
from .render import render_raster, render_svg
from .train import evaluate
from .train import main as train_main


def render_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a sample ArmReachEnv state")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="output/reach.svg")
    args = parser.parse_args(argv)
    env = ArmReachEnv(seed=args.seed)
    env.reset()
    svg_path = Path(args.out)
    render_svg(env, svg_path)
    raster = render_raster(env, size=64)
    print(f"wrote {svg_path} ({len(render_svg(env))} bytes of SVG)")
    print(
        f"raster observation: shape={raster.shape}, dtype={raster.dtype}, "
        f"occupied pixels={int(np.any(raster > 0, axis=2).sum())}"
    )
    return 0


def eval_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a saved DQN model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args(argv)
    agent = DQNAgent.load(args.model)
    success, steps = evaluate(agent, episodes=args.episodes, seed=args.seed)
    print(f"greedy evaluation: success {success:.2f} ({args.episodes} episodes), mean steps {steps:.1f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if argv and argv[0] == "render":
        return render_main(argv[1:])
    if argv and argv[0] == "eval":
        return eval_main(argv[1:])
    train_args = argv[1:] if argv and argv[0] == "train" else argv
    train_main(train_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
