"""Compare random, greedy lookahead, DQN and Double DQN on the arm-reach task.

    python experiments/bench_dqn.py --seeds 3 --episodes 1200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm_rl.baseline import GreedyReachPolicy, RandomPolicy, evaluate_policy  # noqa: E402
from arm_rl.train import train  # noqa: E402


def run(seeds: list[int], episodes: int, eval_episodes: int) -> dict:
    rows: dict[str, list[dict]] = {"random": [], "greedy": [], "dqn": [], "double_dqn": []}
    for seed in seeds:
        eval_seed = seed + 1000
        success, steps = evaluate_policy(RandomPolicy(seed), episodes=eval_episodes, seed=eval_seed)
        rows["random"].append({"seed": seed, "success": success, "steps": steps})
        success, steps = evaluate_policy(GreedyReachPolicy(), episodes=eval_episodes, seed=eval_seed)
        rows["greedy"].append({"seed": seed, "success": success, "steps": steps})
        for name, double in (("dqn", False), ("double_dqn", True)):
            result = train(
                episodes=episodes, seed=seed, eval_episodes=eval_episodes,
                double_dqn=double, verbose=False,
            )
            rows[name].append(
                {
                    "seed": seed,
                    "success": result.eval_success_rate,
                    "steps": result.eval_mean_steps,
                    "train_seconds": round(result.elapsed_seconds, 2),
                }
            )
    summary = {}
    for name, items in rows.items():
        successes = np.array([item["success"] for item in items])
        steps = np.array([item["steps"] for item in items])
        summary[name] = {
            "success_mean": round(float(successes.mean()), 3),
            "success_std": round(float(successes.std(ddof=0)), 3),
            "steps_mean": round(float(steps.mean()), 2),
            "runs": items,
        }
    return {
        "task": "ArmReachEnv: 2-link planar arm, 5 discrete joint actions, 30 steps max",
        "train_episodes": episodes,
        "eval_episodes": eval_episodes,
        "seeds": seeds,
        "methods": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--json", default="docs/benchmarks/dqn-results.json")
    args = parser.parse_args(argv)
    t0 = time.time()
    result = run(list(range(args.seeds)), args.episodes, args.eval_episodes)
    result["elapsed_seconds"] = round(time.time() - t0, 1)
    print(f"{'method':12s} {'success mean':>13s} {'std':>6s} {'steps':>7s}")
    for name, data in result["methods"].items():
        print(f"{name:12s} {data['success_mean']:13.3f} {data['success_std']:6.3f} {data['steps_mean']:7.1f}")
    print(f"elapsed {result['elapsed_seconds']} s")
    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
