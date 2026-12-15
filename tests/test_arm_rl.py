import numpy as np
import pytest

from arm_rl import ArmReachEnv, DQNAgent, QNetwork, ReplayBuffer, render_raster, render_svg
from arm_rl.__main__ import main
from arm_rl.train import train


def test_forward_kinematics_and_observation():
    env = ArmReachEnv(seed=0)
    ee = env.forward_kinematics(0.0, 0.0)
    assert ee == pytest.approx([0.80, 0.0])
    obs = env.reset(target=np.array([0.5, 0.2]), theta1=0.3, theta2=-0.2)
    assert obs.shape == (env.obs_dim,)
    assert np.all(np.isfinite(obs))


def test_actions_move_joints_and_validate():
    env = ArmReachEnv(seed=0)
    env.reset(target=np.array([0.3, 0.3]), theta1=0.0, theta2=0.0)
    _, _, _, info = env.step(0)
    assert env.theta1 < 0.0 and info["distance"] > 0.0
    env.reset(target=np.array([0.3, 0.3]), theta1=0.0, theta2=0.0)
    env.step(3)
    assert env.theta2 > 0.0
    with pytest.raises(ValueError):
        env.step(99)


def test_success_termination_and_reward():
    env = ArmReachEnv(seed=0)
    target = env.forward_kinematics(0.5, 0.5)
    env.reset(target=target, theta1=0.5, theta2=0.5)
    _, reward, done, info = env.step(4)  # hold at the target
    assert done and info["success"]
    assert reward > 0.0
    assert info["distance"] <= env.params.success_radius


def test_episode_terminates_at_step_limit():
    env = ArmReachEnv(seed=1)
    env.reset(target=np.array([0.0, 0.8]), theta1=-1.0, theta2=1.0)
    done = False
    info = {}
    for _ in range(env.params.max_steps):
        _, _, done, info = env.step(4)
        if done:
            break
    assert done and info["steps"] == env.params.max_steps


def test_replay_buffer_wraps():
    buf = ReplayBuffer(capacity=3, obs_dim=2, seed=0)
    for i in range(5):
        buf.add(np.array([i, i]), i % 2, float(i), np.array([i + 1, i + 1]), False)
    assert len(buf) == 3
    sample = buf.sample(2)
    assert sample["states"].shape == (2, 2)
    assert set(sample["actions"].tolist()).issubset({0, 1})


def test_qnetwork_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    net = QNetwork(obs_dim=3, n_actions=2, hidden=(4, 3), seed=0)
    states = rng.normal(size=(6, 3))
    actions = np.array([0, 1, 0, 1, 0, 1])
    eps = 1e-6
    for targets in (rng.normal(size=6), rng.normal(size=6) * 20.0):
        loss, grads = net.loss_and_grads(states, actions, targets)
        assert np.isfinite(loss)

        def total_loss() -> float:
            value, _ = net.loss_and_grads(states, actions, targets)
            return value

        flat = net._flat_params()
        for index, param in enumerate(flat):
            flat_indices = rng.choice(param.size, size=min(4, param.size), replace=False)
            for flat_idx in flat_indices:
                idx = np.unravel_index(int(flat_idx), param.shape)
                old = param[idx]
                param[idx] = old + eps
                plus = total_loss()
                param[idx] = old - eps
                minus = total_loss()
                param[idx] = old
                numeric = (plus - minus) / (2 * eps)
                assert numeric == pytest.approx(float(grads[index][idx]), abs=2e-5, rel=1e-4)


def test_render_outputs():
    env = ArmReachEnv(seed=0)
    env.reset(target=np.array([0.3, 0.3]), theta1=0.2, theta2=-0.3)
    raster = render_raster(env, size=48)
    assert raster.shape == (48, 48, 3) and raster.dtype == np.uint8
    assert raster.sum() > 0
    svg = render_svg(env)
    assert svg.startswith("<?xml") and "<circle" in svg and svg.rstrip().endswith("</svg>")


def test_dqn_training_learns_to_reach():
    result = train(episodes=500, seed=0, eval_episodes=20, verbose=False)
    assert result.eval_success_rate > 0.4
    assert result.eval_mean_steps < 30
    assert len(result.episode_success_rate) == 500


def test_cli_render(tmp_path):
    out = tmp_path / "reach.svg"
    assert main(["render", "--out", str(out)]) == 0
    assert out.exists() and "<svg" in out.read_text(encoding="utf-8")
