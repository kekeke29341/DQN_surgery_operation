import json

import numpy as np
import pytest

from arm_rl import DQNAgent, QNetwork
from arm_rl.__main__ import main
from arm_rl.baseline import GreedyReachPolicy, RandomPolicy, evaluate_policy
from arm_rl.train import train


def test_qnetwork_save_load_roundtrip(tmp_path):
    net = QNetwork(obs_dim=9, n_actions=5, hidden=(16, 8), seed=0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(10, 9))
    q = net.q_values(x)
    path = tmp_path / "q.json"
    net.save(path)
    loaded = QNetwork.load(path)
    np.testing.assert_allclose(loaded.q_values(x), q)
    with pytest.raises(ValueError):
        QNetwork.from_dict({"obs_dim": 9, "n_actions": 5, "hidden": [16, 8], "weights": [], "biases": []})


def test_agent_save_load_predictions_and_double_dqn(tmp_path):
    agent = DQNAgent(obs_dim=9, n_actions=5, hidden=(16, 8), double_dqn=True, seed=0)
    state = np.zeros(9)
    q_before = agent.online.q_values(state[None, :])
    path = tmp_path / "agent.json"
    agent.save(path)
    loaded = DQNAgent.load(path)
    assert loaded.double_dqn is True
    np.testing.assert_allclose(loaded.online.q_values(state[None, :]), q_before)
    assert loaded.act(state, greedy=True) == agent.act(state, greedy=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == "arm_rl_dqn_v1"
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"format": "other"}), encoding="utf-8")
        DQNAgent.load(bad)


def test_double_dqn_training_smoke():
    result = train(episodes=40, seed=0, eval_episodes=5, double_dqn=True, verbose=False)
    assert 0.0 <= result.eval_success_rate <= 1.0
    assert len(result.episode_success_rate) == 40


def test_baselines_are_deterministic_and_greedy_beats_random():
    r1, _ = evaluate_policy(RandomPolicy(0), episodes=30, seed=123)
    r2, _ = evaluate_policy(RandomPolicy(0), episodes=30, seed=123)
    assert r1 == r2
    greedy, steps = evaluate_policy(GreedyReachPolicy(), episodes=30, seed=123)
    assert greedy == evaluate_policy(GreedyReachPolicy(), episodes=30, seed=123)[0]
    assert greedy > r1
    assert greedy >= 0.5
    assert steps <= 30


def test_cli_save_model(tmp_path):
    model_path = tmp_path / "policy.json"
    assert main(["--episodes", "10", "--eval-episodes", "2", "--quiet", "--save-model", str(model_path)]) == 0
    assert model_path.exists()
    agent = DQNAgent.load(model_path)
    assert agent.obs_dim == 9 and agent.n_actions == 5
    assert main(["eval", "--model", str(model_path), "--episodes", "2"]) == 0
