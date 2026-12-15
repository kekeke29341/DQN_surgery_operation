# アーム操作の DQN（到達タスクの参照実装）

離散的な関節アクションでロボットアームを動かし、Deep Q-Network で「目標位置に手先を届ける」ことを学習する小さな実装です。Python 3 と NumPy だけで動きます。

これは 2016 年に書いた研究コード（Chainer・Python 2・OpenCV で描いた 800×1024 の画像を入力にした DQN、カメラ入力の実験）を `legacy_2016/` に残し、その「離散関節アクション × Q 学習」の構造を現在の環境で動かしてテストできるよう整理し直した参照実装です。元の実験の数値を再現するものではありません。

**手術支援システムではありません。** リポジトリ名は元の研究テーマを引き継いでいますが、この参照実装が扱うのは 2 リンク平面アームの到達タスクだけです。

## フィジカルAI（強化学習）としての位置づけ

- 2 リンクアームの離散関節アクション制御を、環境との試行錯誤から Q 関数を学習して解く強化学習の参照実装です
- 経験再生・ターゲットネットワーク・Huber 損失・Double DQN・ε-greedy・学習済みモデルの JSON 保存を NumPy だけで実装し、Q ネットワークの逆伝播はテストで数値勾配と照合しています
- 同じ環境で Random / 1 ステップ先読み Greedy / DQN / Double DQN を 3 シードで比較し、DQN が学習のみで Greedy に近い成功率に到達することを確認しています
- 2016 年当時の Chainer・カメラ画像入力・3 次元アームの研究コードは `legacy_2016/` に残しています

関連リポジトリ:

- [biospatial-os](https://github.com/kekeke29341/biospatial-os) — 模倣学習（Behavior Cloning）、VLA（Vision-Language-Action）参照実装、RGB-D 知覚、Pub/Sub バス、複数センサー同期、シミュレーション
- [robot_arms](https://github.com/kekeke29341/robot_arms) — 実機プロトコル、順運動学・解析ヤコビアン・DLS IK・軌道計画

## 環境と学習

- 2 リンクの平面アーム（長さ 0.45 m / 0.35 m）
- 状態（9 次元）: 関節角の sin/cos、目標位置、手先位置、残り距離
- アクション（5 個）: 肩 ±、肘 ±、その場に留まる（各 ±0.15 rad）
- エピソード: 目標姿勢をサンプルし、関節角を ±0.8 rad 以内でずらした初期姿勢から開始。最大 30 ステップ、5 cm 以内で成功
- 報酬: 目標距離の減少 × 10 − 0.01、成功で +5
- DQN: 隠れ層 (64, 64) の ReLU MLP、Huber 損失、Adam、経験再生 5,000、ターゲットネットワーク（100 勾配ステップごと）、ε-greedy 1.0 → 0.05
- Double DQN オプション（行動選択はオンラインネットワーク、評価はターゲットネットワーク）
- 学習済み Q ネットワークを JSON に保存・読み込みし、貪欲評価

## 比較結果

`python experiments/bench_dqn.py --seeds 3 --episodes 1200 --eval-episodes 100` の結果です（3 シードの平均 ± 標準偏差、評価は各 100 エピソード）。

| 手法 | 成功率 | 成功までの平均ステップ |
|---|---:|---:|
| Random | 0.200 ± 0.036 | 26.3 |
| Greedy 1 ステップ先読み | **0.820 ± 0.014** | 8.7 |
| DQN | 0.783 ± 0.046 | 10.0 |
| Double DQN | 0.767 ± 0.026 | 10.3 |

学習時間は CPU で数秒です（実行ごとに変わるため、生値は `docs/benchmarks/dqn-results.json` の `train_seconds` を参照）。この小さいタスクでは 1 ステップ先読みの Greedy が強く、DQN は学習だけでそこに近い成功率に到達します。Double DQN の明確な改善は見られませんでした。Greedy の失敗は座標ごとの局所最小で hold に陥るためで、深さ 2 の先読みで 0.99、深さ 4 で 1.00 に達することを追加検証で確認しています。詳細と注意点は [docs/benchmarks/dqn-results.md](docs/benchmarks/dqn-results.md) にまとめています。

**比較の注意点:** Greedy は環境の真のダイナミクスを使うモデルベースの 1 ステップ先読み、DQN はモデルフリーです。表の ± は母標準偏差（ddof=0）、3 シードの平均で、DQN と Greedy の差 0.037 はシード間のばらつき（σ = 0.046）の範囲内です。

## 構成

```
arm_rl/env.py         2 リンクアームの到達環境（reset / step）
arm_rl/dqn.py         Q ネットワーク、ReplayBuffer、DQNAgent（Double DQN、保存・読み込み対応）
arm_rl/baseline.py    RandomPolicy、GreedyReachPolicy、evaluate_policy
arm_rl/render.py      64×64 RGB ラスタ描画と SVG 描画
arm_rl/train.py       学習ループと貪欲評価
arm_rl/__main__.py    CLI（train / render / eval）
experiments/bench_dqn.py  Random / Greedy / DQN / Double DQN の比較
tests/                14 件のテスト
docs/                 アルゴリズムとベンチマークの技術文書
legacy_2016/          2016 年当時の研究コード（当時のまま）
```

## 使い方

```bash
pip install -r requirements.txt
python -m pytest -q

# 学習と評価（1,200 エピソード）
python -m arm_rl

# Double DQN で学習し、モデルを保存して後から評価
python -m arm_rl --double-dqn --save-model output/dqn.json
python -m arm_rl eval --model output/dqn.json --episodes 100

# 可視化
python -m arm_rl render --out output/reach.svg

# ベースラインを含む比較ベンチマーク
python experiments/bench_dqn.py --seeds 3
```

## 技術文書

- [docs/algorithm.md](docs/algorithm.md) — 環境、DQN、Double DQN、ベースライン、評価プロトコル
- [docs/benchmarks/dqn-results.md](docs/benchmarks/dqn-results.md) — 比較結果と考察
- `docs/benchmarks/dqn-results.json` — 生データ

## テスト

`tests/` は、環境の力学と終了条件、Q ネットワークの勾配（数値微分との照合）、モデルとエージェントの保存・読み込み、Double DQN の学習スモーク、ベースラインの決定性と性能、CLI（`train` / `render` / `eval`）を確認します。

## 制限事項

- 2 リンクの平面アームに簡略化しています。元コードの 3 次元の姿勢（ベース回転・肩・肘・手首）や 800×1024 の画像を入力する畳み込み DQN は、この参照実装には入っていません
- 実機のアームやカメラは使いません
- 学習結果はシードによって変わります
