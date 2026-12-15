# アーム操作の DQN（到達タスクの参照実装）

離散的な関節アクションでロボットアームを動かし、Deep Q-Network で「目標位置に手先を届ける」ことを学習する小さな実装です。Python 3 と NumPy だけで動きます。

2017 年頃の研究コード（Chainer・Python 2・OpenCV で描いた 800×1024 の画像を入力にした DQN、カメラ入力の実験）は `legacy_2017/` にそのまま残しています。このパッケージ `arm_rl/` は、その「離散関節アクション × Q 学習」の構造を、現在の環境で動かしてテストできるよう整理し直した参照実装です。元の実験の数値を再現するものではありません。

## 環境

- 2 リンクの平面アーム（長さ 0.45 m / 0.35 m）
- 状態（9 次元）: 関節角の sin/cos、目標位置、手先位置、残り距離
- アクション（5 個）: 肩 ±、肘 ±、その場に留まる
- エピソード: 到達可能な目標をサンプルし、関節角を ±0.8 rad 以内でずらした初期姿勢から開始。最大 30 ステップ
- 報酬: 目標距離の減少 × 10 − 0.01、成功（5 cm 以内）で +5
- 画像版の可視化: `render_raster()` が 64×64 の RGB 画像（元の画像入力の縮小版）を、`render_svg()` が SVG を返します

## DQN

- 2 隠れ層（64, 64）の ReLU MLP、Huber 損失、Adam
- 経験再生バッファ（5,000）、ターゲットネットワーク（100 勾配ステップごとに同期）、ε-greedy（1.0 → 0.05）
- 逆伝播は陽に実装し、`tests/test_arm_rl.py` で数値微分と照合しています

## 構成

```
arm_rl/env.py        2 リンクアームの到達環境（reset / step）
arm_rl/dqn.py        Q ネットワーク、ReplayBuffer、DQNAgent
arm_rl/render.py     RGB ラスタ描画と SVG 描画
arm_rl/train.py      学習ループと貪欲評価
arm_rl/__main__.py   CLI（train / render）
tests/               9 件のテスト
legacy_2017/         2017 年当時の研究コード（当時のまま）
```

## 使い方

```bash
pip install -r requirements.txt
python -m pytest -q
python -m arm_rl
python -m arm_rl render --out output/reach.svg
```

`python -m arm_rl` は 1,200 エピソード学習したあと、貪欲方策を 50 エピソードで評価します。手元での実行結果の一例です。

```
greedy evaluation: success 0.80 (50 episodes), mean steps 8.9, elapsed 2.9s
```

学習は CPU で数秒です。`--episodes`、`--eval-episodes`、`--seed` を指定できます。

## 制限事項

- 2 リンクの平面アームに簡略化しています。元コードの 3 次元の姿勢（ベース回転・肩・肘・手首）や 800×1024 の画像を入力する畳み込み DQN は、この参照実装には入っていません
- 実機のアームやカメラは使いません
- 学習結果はシードによって変わります（評価成功率はおおむね 0.6〜0.85）
