# 元の研究コード（2017 年頃）

当時のまま残しているコードです。保守していません。Python 2 と当時の Chainer を前提にしています。

- `src/Arm.py` — ベース回転・肩・肘・手首に相当する離散アクション
- `src/move_arms.py` — USB アーム制御のコマンド列（`robot_arms` と同じもの）
- `src/generate_sim_data.py` `src/neg_generate_sim_data.py` — OpenCV でアームと対象物を描いたシミュレーションデータの生成
- `src/validate.py` — 空ファイル
- `dqn/dqn.py` `dqn/prepare_dataset.py` — 畳み込み DQN（Chainer、800×1024 の画像入力）とデータ準備
- `camera/arm_camera.py` `camera/base_camera.py` — OpenCV `VideoCapture` でカメラ映像を取得する確認用スクリプト
- `manual_checks/` — 当時の動作確認用スクリプト

現在の Python 3 実装は親ディレクトリの `arm_rl/` にあります。実機の手術支援システムではありません。
