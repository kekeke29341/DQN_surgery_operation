# アーム操作の DQN シミュレーション

2017 年頃の研究コードです。ロボットアームの姿勢を離散アクションで動かし、DQN で操作を学習する実験です。実機の手術支援システムではありません。保守していません。Python 2（`xrange`）です。

## 構成

- `src/Arm.py` ベース回転、肩、肘に相当する離散アクション
- `src/move_arms.py` アームの動作
- `src/generate_sim_data.py` `src/neg_generate_sim_data.py` シミュレーションデータの生成
- `src/validate.py` 確認
- `dqn/dqn.py` `dqn/prepare_dataset.py` 学習
- `camera/` カメラ入力の実験
- `test/` 動作確認

リポジトリに空のファイル名（スペース 1 文字）が入っていて、Windows では checkout できませんでした。そのエントリは削除しました。
