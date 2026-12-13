# DDCFR と DDCFR＋MCTS の Exploitability 比較

`play_ddcfr_vs_mcts.py` は Kuhn Poker で DDCFR と DDCFR＋MCTS をそれぞれ学習し、最終 Exploitability と学習中の収束曲線を比較します。学習後の両者の対戦評価は行いません。

- DDCFR：`--baseline learned` では `models/model.pkl` の学習済みモデルでパラメータを選びます。`--baseline fixed` では `(alpha, beta, gamma) = (1.5, 0, 2)` を使います。
- DDCFR＋MCTS：`FullHorizonParameterMCTS` が次の学習ブロックのパラメータを選び、実solverに適用した後に再探索します。rollout は最終イテレーションまで進みます。

## 実行

リポジトリのルートで実行します。

```bash
conda activate DDCFR
python scripts/play_ddcfr_vs_mcts.py   --baseline learned   --iterations 1000   --simulations 12   --max-depth 5   --tau 20   --seed 0   --mcts-seed 0   --simulation-budget 6000   --eval-interval 5

```

短い設定例：

```bash
python scripts/play_ddcfr_vs_mcts.py   --baseline learned   --iterations 1000   --simulations 12   --max-depth 5   --tau 20   --seed 0   --mcts-seed 0   --simulation-budget 6000   --eval-interval 5

```

標準設定では両者を1000イテレーション学習します。MCTSは最大12シミュレーション、探索木の深さ5、ブロック長20です。探索範囲は `alpha=[1,2]`、`beta=[-1,0]`、`gamma=[1,3]` です。

`--seed` はDDCFRベースラインの学習に、`--mcts-seed` はMCTSの候補生成に使います。省略したMCTS seedは実行時に生成され、`result.json` の `config.mcts_seed` に記録されます。

## 出力

結果は `results/DDCFR_MCTS_Exploitability/<UTC日時>/` に保存されます。`--output` で別の保存先を指定できます。指定先は新しいディレクトリである必要があります。

- `result.json`：設定、両者の学習結果と収束履歴、最終Exploitabilityの比較。`comparison` には両者の値、`DDCFR+MCTS - DDCFR` の差、小さい値を持つ側を記録します。
- `training.csv`：各学習ブロックのパラメータ、開始・終了iteration、Exploitability、MCTSの探索量。
- `convergence.csv`：両者の `agent, iteration, exploitability`。
- `convergence.png`：両者の収束曲線。縦軸はExploitabilityの対数目盛です。

Exploitabilityは小さいほど戦略が均衡に近いことを示します。`--eval-interval N` を指定すると、実solverの収束値をiteration 0、Nの倍数、最終iterationで記録します。MCTSの候補選択や学習ブロックの長さは変えません。

## 設定

```bash
# DDCFR側を固定パラメータにする
python scripts/play_ddcfr_vs_mcts.py --baseline fixed --iterations 100

# 別の学習済みモデルを使う
python scripts/play_ddcfr_vs_mcts.py --model path/to/model.pkl

# MCTSの探索範囲を変更する
python scripts/play_ddcfr_vs_mcts.py \
  --alpha-range 0 5 --beta-range -5 0 --gamma-range 0 5

# 初回探索でUCB選択まで行う予算例（残り1000 iterationの場合）
python scripts/play_ddcfr_vs_mcts.py \
  --simulations 12 --simulation-budget 6000
```

`--simulation-budget` は1回の探索に使う仮想DDCFR iteration数の予算です。既定値は `max(iterations, simulations * max_depth * tau)` です。rolloutの終点を短縮せず、完了するシミュレーション数を制限します。`0` を指定すると予算制限を解除します。

```bash
python scripts/play_ddcfr_vs_mcts.py --help
```
