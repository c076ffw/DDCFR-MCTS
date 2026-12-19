# DDCFR と事前探索スケジュールによる DDCFR+MCTS

`play_ddcfr_vs_mcts.py` は次の3段階で実行します。

1. 学習済みモデルで既存DDCFRを指定反復数まで実行し、各反復のα・β・γを記録します。
2. 記録したα・βを固定し、MCTSでγスケジュール全体を探索します。各シミュレーションは初期状態から最終反復まで実行し、最終Exploitabilityを評価します。
3. 最良の完全スケジュールを使い、新しいソルバーで本番CFRを初期状態から実行します。本番実行中にMCTSは起動しません。

既存DDCFRのγ範囲は従来どおり `[0,5]` です。MCTSの候補範囲は独立した `--gamma-range` と `--gamma-step` で指定します。

## 実行

```bash
conda activate DDCFR
python scripts/play_ddcfr_vs_mcts.py \
  --baseline learned \
  --iterations 1000 --tau 20 \
  --simulations 76 --simulation-budget 76000 \
  --gamma-range 0 11.88251275 \
  --gamma-candidate-values-file configs/mcts_gamma_candidates_best.json \
  --gamma-candidate-policy schedule_band_2 \
  --candidate-policy-schedule configs/mcts_gamma_candidate_center_best.json \
  --seed 0 --mcts-seed 0 --eval-interval 5
```

既定設定もこの100ループ探索の最良構成です。木の深さ50で、各完全ロールアウトはCFRを1000反復します。

小さい設定の例です。

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --iterations 60 --tau 20 --simulations 12 --simulation-budget 720 \
  --gamma-range 25 30 --gamma-step 1 \
  --use-gamma-grid --gamma-candidate-policy monotone_down_2 \
  --seed 0 --mcts-seed 0 --eval-interval 5
```

`--use-gamma-grid` を指定すると `--gamma-range` と `--gamma-step` から等間隔候補を生成します。候補値ファイルを渡せば、間隔が不規則なγ候補も使えます。

## 探索と評価

探索木の深さは `ceil(iterations / tau)` です。子ノードは必要になったときに生成します。各深さで使うγ候補は `--gamma-candidate-policy` が決め、選択ではUCB1を使い、ロールアウトの残り区間も同じ候補方針で補完します。

報酬は `(baseline_exploitability - final_exploitability) / max(baseline_exploitability, 1e-12)` です。基準値は探索開始前に固定します。報酬が大きいほど最終Exploitabilityが小さくなります。出力するスケジュールは、実際に完全ロールアウトして最も小さいExploitabilityを得た経路です。全組み合わせに対する厳密な最適解を保証するものではありません。

`--simulation-budget` は探索全体で使えるCFR反復数です。たとえば `--iterations 1000 --simulation-budget 5000` なら完全なロールアウトを最大5回行います。余りで不完全なロールアウトは始めません。`0` は上限なしです。予算が完全なロールアウト1回分に満たない値はエラーになります。

ランダム探索との比較も必要なら `--random-simulations N` を指定します。MCTSで完了した回数と同じ回数を上限として、同じγ候補、α・β列、反復数、最終Exploitabilityでランダムな完全スケジュールを評価します。

## 深さ別の候補生成

既定の `schedule_band_2` は、チューニング済み中心スケジュールに近い2候補を深さごとに選びます。候補値は `configs/mcts_gamma_candidates_best.json` にあり、等間隔ではありません。中心スケジュールは `configs/mcts_gamma_candidate_center_best.json` です。MCTS自体のUCB1選択、完全ロールアウト評価、バックプロパゲーションは変えていません。

`monotone_down_2`、`linear_2`、`dynamic_2_4_2`、`local_smooth_3` などの候補方針も使えます。`schedule_neighborhood_*` と `schedule_band_*` は `--candidate-policy-schedule` で中心スケジュールを渡します。

範囲、候補配置、深さ別の候補数を100ループ比較した結果は `results/gamma_candidate_loop_engineering/20261218T220047_088841Z/loop_results.json` に保存しています。各ループ76ロールアウト、計7,600,000 CFR反復、探索時間は8,195.5秒（約2時間16分）でした。最良は95ループ目の `schedule_band_2` で、Exploitabilityは `0.0000407048700`、範囲は `[0, 11.88251275]` でした。前回の `[25,30]` 探索の最良 `0.000623856964` より約15.3倍低い値ですが、学習済みDDCFR基準 `0.0000402094282` より約1.2%高く、厳密な大域最適解を保証するものではありません。

## スケジュールの再利用

実行結果の `gamma_schedule.json` には、既存DDCFRから得たα・β列と、最良γスケジュールが保存されます。後からMCTS探索を省いて同じスケジュールを実行できます。

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --iterations 1000 --tau 20 --baseline learned \
  --gamma-schedule results/DDCFR_MCTS_Exploitability/<run>/gamma_schedule.json \
  --seed 0 --eval-interval 5
```

保存ファイルの反復数、τ、α・β列が現在の既存DDCFRと一致しない場合は読み込みを拒否します。

## 出力

結果は `results/DDCFR_MCTS_Exploitability/<UTC日時>/` に保存します。`--output` で別の新規ディレクトリを指定できます。

- `result.json`：設定、探索統計、時間、比較値、最終Exploitability。
- `gamma_schedule.json`：既存DDCFRのα・β・γ列、MCTSが選んだγ列、反復ごとに展開したγ列。再実行に使用できます。
- `training.csv`：両手法の各反復のα・β・γ・τと、`--eval-interval` で評価したExploitability。
- `convergence.csv`：iteration 0、評価間隔、最終iterationでのExploitability。
- `mcts_search.csv`：各完全ロールアウトのγスケジュール、最終Exploitability、探索途中の最良値。
- `convergence.png`：Exploitabilityの収束曲線。縦軸は対数目盛です。
- `gamma.png`：両手法のγ推移。
- `alpha.png`、`beta.png`：両手法のα・β推移。共通スケジュールが重なることを確認できます。
- `mcts_search.png`：MCTSシミュレーション回数に対する最良Exploitability。
- `random_search.csv`：`--random-simulations` を指定した場合のランダム比較。

## 引数

- `--baseline learned|fixed`：比較対象DDCFR。`learned` は `--model` の学習済みモデル、`fixed` は `(1.5, 0, 2)` を使用します。
- `--iterations`：CFR総反復数。
- `--tau`：γを切り替える反復間隔。
- `--simulations`：MCTSの完全スケジュールシミュレーション数。
- `--simulation-budget`：完全ロールアウトに使えるCFR反復数。`0` は無制限。
- `--gamma-range MIN MAX`、`--gamma-step`：MCTS専用のγ候補範囲と格子幅。等間隔候補を作る場合は `--use-gamma-grid` を指定します。
- `--gamma-candidate-values-file`：不等間隔の候補値を含むJSONファイル。既定値はチューニング済み候補リストです。
- `--gamma-candidate-policy`：深さや中心スケジュールから候補を作る方針。既定は `schedule_band_2`。
- `--candidate-policy-schedule`：`schedule_neighborhood_*` / `schedule_band_*` 方針で使う中心スケジュール。
- `--exploration-constant`：UCB1の探索係数。
- `--seed`：既存DDCFR環境のseed。
- `--mcts-seed`：MCTSの展開・ロールアウトseed。
- `--eval-interval`：既存DDCFRと本番CFRのExploitability記録間隔。最終値は必ず記録します。
- `--random-simulations`：任意のランダム探索比較回数。`0` で無効。
- `--gamma-schedule`：保存済みスケジュールを読み込み、MCTS探索を省略します。
- `--model`：学習済みモデルのパス。
- `--output`：結果保存先。

旧 `--max-depth` は木の深さを手動制限するための引数でしたが、新方式では `ceil(iterations/tau)` から自動決定するため廃止しました。旧 `--alpha-range` と `--beta-range` も、両者で共有する既存DDCFRの出力列を使うため廃止しました。
