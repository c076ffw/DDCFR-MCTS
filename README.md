# DDCFR-MCTS

> Dynamic Discounted Counterfactual Regret Minimization with Monte Carlo Tree Search <br>
> DDCFRにおける割引パラメータの決定方法をMCTSに変更した実装

## 研究の概要と目的

本研究では、Kuhn Pokerを対象に、Dynamic Discounted Counterfactual Regret Minimization（DDCFR）の割引パラメータをMonte Carlo Tree Search（MCTS）で探索する。DDCFRでは反復ごとに後悔と戦略の重みを調整する。本実装では、その調整に使う `alpha`、`beta`、`gamma` のスケジュールを探索対象とし、最終時点のExploitability（戦略の攻略されやすさ）が小さくなる設定を探す。

主な実装は次の2方式である。

1. **連続パラメータ探索**：MCTSで `(alpha, beta, gamma, tau)` を選び、選択した設定で `tau` 反復進めてから再探索する。各候補は最終反復まで仮実行して評価する。
2. **gammaスケジュール探索**：既存DDCFRから得た `alpha`・`beta` の列を固定し、反復区間ごとの `gamma` 列をMCTSで探索する。既存DDCFRの結果と、探索スケジュールを使ったDDCFRの結果を比較する。

研究上の狙いは、あらかじめ学習したモデルに任せていた割引スケジュールの決定を、最終Exploitabilityを評価する探索に置き換えられるか検証することにある。MCTSは限られたシミュレーションで候補を調べる近似探索であり、連続空間や全スケジュールに対する大域最適性を保証しない。

## 主な実装ファイル

以下は `main` と `new-mcts` のGit履歴を比較して確認できる、研究用コード・設定・テストの主な変更箇所である。`results/` 以下には実験で生成したデータも含まれる。

| ファイル | 役割 |
| --- | --- |
| [`ddcfr/mcts/full_horizon_mcts.py`](ddcfr/mcts/full_horizon_mcts.py) | 連続パラメータ探索のMCTS。UCB1による選択、Progressive Widening、終端までのrollout評価を実装。 |
| [`ddcfr/mcts/gamma_schedule_mcts.py`](ddcfr/mcts/gamma_schedule_mcts.py) | ブロックごとのgamma列を探索するMCTS。 |
| [`ddcfr/mcts/gamma_candidate_policies.py`](ddcfr/mcts/gamma_candidate_policies.py) | gamma探索で深さや中心スケジュールに応じて候補を絞る方針を実装。 |
| [`ddcfr/mcts/simulator.py`](ddcfr/mcts/simulator.py) | solverの複製、探索用パラメータの適用、仮実行を補助。 |
| [`ddcfr/utils/convergence.py`](ddcfr/utils/convergence.py) | 実測ExploitabilityのCSV記録と収束グラフの出力。 |
| [`scripts/run_continuous_mcts_parameter_search.py`](scripts/run_continuous_mcts_parameter_search.py) | 連続パラメータ探索の実行入口。 |
| [`scripts/play_ddcfr_vs_mcts.py`](scripts/play_ddcfr_vs_mcts.py) | 既存DDCFRとgammaスケジュール探索を実行し、性能を比較。 |
| [`scripts/run_gamma_candidate_loop_engineering.py`](scripts/run_gamma_candidate_loop_engineering.py) | gamma候補の範囲・配置・候補生成方針を複数条件で比較。 |
| [`scripts/run_gamma_candidate_iterative_refinement.py`](scripts/run_gamma_candidate_iterative_refinement.py) | 既存の探索結果を初期値としてgammaスケジュールを反復改善。 |
| [`configs/mcts_gamma_candidates_best.json`](configs/mcts_gamma_candidates_best.json)、[`configs/mcts_gamma_candidate_center_best.json`](configs/mcts_gamma_candidate_center_best.json) | gamma候補値と候補方針の中心スケジュール。 |
| [`tests/test_ddcfr_vs_mcts.py`](tests/test_ddcfr_vs_mcts.py)、[`tests/test_gamma_schedule_mcts.py`](tests/test_gamma_schedule_mcts.py) | 比較処理とgammaスケジュール探索のテスト。 |
| [`scripts/README_ddcfr_vs_mcts.md`](scripts/README_ddcfr_vs_mcts.md) | gammaスケジュール比較の引数、探索、出力に関する詳細説明。 |

## 環境構築

初回はConda環境を作成し、有効化する。

```bash
bash scripts/install.sh
conda activate DDCFR
```

## 全イテレーションを考慮したMCTSによるパラメータ探索

Kuhn Pokerで、MCTSにより次のブロックの `(alpha, beta, gamma, tau)` を選び、`tau` イテレーション進めてから再探索する。各探索では、現在のイテレーションから指定した**最終イテレーションまで**solverのコピーを進め、終端のexploitabilityを評価する。これにより、ブロックごとの逐次選択を続けながら、最終結果を考慮してパラメータを決める。

```bash
conda activate DDCFR
python scripts/run_continuous_mcts_parameter_search.py
```

デフォルトは1000イテレーション、最大12シミュレーション、木の深さ5、`tau=20`、乱数seed 0。探索範囲は `alpha: [1, 2]`、`beta: [-1, 0]`、`gamma: [25, 30]`。`tau` イテレーションの間は同じパラメータを使い、最後のブロックは残りのイテレーション数に合わせて短くする。

小さい設定で動作確認する場合は、コマンドラインから設定を変更できる。

```bash
python scripts/run_continuous_mcts_parameter_search.py \
  --iterations 20 --simulations 5 --max-depth 2 --tau 5 --seed 0
```

報酬は、探索開始時と終端のexploitabilityの常用対数の差。`--max-depth` はMCTSの木を保持する深さの上限で、rolloutの終了地点ではない。木の深さ上限に達しても、rolloutは `--iterations` で指定した終端まで続ける。最後に、根の子のうち訪問回数が最も多いパラメータを次のブロックに採用する。

探索ごとの計算量は `--simulation-budget` で制限できる。これは1回の探索中に仮実行するDDCFRイテレーション数の予算で、未指定時は `max(iterations, simulations * max_depth * tau)`（既定値では1200）。残りイテレーション数を `R`、予算を `B` とすると、シミュレーション数を `min(simulations, B // R)` に減らす。評価する終端は短くしない。予算は少なくとも1シミュレーションを完了できる値、すなわち初回は `--iterations` 以上にする必要がある。`--simulation-budget 0` を指定すると予算による制限を解除する。

予算なしの場合、全体イテレーション数を `N`、シミュレーション数を `S`、従来の探索先読み幅を `H = max_depth * tau` とすると、従来方式の概算は `S * N * H / tau`、各rolloutを最終反復まで進める方式は `S * N * (N + tau) / (2 * tau)`（`N` が `tau` の倍数の場合）となる。これは仮想イテレーション数の概算で、木の共有、solverの複製・評価コスト、実行時間を表すものではない。

選択するパラメータは有限回の探索による近似であり、連続パラメータ空間の大域的な最適解は保証しない。各ブロックで選んだパラメータ、実際に完了したシミュレーション数・仮想イテレーション数、最良rolloutの終端exploitabilityを表示する。最良rolloutの値は探索中に評価した続きを使った診断値であり、その後の再探索を含む実行全体の最終値の予測ではない。実行後には実測の最終exploitabilityと各ブロックの履歴を表示する。

実行設定とブロックごとの再探索は `scripts/run_continuous_mcts_parameter_search.py`、探索木・候補生成・UCB選択・終端評価・報酬の集計は `ddcfr/mcts/full_horizon_mcts.py`、solverの複製とパラメータ適用は `ddcfr/mcts/simulator.py` が担当する。旧連続MCTSの実装と専用確認スクリプトは削除し、必要な共通処理を `full_horizon_mcts.py` に集約している。

### 強さの収束状況の記録とグラフ

上記スクリプトは、初期状態（iteration 0）と実際のDDCFR更新後の **exploitability** を記録する。値が小さいほど相手に攻略されにくい戦略を表す。MCTS内の仮実行の評価値は、この収束曲線には含めない。

結果は実行ごとに `results/ContinuousMCTS/KuhnPoker/<UTC日時>/` に保存する。

- `convergence.csv`: 反復回数、exploitability、開始からの経過秒数、適用した `alpha, beta, gamma, tau`。`tau` は選択されたブロックの長さで、初期状態のパラメータ欄は空欄。経過時間にはMCTS探索・評価・グラフ保存の時間を含む。
- `convergence.png`: 横軸をDDCFRの反復回数、縦軸をexploitabilityの対数目盛にしたグラフ。

CSVは評価のたびに書き出し、グラフは各ブロック終了時と終了処理で更新する。Ctrl+Cで停止した場合も、それまでに記録した測定値とグラフを残す。デフォルトは毎反復評価で、`--eval-interval` で間隔を変更できる。初期状態・各ブロック末尾・最終反復は、指定間隔にかかわらず記録する。

```bash
python scripts/run_continuous_mcts_parameter_search.py \
  --iterations 100 --simulations 5 --max-depth 2 --tau 5 \
  --eval-interval 5 --output-dir results/my_convergence_run
```

保存先を指定した場合、既存の `convergence.csv` は上書きしない。再実行時は別の保存先を指定するか、`--output-dir` を省略する。

### 既存DDCFRとgammaスケジュール探索の比較

既定の比較実行は次のとおり。`learned` ベースラインを使うため、既定パス `models/model.pkl` に学習済みモデルが必要である。別の場所にある場合は `--model` で指定する。

```bash
python scripts/play_ddcfr_vs_mcts.py
```

モデルなしで小さく実行する場合は、固定パラメータベースラインを使える。

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --baseline fixed --iterations 100 --tau 20 \
  --simulations 5 --simulation-budget 500 \
  --gamma-candidate-policy all --eval-interval 5
```

比較結果は `results/DDCFR_MCTS_Exploitability/<UTC日時>/` に保存する。`--output` で別の新規ディレクトリを指定できる。

| ファイル | 見方 |
| --- | --- |
| `result.json` | 実験条件、時間、探索統計、最終比較値。`comparison.improvement_rate_percent` が正ならMCTS側の最終Exploitabilityが低く、負なら既存DDCFR側が低い。 |
| `convergence.csv` / `convergence.png` | 両手法の反復ごとの実測Exploitability。グラフは縦軸が対数目盛で、同じ反復数で低い曲線ほど攻略されにくい。 |
| `training.csv` | 評価した反復での `alpha`、`beta`、`gamma`、`tau`、Exploitability。 |
| `gamma_schedule.json` | 既存DDCFRのスケジュールとMCTSが選んだgamma列。`--gamma-schedule` に渡して探索を省いた再実行に使える。 |
| `mcts_search.csv` / `mcts_search.png` | MCTSの各完全rolloutの最終Exploitabilityと、探索の進行に伴う最良値。実行全体の比較は `result.json` と `convergence` を見る。 |
| `gamma.png`、`alpha.png`、`beta.png` | 反復に沿った各パラメータの推移。 |

`--eval-interval N` で評価間隔を指定する。初期状態と最終反復は必ず記録する。ランダムスケジュールとの比較を追加する場合は `--random-simulations N` を指定する。

候補生成方針の複数条件比較は `python scripts/run_gamma_candidate_loop_engineering.py`、既存候補からの反復改善は `python scripts/run_gamma_candidate_iterative_refinement.py` で実行する。どちらも学習済みモデルを使い、既定ではそれぞれ `results/gamma_candidate_loop_engineering/<UTC日時>/`、`results/gamma_candidate_iterative_refinement/<UTC日時>/` に `loop_results.json` を保存する。完了時には候補値・スケジュールや推奨実行コマンドも保存する。詳細は [gammaスケジュール比較の説明](scripts/README_ddcfr_vs_mcts.md) を参照。

## Original DDCFR

本リポジトリは、以下のDDCFR実装をベースとしている。

[Original DDCFR Repository]https://github.com/rpSebastian/DDCFR.git

> Dynamic Discounted Counterfactual Regret Minimization <br>
> Hang Xu<sup>*</sup> , Kai Li<sup>*,#</sup>, Haobo Fu, Qiang Fu, Junliang Xing<sup>#</sup>, Jian Cheng <br>
> ICLR 2024 (Spotlight)

## Branches

* `baseline-original`: 元のDDCFR実装

---

# Dynamic Discounted Counterfactual Regret Minimization

> Dynamic Discounted Counterfactual Regret Minimization <br>
> Hang Xu<sup>*</sup> , Kai Li<sup>*,#</sup>, Haobo Fu, Qiang Fu, Junliang Xing<sup>#</sup>, Jian Cheng <br>
> ICLR 2024 (Spotlight)

## Install DDCFR

Install miniconda3 from [the official website](https://docs.conda.io/en/latest/miniconda.html) and run the following script:

```shell
bash scripts/install.sh
```

## Train DDCFR

We use games implemented by [OpenSpiel](https://github.com/deepmind/open_spiel) [1] and [PokerRL](https://github.com/EricSteinberger/PokerRL) [2]. To easily run the code for training, we provide a unified interface. Each experiment will generate an experiment id `logid` and create a unique directory in `logs/es`. Models will be stored in the folder `logs/es/{log_id}/model`. Run the following script to start training.

```bash
conda activate DDCFR
python scripts/train_es.py with save_log=True
```


# Dynamic Discounted Counterfactual Regret Minimization

> Dynamic Discounted Counterfactual Regret Minimization <br>
> Hang Xu<sup>\*</sup> , Kai Li<sup>\*,\#</sup>, Haobo Fu, Qiang Fu, Junliang Xing<sup>#</sup>, Jian Cheng <br>
> ICLR 2024 (Spotlight)

## Install DDCFR

Install miniconda3 from [the official website](https://docs.conda.io/en/latest/miniconda.html) and run the following script:

```shell
bash scripts/install.sh
```

## Train DDCFR

We use games implemented by [OpenSpiel](https://github.com/deepmind/open_spiel) [1] and [PokerRL](https://github.com/EricSteinberger/PokerRL) [2].  To easily run the code for training, we provide a unified interface. Each experiment will generate an experiment id `logid` and create a unique directory in `logs/es`.  Models will be stored in the folder `logs/es/{log_id}/model `.  Run the following script to start training.
```bash
conda activate DDCFR
python scripts/train_es.py with save_log=True
```

You can modify the configuration in the following ways:

1. Modify the Markov decision process. Edit the file `ddcfr/cfr/cfr_env.py`.
2. Modify the type and number of training games. Specify your game in `ddcfr/game/game_config.py:get_train_configs`.
3. Modify the hyperparameters. Edit the file `scripts/train_es.py`.
4. Train on distributed servers. Follow the instruction of [ray](https://docs.ray.io/en/master/cluster/cloud.html#cluster-private-setup) to set up your private cluster and set `ray.init(address="auto")` in `scripts/train_es.py`.
5. Train DDCFR using Reinforcement Learning instead of Evolutionary Strategies. Run the following script:
```bash
conda activate DDCFR
python scripts/run_ppo.py with save_log=True
```


## Test learned discounting schemes by DDCFR

Run the following script to test discounting schemes learned by DDCFR, where `logid` is the generated unique experiment id, and `model_id` is the selected model id. The results are saved in the folder `results`.

```bash
bash scripts/test_es_model.sh {experiment id} {model_id}
```

If the model is trained using Reinforcement Learning, run the following script instead:
```bash
bash scripts/test_rl_model.sh {experiment id} {model_id}
```

## Test the learned discounting scheme in paper

Run the following script to test learned discounting scheme in paper. The results are saved in the folder `results`.
```bash
bash scripts/test_learned_model.sh
```

## Citing
If you use DDCFR in your research, you can cite it as follows:
```
@inproceedings{DDCFR,
  title     = {Dynamic Discounted Counterfactual Regret Minimization},
  author    = {Hang, Xu and Kai, Li and Haobo, Fu and Qiang, Fu and Junliang, Xing and Jian Cheng},
  booktitle = {International Conference on Learning Representations},
  year      = {2024},
  pages     = {1--18}
}
```

## References

[1] Lanctot, M.; Lockhart, E.; Lespiau, J.-B.; Zambaldi, V.; Upadhyay, S.; P´erolat, J.; Srinivasan, S.; Timbers, F.; Tuyls, K.; Omidshafiei, S.; Hennes, D.; Morrill, D.; Muller, P.; Ewalds, T.; Faulkner, R.; Kram´ar, J.; Vylder, B. D.; Saeta, B.; Bradbury, J.; Ding, D.; Borgeaud, S.; Lai, M.; Schrittwieser, J.; Anthony, T.; Hughes, E.; Danihelka, I.; and Ryan-Davis, J. 2019. OpenSpiel: A Framework for Reinforcement Learning in Games. CoRR, abs/1908.09453.

[2] Steinberger, E. 2019. PokerRL. https://github.com/TinkeringCode/PokerRL.
