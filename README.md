# DDCFR-MCTS

> Dynamic Discounted Counterfactual Regret Minimization with Monte Carlo Tree Search <br>
> DDCFRにおける割引パラメータの決定方法をMCTSに変更した実装

## 研究の概要と目的

本研究では、Kuhn Pokerを対象に、学習済みDynamic Discounted Counterfactual Regret Minimization（DDCFR）が出力する `alpha`・`beta` を固定し、MCTSで全期間の `gamma` スケジュールを探索する。目的は1000反復終了時点のExploitability（戦略の攻略されやすさ）を低減することである。

主な実装は次の2方式である。

1. **全期間γスケジュール探索（主方式）**：既存DDCFRから得た1000個の `alpha`・`beta` を固定し、50区間分のγスケジュール全体をMCTSで探索する。通常実行では探索後に最良の完全スケジュールを初期状態から再実行する。
2. **連続パラメータ探索（別実験）**：別スクリプトで次ブロックの `alpha`・`beta`・`gamma` を選ぶ。主方式とは異なる実験経路である。

研究上の狙いは、あらかじめ学習したモデルに任せていた割引スケジュールの決定を、最終Exploitabilityを評価する探索に置き換えられるか検証することにある。MCTSは限られたシミュレーションで候補を調べる近似探索であり、連続空間や全スケジュールに対する大域最適性を保証しない。

## 主な実装ファイル

以下は `main` と `new-mcts` のGit履歴を比較して確認できる、研究用コード・設定・テストの主な変更箇所である。`results/` 以下には実験で生成したデータも含まれる。

| ファイル | 役割 |
| --- | --- |
| [`ddcfr/mcts/full_horizon_mcts.py`](ddcfr/mcts/full_horizon_mcts.py) | 連続パラメータ探索のMCTS。UCB1による選択、Progressive Widening、終端までのrollout評価を実装。 |
| [`ddcfr/mcts/gamma_schedule_mcts.py`](ddcfr/mcts/gamma_schedule_mcts.py) | ブロックごとのgamma列を探索するMCTS。 |
| [`ddcfr/mcts/gamma_candidates.py`](ddcfr/mcts/gamma_candidates.py) | γ候補の範囲・個数・配置方法を再現可能な設定として生成・読込。 |
| [`ddcfr/mcts/simulator.py`](ddcfr/mcts/simulator.py) | solverの複製、探索用パラメータの適用、仮実行を補助。 |
| [`ddcfr/utils/convergence.py`](ddcfr/utils/convergence.py) | 実測ExploitabilityのCSV記録と収束グラフの出力。 |
| [`scripts/run_continuous_mcts_parameter_search.py`](scripts/run_continuous_mcts_parameter_search.py) | 連続パラメータ探索の実行入口。 |
| [`scripts/play_ddcfr_vs_mcts.py`](scripts/play_ddcfr_vs_mcts.py) | 既存DDCFRとgammaスケジュール探索を実行し、性能を比較。 |
| [`scripts/run_gamma_candidate_loop_engineering.py`](scripts/run_gamma_candidate_loop_engineering.py) | gamma候補の範囲・配置・候補生成方針を複数条件で比較。 |
| [`scripts/run_gamma_candidate_iterative_refinement.py`](scripts/run_gamma_candidate_iterative_refinement.py) | 過去実験の再現用スクリプト。通常探索では使用しない。 |
| [`configs/mcts_gamma_candidate_generation.json`](configs/mcts_gamma_candidate_generation.json) | γ候補と生成設定。既定の3フェーズ方式では候補数で3分割して使う。 |
| [`tests/test_ddcfr_vs_mcts.py`](tests/test_ddcfr_vs_mcts.py)、[`tests/test_gamma_schedule_mcts.py`](tests/test_gamma_schedule_mcts.py) | 比較処理とgammaスケジュール探索のテスト。 |
| [`scripts/README_ddcfr_vs_mcts.md`](scripts/README_ddcfr_vs_mcts.md) | gammaスケジュール比較の引数、探索、出力に関する詳細説明。 |

## 環境構築

初回はConda環境を作成し、有効化する。

```bash
bash scripts/install.sh
conda activate DDCFR
```

## 別実験：ブロック単位の連続パラメータ探索

[`scripts/run_continuous_mcts_parameter_search.py`](scripts/run_continuous_mcts_parameter_search.py) は、主方式とは別に、次ブロックの `alpha`・`beta`・`gamma` を探索する。`tau` は固定設定であり探索しない。各rolloutは終端まで実行して評価するが、本番では選んだブロックだけ適用し、次ブロックで再探索する。このため本README冒頭の全期間γスケジュール探索とは別の実験である。

既定値は1000反復、最大12シミュレーション、木の深さ5、`tau=20`、seed 0、探索範囲 `alpha: [1,2]`、`beta: [-1,0]`、`gamma: [25,30]`。詳細は [full_horizon_mcts.py](ddcfr/mcts/full_horizon_mcts.py) と実行スクリプトを参照。

### 強さの収束状況の記録とグラフ

上記スクリプトは、初期状態（iteration 0）と実際のDDCFR更新後の **exploitability** を記録する。値が小さいほど相手に攻略されにくい戦略を表す。MCTS内の仮実行の評価値は、この収束曲線には含めない。

結果は実行ごとに `results/ContinuousMCTS/KuhnPoker/<UTC日時>/` に保存する。

- `convergence.csv`: 反復回数、exploitability、開始からの経過秒数、適用した `alpha, beta, gamma, tau`。`tau` は選択されたブロックの長さで、初期状態のパラメータ欄は空欄。経過時間にはMCTS探索・評価・グラフ保存の時間を含む。
- `convergence.png`: 横軸をDDCFRの反復回数、縦軸をexploitabilityの対数目盛にしたグラフ。

CSVは評価のたびに書き出し、グラフは各ブロック終了時と終了処理で更新する。Ctrl+Cで停止した場合も、それまでに記録した測定値とグラフを残す。デフォルトは毎反復評価で、`--eval-interval` で間隔を変更できる。初期状態・各ブロック末尾・最終反復は、指定間隔にかかわらず記録する。

保存先を指定した場合、既存の `convergence.csv` は上書きしない。再実行時は別の保存先を指定するか、`--output-dir` を省略する。

### 全期間γスケジュール探索

通常実行はMCTSを一度実行し、生成済みγ候補を序盤・中盤・終盤に分けて完全スケジュールを探索する。フェーズ内のγの上下は許容する。全階層で同じ集合を使う従来方式は `--gamma-phase-policy uniform` で選べる。

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --baseline learned --iterations 1000 --tau 20 \
  --simulations 2000 --simulation-budget 2000000 \
  --gamma-phase-policy three_phase \
  --seed 0 --eval-interval 5
```

候補集合の範囲・個数・配置方法は `configs/mcts_gamma_candidate_generation.json` で管理する。ループエンジニアリングは同一予算で候補生成設定を比較し、上位設定を複数のMCTS seedで再評価する。過去のγスケジュールを候補生成に使わない。

`--gamma-schedule` を明示した場合だけ、探索をスキップして保存済みスケジュールを再生する。これは再現専用モードであり、通常コマンドには含めない。

結果は `results/DDCFR_MCTS_Exploitability/<UTC日時>/` に保存する。`result.json` には両方式の最終Exploitabilityと改善率、分割前・フェーズ別のγ候補、α・β系列、探索統計、深さ別ノード数と訪問数、全rolloutの結果と各処理時間を保存する。`convergence.csv` と `training.csv` には5反復ごとの実測推移、`mcts_search.csv` には完全rolloutごとの報酬と終端Exploitabilityを保存する。


実行引数、ループエンジニアリング、保存物の詳細は [gammaスケジュール探索の説明](scripts/README_ddcfr_vs_mcts.md) を参照。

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

We use games implemented by [OpenSpiel](https://github.com/deepmind/open_spiel) [1] and [PokerRL](https://github.com/EricSteinberger/PokerRL) [2]. To easily run the code for training, we provide a unified interface. Each experiment will generate an experiment id `logid` and create a unique directory in `logs/es`. Models will be stored in the folder `logs/es/{log_id}/model`.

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

We use games implemented by [OpenSpiel](https://github.com/deepmind/open_spiel) [1] and [PokerRL](https://github.com/EricSteinberger/PokerRL) [2].  To easily run the code for training, we provide a unified interface. Each experiment will generate an experiment id `logid` and create a unique directory in `logs/es`.  Models will be stored in the folder `logs/es/{log_id}/model `.
You can modify the configuration in the following ways:

1. Modify the Markov decision process. Edit the file `ddcfr/cfr/cfr_env.py`.
2. Modify the type and number of training games. Specify your game in `ddcfr/game/game_config.py:get_train_configs`.
3. Modify the hyperparameters. Edit the file `scripts/train_es.py`.
4. Train on distributed servers. Follow the instruction of [ray](https://docs.ray.io/en/master/cluster/cloud.html#cluster-private-setup) to set up your private cluster and set `ray.init(address="auto")` in `scripts/train_es.py`.


## Test learned discounting schemes by DDCFR

Testing learned DDCFR discounting schemes uses the selected experiment and model id. The results are saved in `results`.

## Test the learned discounting scheme in paper

The learned discounting scheme described in the paper can also be evaluated; results are saved in `results`.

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
