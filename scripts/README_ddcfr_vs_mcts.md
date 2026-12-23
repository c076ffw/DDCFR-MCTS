# DDCFR と全期間γスケジュールMCTS

`play_ddcfr_vs_mcts.py` は通常実行でMCTSを必ず起動し、γの全ブロックスケジュールを探索します。

1. 学習済みDDCFRモデルを1000反復実行し、反復ごとのα・βと通常DDCFRのExploitabilityを記録します。
2. α・β系列を固定し、既存設定で生成した候補集合を3分割して1本のMCTS木で探索します。序盤は大きいγ、中盤は中央のγ、終盤は小さいγを使い、τ=20なら50個のγからなる完全スケジュールを探索します。
3. 全rolloutのうち終端Exploitabilityが最小のスケジュールを選び、探索終了後に新しいsolverで初期状態から1000反復実行します。

通常の実行例:

```bash
conda activate DDCFR
python scripts/play_ddcfr_vs_mcts.py \
  --baseline learned \
  --iterations 1000 \
  --tau 20 \
  --simulations 2000 \
  --simulation-budget 2000000 \
  --gamma-phase-policy three_phase \
  --seed 0 \
  --eval-interval 5
```

このコマンドは `--gamma-schedule` を指定しないため、保存スケジュールを再生せずにMCTS探索を行います。γ候補生成設定は既定で `configs/mcts_gamma_candidate_generation.json` から読み込みます。

## 探索仕様

- Rootは初期solver状態に対応し、木の深さは `ceil(iterations / tau)` です。
- 各深さは1つのτ反復ブロック、各エッジはそのブロックで使うγを表します。
- 候補生成設定と生成候補値は既存のまま使います。`three_phase`では、候補値を昇順にして候補数が均等になるよう分け、上位群を序盤、中央群を中盤、下位群を終盤に割り当てます。余りは序盤、中盤の順に割り当てます。
- 探索木の深さも可能な限り均等に分け、深さの余りを序盤、中盤の順に割り当てます。1000反復・τ=20では深さ1–17、18–34、35–50が各フェーズに対応します。
- 各フェーズ内ではγの増減を制限しません。候補集合だけを深さに応じて切り替え、MCTS木や探索状態はフェーズ間で共有します。
- `uniform`では全階層で従来どおり生成済み候補集合全体を使います。比較するときは `--gamma-phase-policy uniform` を指定します。
- `three_phase`は候補数3未満をエラーにします。中心スケジュールや過去の最良γによる制限は行いません。
- 子ノードは必要になったときに展開します。全組み合わせは事前生成しません。
- 選択にはUCB1を使い、未展開の候補を選んだ後は、残りブロックのγを同じ候補集合からランダムに選んで完全スケジュールにします。
- Selection、Expansion、Simulationはいずれも現在の深さに対応するフェーズ候補を使います。各rolloutは初期状態の新しいsolverでα・βの固定系列と完全γスケジュールを使い、全反復を実行します。
- 報酬は `(baseline_exploitability - final_exploitability) / max(baseline_exploitability, 1e-12)` です。
- 探索後は訪問数の多いroot子ではなく、実際に評価した完全スケジュールのうちExploitability最小のものを採用します。
- `simulation-budget` は完全rolloutだけを数えます。既定値の `iterations=1000`、`budget=2000000`では2000回の完全rolloutを実行します。短いrolloutは行いません。

探索木の深さは最大50ですが、予算内に実際に展開される深さは候補数と訪問分布によって変わります。各rolloutは木の到達深さにかかわらず1000反復まで評価します。

## γ候補の生成設定

候補設定JSONには生成範囲、個数、配置方法、生成seedと、再現用の候補値リストが入ります。生成設定自体は変更せず、通常の `three_phase` では読み込んだ値リストを候補数に基づいて分割します。`uniform`なら分割せず全深さで全候補を利用します。

対応する配置方法は `linear`、`logarithmic`、`quadratic_low`、`quadratic_high`、`stratified_random`、`uniform_random` です。設定を直接指定する例:

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --gamma-range 0 15 --gamma-count 31 --gamma-spacing quadratic_low
```

ループエンジニアリングの実行:

```bash
python scripts/run_gamma_candidate_loop_engineering.py \
  --iterations 1000 --tau 20 \
  --simulations 76 --simulation-budget 76000 \
  --validation-seeds 0 1 2
```

この実験は通常DDCFRから得た同じα・β系列を全条件で固定し、範囲・候補数・配置方法を変えた候補集合を同じMCTS予算で比較します。上位の候補生成設定は複数のMCTS seedで再評価します。候補生成の範囲を絞るために過去のγスケジュールは使いません。結果には各条件の候補値、全rolloutの報酬と終端値、木の深さ別訪問統計を保存し、選ばれた設定を `best_gamma_candidate_config.json` に出力します。

生成設定を通常実行に指定する例:

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --gamma-candidate-config results/gamma_candidate_loop_engineering/<run>/best_gamma_candidate_config.json
```

## 保存スケジュールの再生

保存済みスケジュールを使う場合だけ、`--gamma-schedule` を指定します。このモードはMCTS探索をスキップし、反復数・τ・α/β系列が保存ファイルと一致することを確認してから本番CFRを再実行します。これは再現用の別モードです。

```bash
python scripts/play_ddcfr_vs_mcts.py \
  --baseline learned --iterations 1000 --tau 20 \
  --gamma-schedule results/DDCFR_MCTS_Exploitability/<run>/gamma_schedule.json \
  --seed 0 --eval-interval 5
```

## 出力

結果は `results/DDCFR_MCTS_Exploitability/<UTC日時>/` に保存します。`--output` で新しい保存先を指定できます。

- `result.json`: 設定、両方式の最終Exploitability、改善率、時間、候補設定、MCTS統計。`mcts_search.phase_summary` にフェーズ境界・候補値・候補数・最小/最大/平均γを、`depth_summary` と `depth_stats` に深さ別ノード数・訪問数を保存します。
- `gamma_schedule.json`: 固定α・β系列、分割前とフェーズ別の候補集合、フェーズ情報、採用された完全γスケジュール。
- `training.csv` / `convergence.csv`: 評価間隔ごとのExploitabilityとパラメータ履歴。
- `mcts_search.csv`: 各完全rolloutの報酬、最終Exploitability、γスケジュール。
- `convergence.png`、`gamma.png`、`alpha.png`、`beta.png`、`mcts_search.png`: 収束と探索履歴の図。

## 主な引数

- `--iterations`, `--tau`: 反復数とγを切り替えるブロック幅。
- `--simulations`, `--simulation-budget`: 要求rollout数と完全rollout予算。
- `--gamma-phase-policy`: `three_phase`（既定）または従来方式の `uniform`。
- `--gamma-candidate-config`: ループエンジニアリングが出力した生成設定。
- `--gamma-range`, `--gamma-count`, `--gamma-spacing`: 候補生成設定をコマンドで上書きする場合に使います。
- `--gamma-candidate-values-file`: 分割前の候補値リストを指定します。利用方法はphase policyに従います。
- `--gamma-schedule`: 明示的な再現時だけ使うスケジュール再生モードです。指定しない通常実行ではMCTSを行います。
- `--seed`, `--mcts-seed`: DDCFR環境とMCTSのseed。
- `--eval-interval`: Exploitabilityの記録間隔。最終反復も必ず記録します。
- `--model`: 学習済みDDCFRモデルのパス。
- `--output`: 新しい結果保存先。
