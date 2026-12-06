# 結果の見方と実行記録

## 指標

`lib.metrics.calc_metrics()` が計算する指標です(`MultiBacktester` の結果の列にもなります)。
年率の指標は、行数 ÷ 暦年から求めた「1年あたりの本数」で換算します(vectorbt の既定値の365本/年では、営業日だけの日足で CAGR が小さく、シャープレシオが大きく出るため)。

### 口座単位(含み損益を含む)

| 列 | 意味 |
| :--- | :--- |
| `total_return` | 評価期間の総リターン |
| `cagr` | 年率リターン(年平均成長率) |
| `max_drawdown` | 最大ドローダウン(資産の高値からの最大の下落率) |
| `sharpe` | シャープレシオ(リターン ÷ 変動の大きさ、年率) |
| `sortino` | ソルティノレシオ(下落の変動だけで割ったもの) |
| `exposure` | 終値時点でどれかの銘柄を保有していた日の割合 |
| `avg_gross_exposure` | 終値時点の「保有額 ÷ 資産」の日ごとの平均(資金共有モードの株式比率) |

### トレード単位(決済済みのトレードだけ)

| 列 | 意味 |
| :--- | :--- |
| `num_trades` | 決済済みのトレードの数 |
| `open_trades` | 期間の最後に保有中のトレードの数 |
| `win_rate` | 勝率 |
| `profit_factor` | 総利益 ÷ 総損失 |
| `expectancy` | 1トレードあたりの平均損益(金額) |
| `avg_trade_return` | 1トレードあたりの平均リターン |

期間の最後に保有中のトレードは、含み損益で勝ち負けが決まり、データの終了日だけで値が変わるため、トレード単位の指標には入れません。

### エントリー注文

| 列 | 意味 |
| :--- | :--- |
| `entry_orders` | エントリー注文の数(保有中に出たシグナルは数えない) |
| `entry_dropped` | 捨てられた注文の数(1単元に届かない、現金が足りないなど) |
| `entry_fill_rate` | 約定率 |

約定率が低いと、シグナルが出たのに買えなかった取引が成績から抜け落ちています。初期資金を増やすなどで改善してから評価します。

### 買い持ちとの比較

| 列 | 意味 |
| :--- | :--- |
| `bh_total_return` / `bh_cagr` / `bh_max_drawdown` / `bh_sharpe` | 同じ銘柄・同じ評価期間・同じ取引コストで買い持ちした場合の指標 |
| `excess_cagr` | 戦略の CAGR − 買い持ちの CAGR |
| `beat_bh_ratio`(集計) | 買い持ちより CAGR が高かった銘柄の割合 |

買い持ちは、評価期間の初日の始値(スリッページ込み)で現金の全額を買い、最終日の終値で評価します。
vectorbt の `stats()` の `Benchmark Return` は終値から終値でコストもないため、比較には使いません。

## 表示・出力の関数

`Backtester` は出力の処理を持たないので、結果の `Portfolio` を `lib.report` の関数に渡します。

| 関数 | 内容 |
| :--- | :--- |
| `print_summary(portfolio)` | 統計のサマリと最新の注文を表示 |
| `print_benchmark_comparison(portfolio, benchmarks)` | 戦略と買い持ちの指標を並べて表示 |
| `orders_table()` / `trades_table()` | 注文・トレードの表 |
| `save_orders_csv()` / `save_trades_csv()` | 注文・トレードを CSV に保存 |
| `chart_table()` / `save_chart_to_sheet()` | 株価・指標・シグナル・約定を結合した表 |
| `save_table_to_sheet()` / `append_row_to_sheet()` | 任意の表・1行をスプレッドシートに書く |
| `show(portfolio)` | vectorbt のグラフを表示 |

年率の指標を自分で表示するときも、`portfolio.stats()` を直接呼ばずに `lib.metrics.portfolio_stats()` を使います。

## 実行記録(runs/)

`strategy01_multi` は、実行するたびに `runs/<実行 ID>/` を作ります。実行 ID は日本時間の開始時刻とスクリプト名です。

| ファイル | 内容 |
| :--- | :--- |
| `config.toml` | 使った設定ファイルのコピー |
| `run.json` | commit、未 commit の変更の有無、`--set`、再現用のコマンド、反映後の設定、取得モード、主な結果 |
| `*.csv` | 結果の表 |

あわせて、1実行1行の一覧 `runs/index.csv` とスプレッドシートの `Runs` シートに1行追記します。

| 列 | 内容 |
| :--- | :--- |
| `run_id` / `status` | 実行 ID と、完了(`completed`)か失敗(`failed`)か |
| `commit` / `dirty` | 実行したコードの commit と、未 commit の変更があったか |
| `runner` / `ci_run_url` | 実行した場所(`local` / `actions`)と、Actions の実行ページ |
| `num_combinations` | この実行で試した組み合わせの数 |
| `cumulative_trials` | 同じスクリプトで試した組み合わせの数の累計(失敗した実行も含む) |
| `params` / `best_*` | 設定の要約と、`sharpe_median` が最も高い組の主な指標 |

`runs/` は株価由来の値が入るため、Git で管理しません(このリポジトリは public)。

!!! tip "再現する"
    `run.json` の commit を checkout し、同じキャッシュ(`TRADING_DATA_MODE=offline`)で、記録されたコマンドを実行すると同じ結果になります。
    `dirty` が true の実行は、未 commit の変更が入っていたので完全には再現できません。
