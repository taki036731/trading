# 複数銘柄・パラメータグリッド

1銘柄でうまくいった戦略が、たまたまその銘柄に合っていただけかもしれません。
多くの銘柄・パラメータで試して、銘柄横断で傾向を見ます。

## コマンドで実行する(strategy01_multi)

`tools/strategy01_multi.py` は、strategy01 をユニバース(銘柄リスト)の全銘柄 × パラメータのグリッドで実行します。

```bash
# 既定の設定(configs/strategy01_multi/default.toml)で実行
python -m tools.strategy01_multi

# データを読まずに、設定と組み合わせの数だけを確認
python -m tools.strategy01_multi --dry-run

# 一部だけ上書き。カンマ区切りはリスト(グリッド)になる
python -m tools.strategy01_multi --set trailing=true,false --set universe=large5

# メモを残す(実行記録に入る)
python -m tools.strategy01_multi --set use_tp=false --note "利確なしを試す"
```

| オプション | 内容 |
| :--- | :--- |
| `--config` | 設定ファイル(TOML)のパス |
| `--set KEY=VALUE` | 設定の上書き(何回でも指定できる)。値は見た目で bool / int / float / 文字列になる |
| `--note` | 実行のメモ |
| `--dry-run` | データを読まずに、設定と組み合わせの数を表示して終わる |
| `--runs-dir` | 実行記録を置くフォルダ(既定値は `runs`) |

### 設定ファイル

```toml
universe = "jpx_stratified_100"   # universes/<名前>.csv
data_start = "2010-01-01"         # 株価を読み始める日(ウォームアップ用)
eval_start = "2016-06-25"         # 評価期間
# eval_end = "2025-12-31"
init_cash = 10_000_000
fees = 0.0
slippage = 0.001
save_to_sheet = true              # スプレッドシートにも出すか

[market]                          # 地合いフィルタの参照元(1306.T)
short = 50
long = 200
data_from = "2015-01-06"

[params]                          # 独立モードのグリッド。値1つなら固定、リストなら全組み合わせ
short = [5, 10]
long = [20, 50]
tp_mult = [3, 4]
market_filter = [false, true]
sl_mult = 2
risk_per_trade = 0.02
trailing = false
use_tp = true
atr_period = 15
atr_lower = 1.5
atr_upper = 5

[portfolio]                       # 資金共有モードの1組
short = 5
long = 20
tp_mult = 4
market_filter = false

[[portfolio.compare]]             # 資金共有モードで比較表に並べる別の組(差分で書く)
label = "strategy + 地合いフィルタ"
market_filter = true
```

- `--set` のドットなしのキーは、最上位のキーでなければ `[params]` に入ります。資金共有モードは `--set portfolio.trailing=true` のように指定します
- 書かなかったキーは、strategy01 と同じ既定値になります
- 打ち間違いや `short >= long` などの矛盾は、データを読む前にエラーになります

!!! warning "組み合わせを増やしすぎない"
    試した組み合わせが多いほど、偶然良く見える組み合わせが見つかりやすくなります。
    試した数の累計は実行記録の `cumulative_trials` に残るので、結果を評価するときに考慮してください。

### 出力

結果は `runs/<実行 ID>/` に出ます([結果の見方と実行記録](results.md) を参照)。

| ファイル | 内容 |
| :--- | :--- |
| `multi_summary.csv` | 1行1実行(銘柄 × パラメータ)の指標 |
| `multi_by_params.csv` | パラメータごとの銘柄横断の集計 |
| `multi_by_size.csv` / `multi_by_sector.csv` | パラメータ × 規模区分 / 業種ごとの集計 |
| `multi_portfolio_trades.csv` | 資金共有モードの取引履歴 |
| `multi_benchmark.csv` | 資金共有モードと、等金額の買い持ち・1306.T の買い持ちの比較 |

## Python から使う(MultiBacktester)

戦略は「パラメータを受け取って新しい `Backtester` を返す関数(factory)」として渡します。

```python
from lib.backtester import Backtester
from lib.multi_backtester import MultiBacktester, load_universe
from lib.universe import data_from_map, load_universe_file, universe_path
# 部品(MAIndicator など)のインポートは、はじめてのバックテストと同じなので省略


def factory(short: int = 5, long: int = 20, tp_mult: float = 4) -> Backtester:
    return Backtester(
        indicators=[MAIndicator("EMA", short, long), ATRIndicator(15)],
        entries=[GoldenCrossSignal(), ATRConditionSignal(lower=1.5, upper=5)],
        exits=[DeadCrossSignal()],
        tp=AtrTakeProfit(tp_mult),
        sl=AtrStopLoss(2),
        position_sizer=RiskPercentageSizer(0.02),
        init_cash=10_000_000,
    )


universe = load_universe_file(universe_path("large5"))
data = load_universe(universe["ticker"], start="2010-01-01", data_from=data_from_map(universe))

mb = MultiBacktester(factory, {"short": [5, 10], "long": [20, 50]})
```

### 独立モード: 銘柄ごとに別の口座

```python
summary = mb.run_independent(data, start="2016-06-25")  # 1行1実行の指標
by_params = mb.aggregate(summary)                        # パラメータごとの中央値・平均など
```

- `run_independent()` は、銘柄ごとの買い持ちの指標(`bh_cagr` など)と、買い持ちとの差 `excess_cagr` も足します
- `aggregate()` は、取引0回の銘柄を中央値・平均から除き、件数を `zero_trade_tickers` に出します。
  `beat_bh_ratio` は買い持ちより CAGR が高かった銘柄の割合です
- 業種・規模別に見るときは、`lib.universe.attach_attributes()` で `sector` / `size` を結合してから `aggregate(summary, by=["size"])` とします

### 資金共有モード: 全銘柄で1つの口座

```python
portfolio = mb.run_portfolio(data, params={"short": 5, "long": 20}, start="2016-06-25")
```

実際の運用に近い形で、全銘柄の売買を1つの口座の現金で行います。

- `RiskPercentageSizer` などの割合のサイズは、**現金残高**に対する割合になります
- 同じ日に複数の買いが重なって現金が足りないときは、サイズの小さい順に先着です(同じならユニバースの並び順)
- 場中の損切り/利確で売った代金は、**翌日の買いから**使えます(同じ日の始値の買いに使うと、未来の情報が混ざるため)。
  シグナルで始値で売った代金は、同じ日の買いに使えます
- そのため、買いのある日は足を2行(元の日付と 12:00)に分けて計算します。`Portfolio` のインデックスに 12:00 の行が入るので、
  シャープレシオなど行ごとのリターンを使う指標は、日次で計算した値から少しずれます(CAGR と最大ドローダウンはずれません)
