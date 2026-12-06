# はじめてのバックテスト

基準となるサンプル `tools/strategy01.py` を動かし、中身を読んでいきます。売買ルールの詳細は [strategy01 売買ルール](../strategy01.md) にあります。

## 実行する

```bash
python -m tools.strategy01
```

7203.T(トヨタ)の株価を取得し、次のものを出します。

- 統計のサマリ(総リターン、最大ドローダウン、勝率など)と最新の注文
- 7203.T と 1306.T(TOPIX 連動 ETF)の買い持ちとの比較表
- 注文履歴の CSV(`vectorbt_orders.csv`)
- スプレッドシートの `Chart` / `Orders` / `Trades` シート(`.env` を設定した場合)

## コードを読む

### 1. 株価データを読む

```python
from lib import data_loader as dl
from lib import setup_logging

setup_logging()  # ログ設定。エントリーポイントで最初に1回呼ぶ
df = dl.fetch_stock_data("7203.T", start="2010-01-01")
```

`df` は日付をインデックスにした DataFrame で、`Open` / `High` / `Low` / `Close` / `Volume`(分割・配当の調整後)と、
`RawOpen`(当時の実際の始値。100株単元の換算に使う)の列があります。

評価期間(2016-06-25〜)より前から読むのは、移動平均などのインジケーターの計算に過去のデータが要るため(ウォームアップ)です。

### 2. 部品を組み合わせて Backtester を作る

```python
from lib.backtester import Backtester
from lib.strategies.exits import AtrStopLoss, AtrTakeProfit
from lib.strategies.indicators import ATRIndicator, MAIndicator
from lib.strategies.position_sizing import RiskPercentageSizer
from lib.strategies.signals import ATRConditionSignal, DeadCrossSignal, GoldenCrossSignal

backtester = Backtester(
    indicators=[MAIndicator("EMA", 5, 20), ATRIndicator(15)],  # short_ma / long_ma / atr の列を足す
    entries=[
        GoldenCrossSignal(),                     # 短期線が長期線を上抜けた
        ATRConditionSignal(lower=1.5, upper=5),  # かつ、ATR 比率が 1.5〜5%
    ],
    exits=[DeadCrossSignal()],
    tp=AtrTakeProfit(4),   # 利確幅 = ATR × 4 ÷ 終値
    sl=AtrStopLoss(2),     # 損切り幅 = ATR × 2 ÷ 終値
    position_sizer=RiskPercentageSizer(0.02),  # 損切りで資産の2%を失う量を買う
)
```

部品の種類と組み合わせ方は [戦略を組み立てる](components.md) で説明します。

### 3. 実行して結果を見る

```python
from lib import report

portfolio = backtester.run(df, start="2016-06-25")
report.print_summary(portfolio)
```

`run()` は `vectorbt.Portfolio` を返します。`start` / `end` で評価期間を指定すると、口座は評価期間の初日に初期資金で始まり、
年率の指標も評価期間だけで計算されます。

### 4. 買い持ちと比べる

```python
from lib.benchmark import buy_and_hold

bh_params = {"start": "2016-06-25", "init_cash": backtester.init_cash, **backtester.cost_params}
benchmarks = {"7203.T 買い持ち": buy_and_hold(df, **bh_params)}
report.print_benchmark_comparison(portfolio, benchmarks)
```

戦略を評価するときは、同じ期間・同じ取引コストで買い持ちした場合と比べます。
買い持ちに負けている戦略は、手間をかけて売買する意味がありません。

## 新しい戦略スクリプトを作る

`tools/strategy01.py` をコピーして `tools/` に新しいファイルを作り、`Backtester` に渡す部品を変えます。
`python -m tools.<ファイル名>` で実行します(`lib` をインポートするため、リポジトリの直下から `-m` で実行してください)。
