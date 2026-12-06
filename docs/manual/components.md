# 戦略を組み立てる

戦略は、4種類の部品を `Backtester` に渡して組み立てます。

| 種類 | 引数 | 役割 | 実装済みのクラス |
| :--- | :--- | :--- | :--- |
| インジケーター | `indicators` | 株価の DataFrame に列を足す | `MAIndicator`、`ATRIndicator`、`ExternalIndicator` |
| シグナル | `entries` / `exits` | 買う日・売る日を bool で返す | `GoldenCrossSignal`、`DeadCrossSignal`、`ColumnAboveSignal`、`ATRConditionSignal`、`InDateRangeSignal` |
| 損切り・利確 | `sl` / `tp` | 終値に対する幅(比率)を返す | `AtrStopLoss`、`AtrTakeProfit` |
| ポジションサイジング | `position_sizer` | 1回に買う量を返す | `RiskPercentageSizer` |

引数の詳細は [API リファレンス](../reference/index.md) を参照してください。

## Backtester.run() の中で起きること

1. **インジケーター**: 各インジケーターの `generate(df)` が列を足します(`short_ma`、`long_ma`、`atr` など)。呼び出し元の `df` はコピーされるので変わりません
2. **損切り・利確**: 幅を計算し、**1日シフト**します。T日に約定するエントリーには、前日の終値で計算した幅を使います
3. **シグナル**: エントリーのシグナルを全て **AND** で、エグジットのシグナルも全て **AND** で結合します(OR ではありません)。各シグナルは1日シフト済みです
4. **ポジションサイジング**: シフト済みの損切り幅を使ってサイズを計算し、100株単元を調整後の株数に換算します
5. **シミュレーション**: `vectorbt.Portfolio.from_signals` を、日本株向けの条件で呼びます

| 条件 | 値 |
| :--- | :--- |
| 売買方向 | 買いのみ(`longonly`) |
| 約定価格 | シグナルの翌日の始値 |
| 売買単位 | 100株単元(エントリーの日だけ) |
| 手数料 | `Backtester(fees=...)`。既定値は 0 |
| スリッページ | `Backtester(slippage=...)`。既定値は片道 0.1%。損切り/利確の決済にもかかる |
| 損切り/利確の判定 | 場中の高値・安値で判定。ラインの基準は約定価格。エントリー当日から判定する |
| 初期資金 | `Backtester(init_cash=...)`。既定値は 100万円 |

!!! info "なぜ1日シフトするのか"
    シグナルはT日の終値が出てから分かるので、売買できるのは早くてもT+1日の始値です。
    シフトせずに使うと「T日の終値を見てT日の始値で買う」ことになり、未来の情報で売買した成績になります(ルックアヘッドバイアス)。
    シフトは基底クラスの `generate()` がまとめて行うので、部品を自作するときにシフトを書く必要はありません。

## よく使う組み合わせ

### 損切り・利確を省く

`sl` / `tp` は省略できます(`None`)。省略した側は「ストップなし」になります。
ただし、損切り幅を使う `RiskPercentageSizer` は `sl` が必須です。

```python
Backtester(
    indicators=[MAIndicator("EMA", 5, 20), ATRIndicator(15)],
    entries=[GoldenCrossSignal()],
    exits=[DeadCrossSignal()],
    sl=AtrStopLoss(2),  # 利確なし。デッドクロスか損切りで売る
    position_sizer=RiskPercentageSizer(0.02),
)
```

### トレーリングストップ

`AtrStopLoss(2, is_trailing=True)` にすると、損切りラインが保有中の最高値(高値)に合わせて上がっていきます。
損切り幅はエントリーの日の幅で固定です。当日の高値で上がったラインが効くのは翌日からです。

### 同じ種類のインジケーターを2つ使う

出力する列の名前を変え、それを読むシグナルや損切りにも同じ名前を渡します。
同じ列に2つのインジケーターが書き込もうとすると `ValueError` になります。

```python
indicators = [
    MAIndicator("EMA", 5, 20),                                               # short_ma / long_ma
    MAIndicator("SMA", 50, 200, short_col="sma50", long_col="sma200"),
    ATRIndicator(15),                                                        # atr(フィルター用)
    ATRIndicator(5, col="atr5"),                                             # 損切り用
]
entries = [
    GoldenCrossSignal(),
    ColumnAboveSignal("sma50", "sma200"),  # 50日線 > 200日線 の間だけ買う
]
sl = AtrStopLoss(2, atr_col="atr5")
```

### 地合いフィルタ(別の銘柄の指標で絞る)

`ExternalIndicator` は、別の銘柄(TOPIX 連動 ETF の 1306.T など)で計算した指標を、売買する銘柄の行に日付で合わせて足します。

```python
from lib.strategies.indicators import ExternalIndicator

market_df = dl.fetch_stock_data("1306.T", start="2015-01-06")
indicators = [
    MAIndicator("EMA", 5, 20),
    ATRIndicator(15),
    ExternalIndicator(
        market_df,
        MAIndicator("SMA", 50, 200, short_col="mkt_short_ma", long_col="mkt_long_ma"),
    ),
]
entries = [GoldenCrossSignal(), ColumnAboveSignal("mkt_short_ma", "mkt_long_ma")]
```

参照元の最終日より後の日は NaN になり(古いデータを使い続けないため)、その日は買いません。

## 評価期間

評価期間は `run(df, start=..., end=...)` で指定します(両端を含む)。

- インジケーターや損切り幅は `df` の全期間で計算してから、評価期間の行を切り出します。評価期間より前の行はウォームアップにだけ使います
- 口座は評価期間の初日に初期資金で始まります
- 評価期間の初日にインジケーターが NaN なら、ウォームアップ不足を警告します。データの開始日を早めてください

エントリーの期間を絞るだけなら `InDateRangeSignal` もありますが、取引しない期間も年率の指標に入るため、評価には `start` / `end` を使います。

## 約定率の警告

1単元に届かないなどで捨てられたエントリー注文が多いと(既定値は約定率 80% 未満)、`run()` が警告します。
初期資金が小さい・株価が高い銘柄で起きやすく、そのままでは「シグナルが出たのに買えなかった」取引が成績から抜け落ちます。
初期資金を増やすか、`Backtester(min_fill_rate=None)` で警告を止めます。
