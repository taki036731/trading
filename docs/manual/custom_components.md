# 部品を自作する

全ての部品は同じ作りになっています。基底クラスを継承して、次の2つを実装します。

- `required_columns`(プロパティ): 計算に必要な列の名前のリスト
- `_calculate(df)`: 計算の本体

公開メソッドの `generate(df)` が、必要な列が揃っているかを確かめてから `_calculate()` を呼びます。
作ったクラスは、そのサブフォルダの `__init__.py` からエクスポートし、テストも書きます。

| 種類 | 置き場所 | 基底クラス | `_calculate()` が返すもの |
| :--- | :--- | :--- | :--- |
| インジケーター | `lib/strategies/indicators/` | `AbstractIndicator` | 列を足した DataFrame |
| シグナル | `lib/strategies/signals/` | `AbstractSignal` | bool の Series(シフトしない) |
| 損切り | `lib/strategies/exits/` | `AbstractStopLoss` | 終値に対する幅の Series |
| 利確 | `lib/strategies/exits/` | `AbstractTakeProfit` | 終値に対する幅の Series |
| ポジションサイジング | `lib/strategies/position_sizing/` | `AbstractPositionSizer` | サイズの Series |

## インジケーター

足す列の名前を `output_columns` で宣言します。既にある列に書き込もうとすると `generate()` が `ValueError` にするので、
列の名前は引数で変えられるようにしておきます。

```python
import pandas as pd
import pandas_ta as ta  # noqa: F401  (df.ta を使えるようにする)

from .abstract_indicator import AbstractIndicator


class RSIIndicator(AbstractIndicator):
    """
    RSI を計算するインジケーター。
    """

    def __init__(self, period: int = 14, col: str = "rsi"):
        """
        Args:
            period (int): RSI の計算期間。
            col (str): 計算結果を入れるカラム名。
        """
        super().__init__(period=period, col=col)
        self.period = period
        self.col = col

    @property
    def required_columns(self) -> list[str]:
        return ["Close"]

    @property
    def output_columns(self) -> list[str]:
        return [self.col]

    def _calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        df[self.col] = df.ta.rsi(length=self.period)
        return df
```

T日の行には、T日の終値までで分かる値を入れます。未来の行を参照する計算(`shift(-1)` など)は使いません。

## シグナル

`_calculate()` は「T日の終値で分かる情報で、T日の値」を返します。**シフトはしません**。
基底クラスの `generate()` が一括で1日シフトするので、T日の終値で出たシグナルはT+1日の始値で約定します。

```python
import pandas as pd

from .abstract_signal import AbstractSignal


class RSIBelowSignal(AbstractSignal):
    """
    RSI が閾値を下回っている日に True になるシグナル。
    """

    def __init__(self, threshold: float = 30, rsi_col: str = "rsi"):
        super().__init__(threshold=threshold, rsi_col=rsi_col)
        self.threshold = threshold
        self.rsi_col = rsi_col

    @property
    def required_columns(self) -> list[str]:
        return [self.rsi_col]

    def _calculate(self, df: pd.DataFrame) -> pd.Series:
        # NaN の日(指標の計算前)は False になる
        return df[self.rsi_col] < self.threshold
```

日付だけで決まるものなど、T日の寄り付き前に分かるシグナルは、クラス属性 `shift_required = False` でシフトを止めます(例: `InDateRangeSignal`)。
宣言を忘れても1日遅れるだけで、未来の情報が混ざることはありません。

!!! tip "未来参照のテスト"
    `tests/test_signal_shift.py` の `_all_signals()` に新しいシグナルを足すと、
    未来の価格を書き換えても過去のシグナルが変わらないかを確かめるテストの対象になります。

## 損切り・利確

終値に対する幅(比率)の Series を返します。`Backtester` が1日シフトしてから、vectorbt の `sl_stop` / `tp_stop` に渡します。

- 「ストップなし」の日は **NaN** にします。0 は「幅0のストップ(建値で決済)」になるので使いません
- 損切りは `is_trailing` を基底クラスに渡すと、トレーリングストップにできます

```python
import pandas as pd

from .abstract_stop_loss import AbstractStopLoss


class FixedStopLoss(AbstractStopLoss):
    """
    固定の割合で損切りする。
    """

    def __init__(self, pct: float = 0.05, is_trailing: bool = False):
        super().__init__(is_trailing=is_trailing, pct=pct)
        self.pct = pct

    @property
    def required_columns(self) -> list[str]:
        return ["Close"]

    def _calculate(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.pct, index=df.index)
```

## ポジションサイジング

サイズの単位を `size_type`(`vectorbt.portfolio.enums.SizeType`)で基底クラスに渡します。
`Percent` は**現金残高**に対する割合、`Amount` は株数、`Value` は金額です。

- 損切り幅を使うサイザーは、クラス属性 `requires_sl_pct = True` を宣言します。`_calculate()` の `kwargs["sl_pct"]` に、シフト済みの損切り幅が渡されます
- 注文を出さない日は NaN にします
- `max_size` を基底クラスに渡すと、`generate()` がその値で上限を切ります

```python
import pandas as pd
from vectorbt.portfolio.enums import SizeType

from .abstract_position_sizer import AbstractPositionSizer


class FixedPercentSizer(AbstractPositionSizer):
    """
    毎回、現金の一定割合を買う。
    """

    def __init__(self, pct: float = 0.5):
        super().__init__(size_type=SizeType.Percent, max_size=1.0, pct=pct)
        self.pct = pct

    @property
    def required_columns(self) -> list[str]:
        return ["Close"]

    def _calculate(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        return pd.Series(self.pct, index=df.index)
```

サイザーを足したら、`lib.metrics.entry_order_stats()` で注文が捨てられずに通っているかも確認します。

## 株価データの取得元

`lib/data_sources/` の `AbstractPriceSource` を継承し、`name`(キャッシュのフォルダ名)と `_fetch()` を実装します。
`Open` / `High` / `Low` / `Close` / `Volume`(分割・配当の調整後)と `RawOpen`(当時の実際の始値)の列を返します。
取得元ごとに必要な価格の補正も、この中で行います。`fetch_stock_data(..., source=MySource())` で使います。

## チェックリスト

- [ ] サブフォルダの `__init__.py` からエクスポートした
- [ ] docstring を日本語の Google 形式で書いた(このドキュメントの API リファレンスに載ります)
- [ ] テストを書いた(シグナルは `_all_signals()` にも足した)
- [ ] `pytest` と `npx -y pyright@1.1.408` が通る
