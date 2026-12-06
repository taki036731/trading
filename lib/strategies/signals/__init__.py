"""
エントリー/エグジットの条件を bool の Series で返すシグナル。

複数のシグナルを Backtester に渡すと、AND で結合されます。
"""

from .abstract_signal import AbstractSignal
from .atr_condition_signal import ATRConditionSignal
from .column_above_signal import ColumnAboveSignal
from .dead_cross_signal import DeadCrossSignal
from .golden_cross_signal import GoldenCrossSignal
from .in_date_range_signal import InDateRangeSignal

__all__ = [
    "ATRConditionSignal",
    "AbstractSignal",
    "ColumnAboveSignal",
    "DeadCrossSignal",
    "GoldenCrossSignal",
    "InDateRangeSignal",
]
