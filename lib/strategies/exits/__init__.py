"""
損切り（Stop Loss）・利確（Take Profit）の幅を計算する部品。

幅は終値に対する比率で返し、vectorbt の sl_stop / tp_stop として使います。
"""

from .abstract_stop_loss import AbstractStopLoss
from .abstract_take_profit import AbstractTakeProfit
from .atr_stop_loss import AtrStopLoss
from .atr_take_profit import AtrTakeProfit

__all__ = ["AbstractStopLoss", "AbstractTakeProfit", "AtrStopLoss", "AtrTakeProfit"]
