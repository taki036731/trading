"""
1銘柄のバックテストの売買を、トレードごとに検証・分析します。

`Backtester.run()` の結果（`vbt.Portfolio`）と、vectorbt に渡した入力（`Backtester.sim_inputs`）から、
次のものを作ります。

- トレードの明細（`inspect_trades`）: シグナルの日の指標の値、SL/TP のライン、決済の理由、
  保有中に有利・不利に動いた幅（MFE / MAE）、決済後の値動き
- 売買のルールの検算: vectorbt と同じ判定（約定価格・SL/TP の判定順・トレーリングの最高値の更新）を
  このモジュールで書き直し、実際の約定と一致するかを `rule_ok` に出します
- エントリーシグナルの結果（`entry_signal_outcomes`）: 約定したか、保有中で注文にならなかったか、
  1単元に届かないなどで捨てられたか
- 決済の理由ごとの集計（`summarize_trades`）

vectorbt の約定の記録には決済の理由（SL / TP / シグナル）が残らないため、決済の理由は
この検算で求めます。検算は口座の結果には影響しません（表示・分析のためだけ）。
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
import vectorbt as vbt
from vectorbt.portfolio.enums import OrderStatus, OrderStatusInfo
from vectorbt.portfolio.logs import Logs
from vectorbt.portfolio.trades import Trades

from lib.backtester import PreparedSignals

# 決済の理由
EXIT_SL = "損切り"
EXIT_TP = "利確"
EXIT_SIGNAL = "売りシグナル"
EXIT_OPEN = "保有中"
EXIT_UNKNOWN = "不明"

# シグナルの日の指標の列に付ける接頭辞
SIGNAL_PREFIX = "sig_"

# 指標の列として扱わない、株価データの列
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "RawOpen"]

# 約定価格の照合の許容誤差（相対）
PRICE_RTOL = 1e-9


@dataclass
class TradeInspection:
    """
    inspect_trades() の結果。

    Attributes:
        trades (pd.DataFrame): 1行1トレードの明細。
        lines (pd.DataFrame): 保有中の各行の SL / TP のライン（チャート用）。
            列は trade_id / time / sl_line / tp_line。
    """

    trades: pd.DataFrame
    lines: pd.DataFrame


@dataclass
class _ExitCheck:
    """1トレードの決済の検算の結果。"""

    reason: str
    idx: int | None  # 決済した行（保有中なら None）
    raw_price: float  # スリッページをかける前の決済価格（保有中なら NaN）
    sl_line: float  # 決済した行（保有中なら最後の行）の SL ライン
    lines: list[tuple[pd.Timestamp, float, float]]


def _simulate_exit(
    bars: PreparedSignals, entry_idx: int, entry_price: float, last_idx: int
) -> _ExitCheck:
    """
    vectorbt（from_signals）と同じ順序で、エントリーの後の行の決済を判定します。

    - SL/TP はエントリーした行では判定しない。次の行から、SL → TP の順に判定し、始値がラインを越えていれば始値、
      高値・安値がラインに届けばラインの価格で決済する（stop_exit_price="stopmarket"）
    - ラインの基準は約定価格（stop_entry_price="fillprice"）。トレーリングでは、各行の判定の後に、
      その行の高値で基準を引き上げる（当日の高値で上がったラインが効くのは次の行から）
    - SL/TP に届かなければ、エグジットシグナルの行に price（始値）で決済する。
      同じ行にエントリーシグナルもある場合は、vectorbt の既定（upon_long_conflict="ignore"）で何もしない
    """
    sl_pct = float(bars.sl_stop.iloc[entry_idx])
    tp_pct = float(bars.tp_stop.iloc[entry_idx])
    index = bars.open.index
    opens, highs, lows = bars.open.to_numpy(), bars.high.to_numpy(), bars.low.to_numpy()
    entries, exits = bars.entries.to_numpy(), bars.exits.to_numpy()
    prices = bars.price.to_numpy()

    tp_line = entry_price * (1 + tp_pct) if not np.isnan(tp_pct) else np.nan
    ref = entry_price  # SL ラインの基準（トレーリングでは保有中の最高値）
    sl_line = entry_price * (1 - sl_pct) if not np.isnan(sl_pct) else np.nan
    lines: list[tuple[pd.Timestamp, float, float]] = [(index[entry_idx], sl_line, tp_line)]

    for k in range(entry_idx + 1, last_idx + 1):
        o, h, low = opens[k], highs[k], lows[k]
        sl_line = ref * (1 - sl_pct) if not np.isnan(sl_pct) else np.nan
        lines.append((index[k], sl_line, tp_line))
        reason, raw = None, np.nan
        if not np.isnan(sl_line):
            if o <= sl_line:
                reason, raw = EXIT_SL, o
            elif low <= sl_line <= h:
                reason, raw = EXIT_SL, sl_line
        if reason is None and not np.isnan(tp_line):
            if tp_line <= o:
                reason, raw = EXIT_TP, o
            elif low <= tp_line <= h:
                reason, raw = EXIT_TP, tp_line
        if bars.sl_trail and not np.isnan(sl_pct) and h > ref:
            ref = h
        if reason is not None:
            return _ExitCheck(reason, k, float(raw), sl_line, lines)
        if exits[k] and not entries[k]:
            return _ExitCheck(EXIT_SIGNAL, k, float(prices[k]), sl_line, lines)
    return _ExitCheck(EXIT_OPEN, None, np.nan, sl_line, lines)


def _signal_snapshot(df: pd.DataFrame, entry_date: pd.Timestamp) -> tuple[pd.Timestamp | None, dict]:
    """エントリーの前の営業日（シグナルが出た日）と、その日の終値・指標の値を返します。"""
    pos = int(df.index.searchsorted(entry_date))
    if pos == 0:
        # 評価期間の初日のエントリーは、シグナルの日が評価期間より前（df にない）
        return None, {}
    row = df.iloc[pos - 1]
    values: dict = {f"{SIGNAL_PREFIX}close": float(row["Close"])}
    for col in df.columns:
        if col not in PRICE_COLUMNS:
            values[f"{SIGNAL_PREFIX}{col}"] = row[col]
    if "atr" in df.columns:
        values[f"{SIGNAL_PREFIX}atr_pct"] = float(row["atr"] / row["Close"] * 100)
    return cast(pd.Timestamp, df.index[pos - 1]), values


def inspect_trades(
    portfolio: vbt.Portfolio,
    bars: PreparedSignals,
    df: pd.DataFrame,
    slippage: float,
    post_exit_days: int = 10,
) -> TradeInspection:
    """
    1銘柄の Portfolio のトレードを、1行1トレードの明細にします。

    Args:
        portfolio (vbt.Portfolio): Backtester.run() の結果（単一銘柄）。
        bars (PreparedSignals): vectorbt に渡した入力（Backtester.sim_inputs。足の分割後）。
            行は portfolio の行と同じでなければなりません。
        df (pd.DataFrame): 日次の株価データとインジケーターの列（Backtester.df）。
        slippage (float): 約定価格に対するスリッページの割合（Backtester.slippage）。
        post_exit_days (int): 決済後の値動き（post_exit_return）を見る営業日数。

    Returns:
        TradeInspection: トレードの明細と、保有中の SL / TP のライン。明細の主な列は次のとおり。

            - signal_date / sig_*: シグナルが出た日（エントリーの前の営業日）と、その日の終値・指標の値
            - sl_pct / tp_pct: エントリーの行の損切り幅・利確幅（約定価格に対する比率。NaN はなし）
            - sl_line_entry / tp_line: エントリー時の SL ライン、TP ライン。sl_line_exit は決済の行の SL ライン
              （トレーリングでは引き上がっている）
            - exit_reason: 損切り / 利確 / 売りシグナル / 保有中（検算で判定できなければ 不明）
            - entry_ok / exit_ok / rule_ok: 約定が売買のルールの検算と一致したか
            - lots: 株数を、エントリーの日の1単元（調整後の株数）で割ったもの（整数になる）
            - r_multiple: トレードのリターンを損切り幅で割ったもの（-1 で損切り1回分の損）
            - mfe_pct / mae_pct: 保有中に最も有利・不利に動いた幅（約定価格に対する比率）。
              mfe_r / mae_r は損切り幅で割ったもの。tp_reached は利確幅まで上がったか
            - holding_days: 保有した営業日数（同じ日の決済は 0）
            - post_exit_return: 決済の post_exit_days 営業日後の終値の、決済価格に対するリターン
              （分析用。売買には使っていない）

    Raises:
        ValueError: bars と portfolio の行が一致しない場合。
    """
    index = cast(pd.DatetimeIndex, bars.open.index)
    if not index.equals(portfolio.wrapper.index):
        raise ValueError("bars の行が portfolio と一致しません。Backtester.sim_inputs を渡してください。")

    trades = cast(Trades, portfolio.trades)
    records = trades.values
    dates = cast(pd.DatetimeIndex, df.index)
    closes = df["Close"]
    last_idx = len(index) - 1
    rows = []
    line_rows = []
    for rec in records:
        trade_id = int(rec["id"])
        e = int(rec["entry_idx"])
        is_open = int(rec["status"]) == 0
        x = None if is_open else int(rec["exit_idx"])
        entry_price = float(rec["entry_price"])
        exit_price = np.nan if is_open else float(rec["exit_price"])
        entry_time = cast(pd.Timestamp, index[e])
        exit_time = None if x is None else cast(pd.Timestamp, index[x])

        check = _simulate_exit(bars, e, entry_price, last_idx)
        line_rows.extend(
            (trade_id, t, sl, tp) for t, sl, tp in check.lines if x is None or t <= index[x]
        )

        # 約定の検算: エントリーは、シグナルの行に price（始値）+ スリッページ。
        # 決済は、検算で求めた行・価格 − スリッページ
        expected_entry = float(bars.price.iloc[e]) * (1 + slippage)
        entry_ok = bool(bars.entries.iloc[e]) and np.isclose(entry_price, expected_entry, rtol=PRICE_RTOL)
        if is_open:
            exit_ok = check.idx is None
        else:
            exit_ok = check.idx == x and np.isclose(
                exit_price, check.raw_price * (1 - slippage), rtol=PRICE_RTOL
            )
        if is_open:
            reason = EXIT_OPEN
        else:
            reason = check.reason if check.idx == x else EXIT_UNKNOWN

        sl_pct = float(bars.sl_stop.iloc[e])
        tp_pct = float(bars.tp_stop.iloc[e])
        size = float(rec["size"])
        granularity = float(bars.size_granularity.iloc[e])

        # MFE / MAE: エントリーの行から決済の前の行までの高値・安値と、決済価格（スリッページ前）
        held_end = last_idx + 1 if x is None else x
        highs = bars.high.iloc[e:held_end].to_numpy()
        lows = bars.low.iloc[e:held_end].to_numpy()
        if x is not None:
            highs = np.append(highs, check.raw_price if exit_ok else exit_price)
            lows = np.append(lows, check.raw_price if exit_ok else exit_price)
        mfe = float(np.nanmax(highs)) / entry_price - 1 if len(highs) else np.nan
        mae = float(np.nanmin(lows)) / entry_price - 1 if len(lows) else np.nan

        entry_date = entry_time.normalize()
        signal_date, snapshot = _signal_snapshot(df, entry_date)
        entry_pos = int(dates.searchsorted(entry_date))
        if exit_time is None:
            holding_days = len(dates) - 1 - entry_pos
            post_exit = np.nan
        else:
            exit_pos = int(dates.searchsorted(exit_time.normalize()))
            holding_days = exit_pos - entry_pos
            later = exit_pos + post_exit_days
            post_exit = float(closes.iloc[later]) / exit_price - 1 if later < len(dates) else np.nan

        trade_return = float(rec["return"])
        rows.append(
            {
                "trade_id": trade_id,
                "status": "open" if is_open else "closed",
                "signal_date": signal_date,
                "entry_time": entry_time,
                "entry_price": entry_price,
                "size": size,
                "lots": size / granularity if granularity > 0 else np.nan,
                "exit_time": exit_time,
                "exit_price": exit_price,
                "exit_reason": reason,
                "pnl": float(rec["pnl"]),
                "return": trade_return,
                "r_multiple": trade_return / sl_pct if sl_pct > 0 else np.nan,
                "holding_days": holding_days,
                "sl_pct": sl_pct,
                "tp_pct": tp_pct,
                "sl_line_entry": entry_price * (1 - sl_pct),
                "sl_line_exit": check.sl_line,
                "tp_line": entry_price * (1 + tp_pct),
                "mfe_pct": mfe,
                "mae_pct": mae,
                "mfe_r": mfe / sl_pct if sl_pct > 0 else np.nan,
                "mae_r": mae / sl_pct if sl_pct > 0 else np.nan,
                # 利確の決済では mfe がちょうど利確幅になるので、浮動小数点の誤差を許す
                "tp_reached": bool(mfe >= tp_pct - PRICE_RTOL) if not np.isnan(tp_pct) else False,
                f"post_exit_return_{post_exit_days}d": post_exit,
                "entry_ok": bool(entry_ok),
                "exit_ok": bool(exit_ok),
                "rule_ok": bool(entry_ok and exit_ok),
                **snapshot,
            }
        )
    lines = pd.DataFrame(line_rows, columns=["trade_id", "time", "sl_line", "tp_line"])
    return TradeInspection(trades=pd.DataFrame(rows), lines=lines)


def entry_signal_outcomes(portfolio: vbt.Portfolio, bars: PreparedSignals) -> pd.DataFrame:
    """
    エントリーシグナルの出た行ごとに、それがどうなったかを返します。

    Args:
        portfolio (vbt.Portfolio): Backtester.run() の結果（単一銘柄。log=True で実行したもの）。
        bars (PreparedSignals): vectorbt に渡した入力（Backtester.sim_inputs）。

    Returns:
        pd.DataFrame: 1行1シグナル。列は time / outcome / detail。outcome は次のどれか。

            - 約定: 買い注文が約定した
            - 保有中: 既に保有していたため、注文にならなかった
            - 不成立: 注文が捨てられた（detail に理由。1単元に届かない・現金が足りないなど）
    """
    index = bars.entries.index
    logs = cast(Logs, portfolio.logs).values
    buys = logs[logs["req_size"] > 0]
    by_idx = {int(b["idx"]): b for b in buys}
    rows = []
    for i in np.flatnonzero(bars.entries.to_numpy()):
        log = by_idx.get(int(i))
        if log is None:
            outcome, detail = "保有中", ""
        elif log["res_status"] == OrderStatus.Filled:
            outcome, detail = "約定", ""
        else:
            outcome = "不成立"
            info = int(log["res_status_info"])
            detail = OrderStatusInfo._fields[info] if info >= 0 else ""
        rows.append({"time": index[i], "outcome": outcome, "detail": detail})
    return pd.DataFrame(rows, columns=["time", "outcome", "detail"])


def summarize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """
    トレードの明細（inspect_trades）を、決済の理由ごとに集計します。最後の行は全体（保有中を除く）。

    Args:
        trades (pd.DataFrame): inspect_trades() の trades。

    Returns:
        pd.DataFrame: 決済の理由をインデックスとする集計。列は count / share / win_rate / avg_return /
            median_return / avg_r / avg_mfe_r / avg_mae_r / tp_reached_ratio / avg_holding_days。
            share は決済済みのトレードに対する割合。
    """
    columns = [
        "count", "share", "win_rate", "avg_return", "median_return", "avg_r",
        "avg_mfe_r", "avg_mae_r", "tp_reached_ratio", "avg_holding_days",
    ]  # fmt: skip
    if trades.empty:
        return pd.DataFrame(columns=columns)
    closed = trades[trades["status"] == "closed"]

    def _stats(group: pd.DataFrame) -> dict:
        return {
            "count": len(group),
            "share": len(group) / len(closed) if len(closed) else np.nan,
            "win_rate": float((group["pnl"] > 0).mean()),
            "avg_return": float(group["return"].mean()),
            "median_return": float(group["return"].median()),
            "avg_r": float(group["r_multiple"].mean()),
            "avg_mfe_r": float(group["mfe_r"].mean()),
            "avg_mae_r": float(group["mae_r"].mean()),
            "tp_reached_ratio": float(group["tp_reached"].mean()),
            "avg_holding_days": float(group["holding_days"].mean()),
        }

    result = {reason: _stats(group) for reason, group in trades.groupby("exit_reason", sort=False)}
    if len(closed):
        result["全体（決済済み）"] = _stats(closed)
    table = pd.DataFrame.from_dict(result, orient="index", columns=columns)
    table.index.name = "exit_reason"
    return table


def breakeven_win_rate(sl_mult: float, tp_mult: float | None) -> float:
    """
    固定の損切り・利確だけで決済すると仮定したときの、損益分岐の勝率を返します。

    損切りで -1R、利確で +tp_mult / sl_mult R なので、sl_mult / (sl_mult + tp_mult)。
    売りシグナルの決済やコストは含まない、目安の値です。

    Args:
        sl_mult (float): 損切り幅の ATR 倍率。
        tp_mult (float | None): 利確幅の ATR 倍率。None（利確なし）の場合は NaN。

    Returns:
        float: 損益分岐の勝率。
    """
    if tp_mult is None:
        return np.nan
    return sl_mult / (sl_mult + tp_mult)
