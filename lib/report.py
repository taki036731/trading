"""
バックテスト結果（vbt.Portfolio）の出力（表示・CSV・Google Sheets・チャート）。

Backtester はシミュレーションに専念させ、出力はここの関数で行います（#44）。
どの関数も vbt.Portfolio を受け取るので、Backtester.run() の結果にも、
MultiBacktester.run_portfolio() の結果（列=銘柄）にも使えます。

Google Sheets への書き込みは lib.data_saver（gspread）に依存します。
表示や CSV だけを使うときに gspread や .env が要らないように、Sheets の関数の中で import します。
"""

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import vectorbt as vbt

from lib.metrics import ACCOUNT_METRIC_COLUMNS, account_metrics, portfolio_stats
from lib.universe import SURVIVORSHIP_NOTE, has_survivorship_bias

if TYPE_CHECKING:
    # plotly は trade_chart() の中で import する（表示・CSV だけのときに読み込まないため）
    import plotly.graph_objects as go

logger = logging.getLogger(__name__)


def orders_table(portfolio: vbt.Portfolio) -> pd.DataFrame:
    """
    注文履歴を、読みやすい形式の DataFrame で返します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。

    Returns:
        pd.DataFrame: 注文履歴（orders.records_readable）。
    """
    # vectorbt の cached_property を Pylance が関数と見なすため、このルールだけ無視する
    return portfolio.orders.records_readable  # pyright: ignore[reportFunctionMemberAccess]


def trades_table(portfolio: vbt.Portfolio) -> pd.DataFrame:
    """
    取引履歴（エントリーからエグジットまでの一連の結果）を、読みやすい形式の DataFrame で返します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。

    Returns:
        pd.DataFrame: 取引履歴（trades.records_readable）。
    """
    # vectorbt の cached_property を Pylance が関数と見なすため、このルールだけ無視する
    return portfolio.trades.records_readable  # pyright: ignore[reportFunctionMemberAccess]


def print_summary(portfolio: vbt.Portfolio, n_orders: int = 5) -> None:
    """
    バックテストの結果サマリと最新の注文履歴を表示します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        n_orders (int): 表示する最新の注文の件数。0 の場合は注文履歴を表示しません。
    """
    print("-" * 40)
    print("【バックテスト結果サマリ】")
    # 勝率、プロフィットファクター、ドローダウンなどが一括で計算されます。
    # 年率換算の基準は MultiBacktester の calc_metrics とそろえる
    print(portfolio_stats(portfolio))
    print("-" * 40)
    if n_orders > 0:
        print("【最新の注文履歴】")
        print(orders_table(portfolio).tail(n_orders))
        print("-" * 40)


def benchmark_table(
    strategy: vbt.Portfolio, benchmarks: dict[str, vbt.Portfolio]
) -> pd.DataFrame:
    """
    戦略と買い持ちのベンチマークの口座単位の指標を、列に並べた表を作ります（#8）。

    どれも lib.metrics.account_metrics で計算するので、年率換算の基準がそろいます。

    Args:
        strategy (vbt.Portfolio): 戦略のバックテスト結果。
        benchmarks (dict[str, vbt.Portfolio]): 名前をキー、買い持ちの Portfolio
            （lib.benchmark.buy_and_hold など）を値とする辞書。

    Returns:
        pd.DataFrame: 行は指標（ACCOUNT_METRIC_COLUMNS）、列は "strategy" と各ベンチマークの名前。
    """
    columns = {"strategy": account_metrics(strategy)}
    columns.update({name: account_metrics(p) for name, p in benchmarks.items()})
    return pd.DataFrame(columns).reindex(ACCOUNT_METRIC_COLUMNS)


def print_benchmark_comparison(
    strategy: vbt.Portfolio, benchmarks: dict[str, vbt.Portfolio]
) -> pd.DataFrame:
    """
    戦略と買い持ちのベンチマークの比較表（benchmark_table）を表示します。

    Args:
        strategy (vbt.Portfolio): 戦略のバックテスト結果。
        benchmarks (dict[str, vbt.Portfolio]): 名前をキー、買い持ちの Portfolio を値とする辞書。

    Returns:
        pd.DataFrame: 表示した表（CSV やシートにも出せるように返す）。
    """
    table = benchmark_table(strategy, benchmarks)
    print("-" * 40)
    print("【買い持ちとの比較】（同じ評価期間・取引コスト。買い持ちは初日の始値で買い、最終日の終値で評価）")
    print(table)
    print("-" * 40)
    return table


def print_universe_note(universe: pd.DataFrame, name: str) -> None:
    """
    検証したユニバースの名前・銘柄数と、生存者バイアスの注意書きを表示します。

    結果を読むときに、どの銘柄で検証したかと、結果の限界が分かるように、集計の前に表示します。

    Args:
        universe (pd.DataFrame): lib.universe.load_universe_file の戻り値。
        name (str): ユニバースの名前（ファイル名など）。
    """
    print("-" * 40)
    print(f"【ユニバース】{name}（{len(universe)} 銘柄）")
    if has_survivorship_bias(universe):
        print(f"※ {SURVIVORSHIP_NOTE}")
        logger.warning(f"[{name}] {SURVIVORSHIP_NOTE}")
    print("-" * 40)


def save_orders_csv(
    portfolio: vbt.Portfolio, path: str = "vectorbt_orders.csv"
) -> None:
    """
    注文履歴を CSV 形式で保存します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        path (str): 保存するファイル名。デフォルトは 'vectorbt_orders.csv'。
    """
    orders_table(portfolio).to_csv(path)
    logger.info(f"注文履歴を {path} に保存しました。")


def save_trades_csv(portfolio: vbt.Portfolio, path: str = "vectorbt_trades.csv") -> None:
    """
    取引履歴を CSV 形式で保存します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        path (str): 保存するファイル名。デフォルトは 'vectorbt_trades.csv'。
    """
    trades_table(portfolio).to_csv(path, index=False)
    logger.info(f"取引履歴を {path} に保存しました。")


def chart_table(
    portfolio: vbt.Portfolio,
    df: pd.DataFrame,
    entries: pd.Series | None = None,
    exits: pd.Series | None = None,
    column: str | None = None,
) -> pd.DataFrame:
    """
    価格・指標、シグナル、約定を日付ごとに結合した表を作ります。

    約定は日付ごとに集約し、exec_size（株数の合計）、exec_price（加重平均価格）、
    exec_value（売買代金の合計）、exec_side（Buy / Sell）の列にします。
    エントリー当日に足を分けた日は SL/TP の決済が 12:00 になるため、日付にそろえて集計します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        df (pd.DataFrame): 日次の株価データ（インジケーターの列を含めてよい）。行はこの index にそろえます。
        entries (pd.Series | None): エントリーシグナル。None の場合は entry_signal の列を作りません。
        exits (pd.Series | None): エグジットシグナル。None の場合は exit_signal の列を作りません。
        column (str | None): 複数銘柄の Portfolio のうち、注文を使う列（銘柄）。
            None の場合は全ての列の注文を使います（単一銘柄の Portfolio ではこれでよい）。

    Returns:
        pd.DataFrame: df の列に、entry_signal / exit_signal / exec_* の列を加えた表。
    """
    orders = orders_table(portfolio).copy()
    if column is not None:
        orders = orders[orders["Column"] == column]
    orders["Timestamp"] = pd.to_datetime(orders["Timestamp"]).dt.normalize()
    orders["Value"] = orders["Size"] * orders["Price"]

    # 同じ日に複数注文がある可能性を考慮して集約
    order_summary = orders.groupby("Timestamp").agg(
        {
            "Size": "sum",
            "Value": "sum",
            "Side": lambda x: ",".join(x.astype(str).unique()),
        }
    )
    # 加重平均価格を算出 (Total Value / Total Size)
    order_summary["Price"] = order_summary["Value"] / order_summary["Size"]
    order_summary = order_summary.rename(
        columns={
            "Size": "exec_size",
            "Price": "exec_price",
            "Value": "exec_value",
            "Side": "exec_side",
        }
    )[["exec_size", "exec_price", "exec_value", "exec_side"]]

    parts: list[pd.DataFrame | pd.Series] = [df]
    if entries is not None:
        parts.append(entries.rename("entry_signal"))
    if exits is not None:
        parts.append(exits.rename("exit_signal"))
    # 行は df にそろえる（注文の日付は df の index に含まれる）
    return pd.concat(parts, axis=1).join(order_summary)


def save_chart_to_sheet(
    portfolio: vbt.Portfolio,
    df: pd.DataFrame,
    entries: pd.Series | None = None,
    exits: pd.Series | None = None,
    column: str | None = None,
    sheet_name: str = "Chart",
) -> None:
    """
    chart_table() の表を、スプレッドシートに保存します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        df (pd.DataFrame): 日次の株価データ（インジケーターの列を含めてよい）。
        entries (pd.Series | None): エントリーシグナル。
        exits (pd.Series | None): エグジットシグナル。
        column (str | None): 複数銘柄の Portfolio のうち、注文を使う列（銘柄）。
        sheet_name (str): 保存先のシート名。デフォルトは 'Chart'。
    """
    import lib.data_saver as ds

    export_df = chart_table(portfolio, df, entries, exits, column)
    ds.write_df_to_sheet(sheet_name, export_df.fillna(""), include_index=True)
    logger.info(f"売買履歴を含む時系列データを '{sheet_name}' シートに保存しました。")


def save_orders_to_sheet(portfolio: vbt.Portfolio, sheet_name: str = "Orders") -> None:
    """
    注文履歴をスプレッドシートに保存します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        sheet_name (str): 保存先のシート名。デフォルトは 'Orders'。
    """
    import lib.data_saver as ds

    ds.write_df_to_sheet(sheet_name, orders_table(portfolio), include_index=False)
    logger.info(f"注文履歴を '{sheet_name}' シートに保存しました。")


def save_trades_to_sheet(portfolio: vbt.Portfolio, sheet_name: str = "Trades") -> None:
    """
    取引履歴をスプレッドシートに保存します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
        sheet_name (str): 保存先のシート名。デフォルトは 'Trades'。
    """
    import lib.data_saver as ds

    ds.write_df_to_sheet(sheet_name, trades_table(portfolio), include_index=False)
    logger.info(f"取引履歴を '{sheet_name}' シートに保存しました。")


def save_table_to_sheet(
    df: pd.DataFrame, sheet_name: str, include_index: bool = False
) -> None:
    """
    任意の表（一括検証の指標や集計など）を、スプレッドシートに保存します。

    シートは毎回全て消してから書き込みます（過去の結果は残りません）。
    NaN と ±inf は空欄にします。inf は Sheets API の JSON に書けず、書き込みが失敗するためです
    （profit_factor は負けトレードがないと inf になる）。

    Args:
        df (pd.DataFrame): 保存する表。
        sheet_name (str): 保存先のシート名。
        include_index (bool): インデックスも書き込むかどうか。デフォルトは False。
    """
    import lib.data_saver as ds

    export_df = df.replace([np.inf, -np.inf], np.nan).astype(object).fillna("")
    ds.write_df_to_sheet(sheet_name, export_df, include_index=include_index)
    logger.info(f"表（{len(df)} 行）を '{sheet_name}' シートに保存しました。")


def append_row_to_sheet(row: dict, sheet_name: str) -> None:
    """
    1行（実行記録の一覧の行など）を、スプレッドシートのシートの末尾に追記します（#9）。

    既存の行は消しません。見出しにない列は右に足します。NaN と ±inf は空欄にします（save_table_to_sheet と同じ理由）。

    Args:
        row (dict): 列名をキー、値を値とする辞書。
        sheet_name (str): 追記先のシート名。
    """
    import lib.data_saver as ds

    def clean(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return ""
        return "" if value is None else value

    ds.append_row_to_sheet(sheet_name, {str(k): clean(v) for k, v in row.items()})
    logger.info(f"実行記録を '{sheet_name}' シートに追記しました。")


def read_sheet_table(sheet_name: str) -> pd.DataFrame:
    """
    スプレッドシートのシートを、1行目を見出しとした表で読みます（実行記録の Runs シートなど。#75）。

    Args:
        sheet_name (str): 読み込むシート名。

    Returns:
        pd.DataFrame: シートの表。シートがない・空なら空の DataFrame。
    """
    import lib.data_saver as ds

    return pd.DataFrame(ds.read_sheet_records(sheet_name))


def sheet_is_configured() -> bool:
    """
    スプレッドシートへの出力先が設定されているかを返します。

    スクリプトで、未設定ならシートへの出力だけを飛ばすときに使います。

    Returns:
        bool: 環境変数 SPREADSHEET_ID が設定されていれば True。
    """
    import lib.data_saver as ds

    return ds.is_configured()


# 決済の理由ごとのマーカーの色（lib.trade_inspect の EXIT_*）
_EXIT_COLORS = {"損切り": "#d62728", "利確": "#2ca02c", "売りシグナル": "#ff7f0e", "不明": "#000000"}


def _segments(lines: pd.DataFrame, col: str) -> tuple[list, list]:
    """トレードごとのラインを、トレードの間を None で区切った1本の折れ線の x / y にします。"""
    xs: list = []
    ys: list = []
    for _, group in lines.groupby("trade_id", sort=True):
        xs.extend([*group["time"], None])
        ys.extend([*group[col], None])
    return xs, ys


def trade_chart(
    portfolio: vbt.Portfolio,
    df: pd.DataFrame,
    trades: pd.DataFrame,
    lines: pd.DataFrame,
    signals: pd.DataFrame | None = None,
    title: str = "",
    atr_band: tuple[float, float] | None = None,
) -> "go.Figure":
    """
    1銘柄の売買を確認するチャート（plotly）を作ります。

    上段はローソク足・移動平均・売買の点・トレードごとの SL / TP のライン、中段は ATR / 終値（%）、
    下段は資産の推移です。点にカーソルを当てると、トレードの明細（決済の理由、R、MFE / MAE、
    シグナルの日の指標の値など）が出ます。売買のルールの検算と一致しなかったトレードは、紫の × で示します。

    Args:
        portfolio (vbt.Portfolio): Backtester.run() の結果（単一銘柄）。
        df (pd.DataFrame): 日次の株価データとインジケーターの列（Backtester.df）。
        trades (pd.DataFrame): lib.trade_inspect.inspect_trades() の trades。
        lines (pd.DataFrame): lib.trade_inspect.inspect_trades() の lines。
        signals (pd.DataFrame | None): lib.trade_inspect.entry_signal_outcomes() の結果。
            約定しなかったエントリーシグナルを灰色の点で示します。
        title (str): チャートの題名。
        atr_band (tuple[float, float] | None): ATR のボラティリティフィルターの下限・上限（%）。中段に線を引きます。

    Returns:
        plotly.graph_objects.Figure: チャート。
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.15, 0.25],
        subplot_titles=["株価と売買", "ATR / 終値（%）", "資産"],
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="株価", increasing_line_color="#d62728", decreasing_line_color="#1f77b4",
        ),  # fmt: skip
        row=1,
        col=1,
    )
    for col, color in [("short_ma", "#9467bd"), ("long_ma", "#8c564b")]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df[col], name=col, line={"color": color, "width": 1}),
                row=1,
                col=1,
            )

    # トレードごとの SL / TP のライン（トレーリングでは階段状に上がる）
    for col, name, color in [("sl_line", "SL ライン", "#d62728"), ("tp_line", "TP ライン", "#2ca02c")]:
        if not lines.empty and lines[col].notna().any():
            xs, ys = _segments(lines, col)
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys, name=name, mode="lines", line_shape="hv",
                    line={"color": color, "width": 1, "dash": "dot"},
                ),  # fmt: skip
                row=1,
                col=1,
            )

    if not trades.empty:
        sig_cols = [c for c in trades.columns if c.startswith("sig_")]
        entry_text = [
            "<br>".join(
                [f"#{row['trade_id']} 買い {row['size']:,.0f}株（{row['lots']:.0f}単元）",
                 f"シグナルの日: {row['signal_date']:%Y-%m-%d}" if pd.notna(row["signal_date"]) else "",
                 f"損切り幅 {row['sl_pct']:.2%} / 利確幅 {row['tp_pct']:.2%}"]
                + [f"{c}: {row[c]:.4g}" for c in sig_cols if isinstance(row[c], float)]
            )  # fmt: skip
            for row in trades.to_dict("records")
        ]
        fig.add_trace(
            go.Scatter(
                x=trades["entry_time"], y=trades["entry_price"], mode="markers", name="買い",
                marker={"symbol": "triangle-up", "size": 11, "color": "#2ca02c",
                        "line": {"width": 1, "color": "black"}},
                text=entry_text, hoverinfo="text+x",
            ),  # fmt: skip
            row=1,
            col=1,
        )
        closed = trades[trades["status"] == "closed"]
        for reason, group in closed.groupby("exit_reason", sort=False):
            exit_text = [
                f"#{row['trade_id']} {reason}<br>リターン {row['return']:.2%}（{row['r_multiple']:.2f}R）"
                f"<br>保有 {row['holding_days']} 日<br>MFE {row['mfe_r']:.2f}R / MAE {row['mae_r']:.2f}R"
                for row in group.to_dict("records")
            ]
            fig.add_trace(
                go.Scatter(
                    x=group["exit_time"], y=group["exit_price"], mode="markers", name=f"売り（{reason}）",
                    marker={"symbol": "triangle-down", "size": 11,
                            "color": _EXIT_COLORS.get(str(reason), "#7f7f7f"),
                            "line": {"width": 1, "color": "black"}},
                    text=exit_text, hoverinfo="text+x",
                ),  # fmt: skip
                row=1,
                col=1,
            )
        mismatched = trades[~trades["rule_ok"]]
        if not mismatched.empty:
            fig.add_trace(
                go.Scatter(
                    x=mismatched["entry_time"], y=mismatched["entry_price"], mode="markers",
                    name="ルールの検算と不一致",
                    marker={"symbol": "x", "size": 16, "color": "#e377c2"},
                ),  # fmt: skip
                row=1,
                col=1,
            )

    if signals is not None and not signals.empty:
        # 約定しなかったエントリーシグナル。シグナルの行（約定するはずだった日）の安値の少し下に置く
        for outcome, symbol in [("保有中", "circle-open"), ("不成立", "x-thin-open")]:
            rows = signals[signals["outcome"] == outcome]
            if rows.empty:
                continue
            days = pd.DatetimeIndex(rows["time"]).normalize()
            lows = df["Low"].reindex(days) * 0.98
            fig.add_trace(
                go.Scatter(
                    x=days, y=lows, mode="markers", name=f"買いシグナル（{outcome}）",
                    marker={"symbol": symbol, "size": 8, "color": "#7f7f7f",
                            "line": {"width": 1, "color": "#7f7f7f"}},
                    text=[f"{outcome} {d}" for d in rows["detail"]], hoverinfo="text+x",
                ),  # fmt: skip
                row=1,
                col=1,
            )

    if "atr" in df.columns:
        atr_pct = df["atr"] / df["Close"] * 100
        fig.add_trace(
            go.Scatter(x=df.index, y=atr_pct, name="ATR %", line={"color": "#17becf", "width": 1}),
            row=2,
            col=1,
        )
        if atr_band is not None:
            for value in atr_band:
                fig.add_trace(
                    go.Scatter(
                        x=[df.index[0], df.index[-1]], y=[value, value], mode="lines",
                        line={"color": "#7f7f7f", "width": 1, "dash": "dash"}, showlegend=False,
                        hoverinfo="skip",
                    ),  # fmt: skip
                    row=2,
                    col=1,
                )

    value = portfolio.value()
    fig.add_trace(
        go.Scatter(x=value.index, y=value, name="資産", line={"color": "#1f77b4", "width": 1}),
        row=3,
        col=1,
    )

    fig.update_layout(title=title, height=950, hovermode="closest", legend={"orientation": "h"})
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[{"bounds": ["sat", "mon"]}])
    return fig


def save_trade_chart_html(fig: "go.Figure", path: str) -> None:
    """
    trade_chart() のチャートを、ブラウザで開ける HTML ファイルに保存します。

    plotly の JavaScript をファイルに含めるので、ネットにつながっていなくても開けます。

    Args:
        fig (plotly.graph_objects.Figure): trade_chart() の結果。
        path (str): 保存するファイルのパス。
    """
    fig.write_html(path, include_plotlyjs=True)
    logger.info(f"チャートを {path} に保存しました。")


def show(portfolio: vbt.Portfolio) -> None:
    """
    バックテストの結果をチャートで表示します。

    Args:
        portfolio (vbt.Portfolio): バックテスト結果。
    """
    fig = portfolio.plot()
    if fig is None:
        logger.warning("表示できるチャートがありません。")
        return
    fig.show()
