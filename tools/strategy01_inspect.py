"""
strategy01 を1銘柄で実行し、トレードごとの明細とチャートで売買を詳しく確かめます。

strategy01_multi で全体の傾向を見たあと、気になる銘柄で「ルールどおりに売買できているか」
「株価が期待どおりに動いたか、違ったなら何が違ったか」を見るためのスクリプトです。
戦略の組み立てと設定ファイル（TOML）・`--set` は strategy01_multi と同じものを使うので、
multi の結果の1行（銘柄 × パラメータ）と同じ条件で実行できます。

使い方:
    python -m tools.strategy01_inspect --ticker 7203.T --set short=5 --set long=20 --set tp_mult=4 --set market_filter=false
    python -m tools.strategy01_inspect --ticker 7203.T --run 20261213-150000_strategy01_multi --set short=10 ...
    python -m tools.strategy01_inspect --ticker 7203.T --portfolio   # 設定ファイルの [portfolio] の組を使う

`--run` を付けると、その実行のフォルダの設定ファイル（config.toml）と `--set` を引き継ぎ、
さらに `--set` で上書きします。グリッドで候補が2つ以上あるパラメータは、`--set` で1つに絞ってください。

実行するたびに runs/<実行 ID>/ を作り、次のファイルを出します（#9 の実行記録と同じ仕組み）。

- inspect_trades.csv: トレードの明細（決済の理由、SL/TP のライン、MFE/MAE、シグナルの日の指標の値、ルールの検算）
- inspect_by_reason.csv: 決済の理由ごとの集計
- inspect_signals.csv: エントリーシグナルごとの結果（約定・保有中・不成立）
- inspect_daily.csv: 日ごとの株価・指標・シグナル・約定（lib.report.chart_table）
- inspect_chart.html: ブラウザで開くチャート
"""

import argparse
import dataclasses
import json
import logging
import os
from collections.abc import Sequence
from typing import Any

import pandas as pd
import pandas_ta as ta  # noqa: F401

from lib import report, setup_logging
from lib.benchmark import BENCHMARK_TICKER, buy_and_hold
from lib.metrics import calc_metrics
from lib.multi_backtester import load_universe
from lib.run_config import ConfigError, varied_keys
from lib.run_record import CONFIG_COPY_NAME, RECORD_NAME, RUNS_DIR, start_run
from lib.trade_inspect import (
    breakeven_win_rate,
    entry_signal_outcomes,
    inspect_trades,
    summarize_trades,
)
from lib.universe import data_from_map, load_universe_file, universe_path
from tools.strategy01_multi import (
    DEFAULT_CONFIG,
    RunConfig,
    Strategy01Params,
    build_strategy,
    load_config,
)

logger = logging.getLogger("tools.strategy01_inspect")

# 実行記録（#9）のスクリプト名
SCRIPT_NAME = "strategy01_inspect"

# 決済後の値動きを見る営業日数
POST_EXIT_DAYS = 10


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読みます。"""
    parser = argparse.ArgumentParser(
        description="strategy01 を1銘柄で実行し、トレードごとの明細とチャートを出します。"
    )
    parser.add_argument("--ticker", required=True, help="銘柄コード（例: 7203.T）")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--config", default=None, help=f"設定ファイル（TOML）のパス。既定値は {DEFAULT_CONFIG}"
    )
    source.add_argument(
        "--run",
        default=None,
        metavar="RUN_ID",
        help="strategy01_multi の実行 ID。その実行の設定ファイルと --set を引き継ぐ",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="設定の上書き（複数回指定できる）。グリッドの候補を1つに絞るのにも使う",
    )
    parser.add_argument(
        "--portfolio",
        action="store_true",
        help="[params] のグリッドではなく、資金共有モードの [portfolio] の組を使う",
    )
    parser.add_argument("--note", default="", help="実行のメモ（実行記録に残す）")
    parser.add_argument(
        "--runs-dir", default=RUNS_DIR, help=f"実行記録を置くフォルダ。既定値は {RUNS_DIR}"
    )
    return parser.parse_args(argv)


def resolve_config_source(
    config: str | None, run_id: str | None, overrides: Sequence[str], runs_dir: str
) -> tuple[str, list[str]]:
    """
    使う設定ファイルと `--set` を決めます。

    `--run` を指定した場合は、その実行のフォルダの設定ファイルのコピーと、その実行の `--set` を使い、
    後ろにこの実行の `--set` を足します（後に書いたものが優先されます）。

    Args:
        config (str | None): `--config` の値。
        run_id (str | None): `--run` の値。
        overrides (Sequence[str]): この実行の `--set`。
        runs_dir (str): 実行記録のフォルダ。

    Returns:
        tuple[str, list[str]]: 設定ファイルのパスと、反映する `--set` の全て。

    Raises:
        ConfigError: `--run` の実行のフォルダや記録が見つからない場合。
    """
    if run_id is None:
        return config or DEFAULT_CONFIG, list(overrides)
    run_dir = os.path.join(runs_dir, run_id)
    config_path = os.path.join(run_dir, CONFIG_COPY_NAME)
    record_path = os.path.join(run_dir, RECORD_NAME)
    if not (os.path.isfile(config_path) and os.path.isfile(record_path)):
        raise ConfigError(f"エラー: 実行 {run_id} の記録（{config_path} / run.json）が見つかりません。")
    with open(record_path, encoding="utf-8") as f:
        previous = json.load(f).get("overrides", [])
    return config_path, [*previous, *overrides]


def select_params(config: RunConfig, use_portfolio: bool) -> Strategy01Params:
    """
    設定から、実行するパラメータの1組を選びます。

    Args:
        config (RunConfig): 読み込んだ設定。
        use_portfolio (bool): True なら資金共有モードの [portfolio] の組を使います。

    Returns:
        Strategy01Params: パラメータの1組。

    Raises:
        ConfigError: [params] のグリッドに、候補が2つ以上のパラメータが残っている場合。
    """
    if use_portfolio:
        return config.portfolio
    varied = varied_keys(config.grid)
    if varied:
        candidates = "、".join(
            f"{k}={','.join(str(v) for v in config.grid[k])}" for k in varied
        )
        example = " ".join(f"--set {k}={config.grid[k][0]}" for k in varied)
        raise ConfigError(
            f"エラー: 候補が2つ以上のパラメータがあります（{candidates}）。"
            f"1つに絞ってください（例: {example}）。資金共有モードの組を使うなら --portfolio を付けてください。"
        )
    return Strategy01Params(**{k: values[0] for k, values in config.grid.items()})


def print_params(ticker: str, params: Strategy01Params, config: RunConfig) -> None:
    """実行する条件を表示します。"""
    settings = config.settings
    print(f"【条件】銘柄 {ticker}  評価期間 {settings.eval_start} 〜 {settings.eval_end or 'データの最終日'}")
    print("  " + " ".join(f"{k}={v}" for k, v in dataclasses.asdict(params).items()))
    print(
        f"  init_cash={settings.init_cash:,.0f} fees={settings.fees} slippage={settings.slippage}"
    )


def load_data(
    ticker: str, config: RunConfig, need_market: bool
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    銘柄と、地合いフィルタの参照元（1306.T）の株価データを読み込みます。

    銘柄がユニバースにあれば、ユニバースの data_from の日から読み込みます（strategy01_multi と同じ）。

    Raises:
        RuntimeError: 株価データが取得できない場合。
    """
    settings = config.settings
    universe = load_universe_file(universe_path(settings.universe))
    data = load_universe([ticker], start=settings.data_start, data_from=data_from_map(universe))
    if ticker not in data:
        raise RuntimeError(f"{ticker} の株価データが取得できませんでした。")
    # 地合いフィルタを使わなくても、買い持ちの比較に使う。そのときは取得できなくても止めない
    market_df = load_universe(
        [BENCHMARK_TICKER],
        start=settings.data_start,
        data_from={BENCHMARK_TICKER: settings.market.data_from},
    ).get(BENCHMARK_TICKER)
    if need_market and market_df is None:
        raise RuntimeError(f"{BENCHMARK_TICKER} のデータが取得できないため、地合いフィルタを使えません。")
    return data[ticker], market_df


def run_inspection(
    ticker: str, params: Strategy01Params, config: RunConfig, out_dir: str
) -> dict[str, Any]:
    """
    1銘柄のバックテストを実行し、明細・集計・チャートを out_dir に出力して、主な結果を表示します。

    Args:
        ticker (str): 銘柄コード。
        params (Strategy01Params): パラメータの1組。
        config (RunConfig): 読み込んだ設定。
        out_dir (str): 出力先のフォルダ。

    Returns:
        dict[str, Any]: 実行記録に残す主な指標。
    """
    settings = config.settings
    df, market_df = load_data(ticker, config, params.market_filter)
    backtester = build_strategy(params, settings, market_df)
    portfolio = backtester.run(df, name=ticker, start=settings.eval_start, end=settings.eval_end)
    assert backtester.df is not None and backtester.sim_inputs is not None
    bars = backtester.sim_inputs

    inspection = inspect_trades(
        portfolio, bars, backtester.df, backtester.slippage, post_exit_days=POST_EXIT_DAYS
    )
    trades = inspection.trades
    by_reason = summarize_trades(trades)
    signals = entry_signal_outcomes(portfolio, bars)

    trades.to_csv(os.path.join(out_dir, "inspect_trades.csv"), index=False)
    by_reason.to_csv(os.path.join(out_dir, "inspect_by_reason.csv"))
    signals.to_csv(os.path.join(out_dir, "inspect_signals.csv"), index=False)
    report.chart_table(
        portfolio, backtester.df, backtester.entries_series, backtester.exits_series
    ).to_csv(os.path.join(out_dir, "inspect_daily.csv"))
    fig = report.trade_chart(
        portfolio,
        backtester.df,
        trades,
        inspection.lines,
        signals,
        title=f"strategy01 {ticker}",
        atr_band=(params.atr_lower, params.atr_upper),
    )
    report.save_trade_chart_html(fig, os.path.join(out_dir, "inspect_chart.html"))

    # 表示
    report.print_summary(portfolio, n_orders=0)
    bh_params = {
        "start": settings.eval_start,
        "end": settings.eval_end,
        "init_cash": settings.init_cash,
        "fees": settings.fees,
        "slippage": settings.slippage,
    }
    benchmarks = {f"{ticker} 買い持ち": buy_and_hold(df, **bh_params)}
    if market_df is not None:
        benchmarks[f"{BENCHMARK_TICKER} 買い持ち"] = buy_and_hold(market_df, **bh_params)
    report.print_benchmark_comparison(portfolio, benchmarks)

    print("【エントリーシグナルの結果】")
    print(signals["outcome"].value_counts().to_string() if not signals.empty else "シグナルなし")
    dropped = signals[signals["outcome"] == "不成立"]
    if not dropped.empty:
        print(f"  不成立の理由: {dropped['detail'].value_counts().to_dict()}")

    print("【決済の理由ごとの集計】")
    print(by_reason.to_string(float_format=lambda v: f"{v:.3f}"))
    breakeven = breakeven_win_rate(params.sl_mult, params.tp_mult if params.use_tp else None)
    if pd.notna(breakeven):
        print(
            f"  目安: 損切り {params.sl_mult}ATR / 利確 {params.tp_mult}ATR だけで決済すると、"
            f"損益分岐の勝率は {breakeven:.1%}（売りシグナルの決済とコストは含まない）"
        )

    mismatched = trades[~trades["rule_ok"]] if not trades.empty else trades
    if mismatched.empty:
        print(f"【ルールの検算】全 {len(trades)} トレードの約定が、売買のルールの検算と一致しました。")
    else:
        logger.warning(
            f"[{ticker}] {len(mismatched)} 件のトレードの約定が、売買のルールの検算と一致しません"
            "（inspect_trades.csv の rule_ok を確認してください）。"
        )
    print(f"結果の出力先: {out_dir}（チャートは inspect_chart.html をブラウザで開く）")

    metrics = calc_metrics(portfolio)
    return {
        "ticker": ticker,
        **{k: metrics[k] for k in ["cagr", "max_drawdown", "sharpe", "num_trades", "win_rate"]},
        "rule_mismatches": len(mismatched),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """
    設定を読み込み、1銘柄のバックテストを実行して、明細・集計・チャートを出力します。

    Args:
        argv (Sequence[str] | None): コマンドライン引数（None なら sys.argv）。
    """
    args = parse_args(argv)
    config_path, overrides = resolve_config_source(
        args.config, args.run, args.overrides, args.runs_dir
    )
    config = load_config(config_path, overrides)
    params = select_params(config, args.portfolio)
    print_params(args.ticker, params, config)

    # 再現用のコマンドに銘柄が入るように、銘柄も --set と同じ形で記録する（設定には使わない）
    record = start_run(
        SCRIPT_NAME,
        config_path,
        overrides,
        config={
            "ticker": args.ticker,
            "settings": dataclasses.asdict(config.settings),
            "params": dataclasses.asdict(params),
        },
        note=args.note,
        runs_dir=args.runs_dir,
    )
    record.update(
        ticker=args.ticker,
        source_run=args.run,
        use_portfolio=args.portfolio,
        command=f"{record.data['command']} --ticker {args.ticker}"
        + (" --portfolio" if args.portfolio else ""),
    )
    summary = {
        "universe": config.settings.universe,
        "eval_start": config.settings.eval_start,
        "eval_end": config.settings.eval_end or "",
        "params": f"ticker={args.ticker} "
        + " ".join(f"{k}={v}" for k, v in dataclasses.asdict(params).items()),
    }
    try:
        results = run_inspection(args.ticker, params, config, record.run_dir)
    except BaseException:
        record.finish("failed", summary=summary)
        raise
    record.finish("completed", results=results, summary={**summary, **results})


if __name__ == "__main__":
    setup_logging()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    try:
        main()
    except ConfigError as e:
        # 設定の誤りは、トレースバックなしでメッセージだけを出して終わる
        print(e)
        raise SystemExit(2) from None
