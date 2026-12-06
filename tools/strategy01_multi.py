"""
strategy01 を、ユニバースの銘柄 × パラメータグリッドで回します。

条件は設定ファイル（TOML。既定値は configs/strategy01_multi/default.toml）で渡し、
`--set` で一部だけ上書きできます（#74）。

使い方:
    python -m tools.strategy01_multi
    python -m tools.strategy01_multi --config configs/strategy01_multi/default.toml
    python -m tools.strategy01_multi --set trailing=true,false --set use_tp=false
    python -m tools.strategy01_multi --set universe=large5 --dry-run
    python -m tools.strategy01_multi --set use_tp=false --note "利確なしを試す"

実行するたびに runs/<実行 ID>/ を作り、結果の CSV、使った設定ファイル、実行の記録（run.json）を残し、
runs/index.csv とスプレッドシートの Runs シートに1行追記します（#9）。
"""

import argparse
import dataclasses
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd
import pandas_ta as ta  # noqa: F401
import vectorbt as vbt

from lib import report, setup_logging
from lib.backtester import UNIT_SHARES, Backtester
from lib.benchmark import BENCHMARK_TICKER, buy_and_hold, equal_weight_buy_and_hold
from lib.multi_backtester import MultiBacktester, expand_param_grid, load_universe
from lib.run_config import (
    ConfigError,
    apply_overrides,
    build_dataclass,
    build_grid,
    check_unknown_keys,
    load_toml,
    parse_overrides,
    varied_keys,
)
from lib.run_record import RUNS_DIR, RunRecord, count_trials, start_run
from lib.strategies.exits import (
    AtrStopLoss,
    AtrTakeProfit,
)
from lib.strategies.indicators import (
    AbstractIndicator,
    ATRIndicator,
    ExternalIndicator,
    MAIndicator,
)
from lib.strategies.position_sizing import RiskPercentageSizer
from lib.strategies.signals import (
    AbstractSignal,
    ATRConditionSignal,
    ColumnAboveSignal,
    DeadCrossSignal,
    GoldenCrossSignal,
)
from lib.universe import attach_attributes, data_from_map, load_universe_file, universe_path

# python -m で実行すると __name__ が "__main__" になるため、tools のロガー設定が効く名前を固定で付ける
logger = logging.getLogger("tools.strategy01_multi")

# 既定の設定ファイル
DEFAULT_CONFIG = os.path.join("configs", "strategy01_multi", "default.toml")

# strategy01 のシート（Chart / Orders / Trades）を上書きしないように、シート名に接頭辞を付ける
SHEET_PREFIX = "Multi_"

# 実行記録（#9）のスクリプト名（実行 ID と、試行回数を数える単位）と、一覧を追記するシート
SCRIPT_NAME = "strategy01_multi"
RUNS_SHEET = "Runs"


@dataclass(frozen=True)
class Strategy01Params:
    """
    strategy01 の戦略のパラメータ（設定ファイルの [params] / [portfolio]）。

    既定値は strategy01 と同じです。設定ファイルで省略したパラメータは、この値になります。

    Attributes:
        short (int): 短期 EMA の期間。
        long (int): 長期 EMA の期間。
        tp_mult (float): 利確幅の ATR 倍率（use_tp が False なら使わない）。
        market_filter (bool): True の場合、地合いフィルタ（TOPIX 連動 ETF の短期線 > 長期線の日だけ買う）を
            エントリーの条件に足します。決済には使いません。
        sl_mult (float): 損切り幅の ATR 倍率。RiskPercentageSizer は損切り幅で株数を決めるので、
            大きくするとポジションは小さくなります。
        risk_per_trade (float): 1回の取引で取るリスク（損切りに掛かったときの損失）の、資産に対する割合。
        trailing (bool): True の場合、損切りをトレーリングストップにします。
        use_tp (bool): False の場合、利確を使いません。
        atr_period (int): ATR の期間。
        atr_lower (float): ATR のボラティリティフィルターの下限（ATR / 終値の %）。
        atr_upper (float): ATR のボラティリティフィルターの上限（ATR / 終値の %）。
    """

    short: int = 5
    long: int = 20
    tp_mult: float = 4.0
    market_filter: bool = False
    sl_mult: float = 2.0
    risk_per_trade: float = 0.02
    trailing: bool = False
    use_tp: bool = True
    atr_period: int = 15
    atr_lower: float = 1.5
    atr_upper: float = 5.0


@dataclass(frozen=True)
class MarketSettings:
    """
    地合いフィルタの参照元（lib.benchmark の TOPIX 連動 ETF）の設定（設定ファイルの [market]）。

    Attributes:
        short (int): 短期 SMA の期間。
        long (int): 長期 SMA の期間。
        data_from (str): 参照元のデータを使い始める日。1306.T は 2015-01-05 に、戻らない -90% の足がある
            （#70 で警告だけにしている）。その前後をまたぐと長期線が壊れるため、それより後のデータだけを使う。
            長期線が計算できるのは、ここから long 営業日後からで、それより前は買わない。
    """

    short: int = 50
    long: int = 200
    data_from: str = "2015-01-06"


@dataclass(frozen=True)
class Settings:
    """
    実行全体の設定（設定ファイルの最上位のキーと [market]）。

    Attributes:
        universe (str): 検証する銘柄ユニバース（universes/<名前>.csv。#13）。
            資金共有モードで同じ日に買いが重なった場合は、サイズの小さい順に先着。サイズが同じならファイルの行の順。
        data_start (str): 株価データを読み込み始める日（インジケーターのウォームアップ用に、評価期間より前から読む）。
        eval_start (str): 評価期間の開始日（#38）。
        eval_end (str | None): 評価期間の終了日。None ならデータの最終日まで。
        init_cash (float): 初期資金（独立モードの各口座と、資金共有モードの口座全体に共通）。
            Backtester の既定値（100万円）では、1単元に届かずに捨てられるエントリー注文が多いため、
            1,000万円にしている（#49）。
        fees (float): 手数料（片道の割合）。
        slippage (float): スリッページ（片道の割合）。
        save_to_sheet (bool): 結果を Google スプレッドシートにも出力するか（#64）。CSV は常に出力する。
            出力先は .env の SPREADSHEET_ID / CREDENTIALS_FILE。未設定なら警告してシートへの出力だけを飛ばす。
        market (MarketSettings): 地合いフィルタの参照元の設定。
    """

    universe: str = "jpx_stratified_100"
    data_start: str = "2010-01-01"
    eval_start: str = "2016-06-25"
    eval_end: str | None = None
    init_cash: float = 10_000_000.0
    fees: float = 0.0
    slippage: float = 0.001
    save_to_sheet: bool = True
    market: MarketSettings = field(default_factory=MarketSettings)


@dataclass(frozen=True)
class RunConfig:
    """
    読み込んで検証した設定。

    Attributes:
        settings (Settings): 実行全体の設定。
        grid (dict[str, list[Any]]): 独立モードで試すパラメータグリッド（[params]）。
        portfolio (Strategy01Params): 資金共有モードで使う1組（[portfolio]）。
        compare (list[tuple[str, Strategy01Params]]): 資金共有モードで比較表に並べる別の組と、その名前
            （[[portfolio.compare]]。portfolio からの差分で指定する）。
    """

    settings: Settings
    grid: dict[str, list[Any]]
    portfolio: Strategy01Params
    compare: list[tuple[str, Strategy01Params]]

    def as_dict(self) -> dict[str, Any]:
        """実行記録（run.json）に残すための、全ての設定の値の dict を返します。"""
        return {
            "settings": dataclasses.asdict(self.settings),
            "grid": self.grid,
            "portfolio": dataclasses.asdict(self.portfolio),
            "compare": [{"label": label, **dataclasses.asdict(p)} for label, p in self.compare],
        }

    @property
    def num_combinations(self) -> int:
        """グリッドの組み合わせの数。"""
        n = 1
        for values in self.grid.values():
            n *= len(values)
        return n


def _check_date(value: str | None, key: str) -> date | None:
    """YYYY-MM-DD の日付の文字列を確かめて date にします。"""
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as e:
        raise ConfigError(f"エラー: {key} は YYYY-MM-DD の日付で指定してください: {value!r}") from e


def validate_params(params: Strategy01Params, where: str) -> None:
    """
    パラメータの1組が、意味のある値の組み合わせかを確かめます。

    Args:
        params (Strategy01Params): 確かめるパラメータ。
        where (str): エラーに表示する場所。

    Raises:
        ConfigError: 範囲の外の値、矛盾する組み合わせがある場合。
    """
    problems = []
    if params.short <= 0 or params.long <= 0:
        problems.append("short / long は 1 以上")
    if params.short >= params.long:
        problems.append(f"short（{params.short}）は long（{params.long}）より小さく")
    if params.tp_mult <= 0:
        problems.append("tp_mult は 0 より大きく")
    if params.sl_mult <= 0:
        problems.append("sl_mult は 0 より大きく")
    if not 0 < params.risk_per_trade <= 1:
        problems.append("risk_per_trade は 0 より大きく 1 以下")
    if params.atr_period <= 0:
        problems.append("atr_period は 1 以上")
    if params.atr_lower < 0 or params.atr_lower >= params.atr_upper:
        problems.append(
            f"atr_lower（{params.atr_lower}）は 0 以上で atr_upper（{params.atr_upper}）より小さく"
        )
    if problems:
        raise ConfigError(f"エラー: {where} の値を直してください: {'、'.join(problems)}してください。")


def validate_settings(settings: Settings) -> None:
    """
    実行全体の設定を確かめます（ユニバースのファイルがあるかも確かめる）。

    Raises:
        ConfigError: 範囲の外の値、矛盾する組み合わせ、ユニバースのファイルがない場合。
    """
    data_start = _check_date(settings.data_start, "data_start")
    eval_start = _check_date(settings.eval_start, "eval_start")
    eval_end = _check_date(settings.eval_end, "eval_end")
    _check_date(settings.market.data_from, "market.data_from")
    assert data_start is not None and eval_start is not None
    problems = []
    if eval_start < data_start:
        problems.append("eval_start は data_start 以降に")
    if eval_end is not None and eval_end <= eval_start:
        problems.append("eval_end は eval_start より後に")
    if settings.init_cash <= 0:
        problems.append("init_cash は 0 より大きく")
    if settings.fees < 0 or settings.slippage < 0:
        problems.append("fees / slippage は 0 以上に")
    if not 0 < settings.market.short < settings.market.long:
        problems.append("market.short は 1 以上で market.long より小さく")
    if problems:
        raise ConfigError(f"エラー: 設定の値を直してください: {'、'.join(problems)}してください。")
    path = universe_path(settings.universe)
    if not os.path.isfile(path):
        raise ConfigError(f"エラー: ユニバース {settings.universe} のファイル {path} が見つかりません。")


def load_config(path: str, overrides: Sequence[str] = ()) -> RunConfig:
    """
    設定ファイルを読み込み、`--set` の上書きを反映して、検証した設定を返します。

    Args:
        path (str): 設定ファイルのパス。
        overrides (Sequence[str]): `--set` で渡された `key=値` の文字列。

    Returns:
        RunConfig: 検証した設定。

    Raises:
        ConfigError: 設定に問題がある場合（データを読む前に止めるため）。
    """
    top_level_keys = [f.name for f in dataclasses.fields(Settings)]
    data = apply_overrides(
        load_toml(path), parse_overrides(overrides), top_level_keys, default_section="params"
    )
    check_unknown_keys(data, [*top_level_keys, "params", "portfolio"], "設定ファイルの最上位")

    params_data = data.pop("params", {})
    portfolio_data = dict(data.pop("portfolio", {}))
    compare_data = portfolio_data.pop("compare", [])

    settings = build_dataclass(Settings, data, "")
    validate_settings(settings)

    grid = build_grid(Strategy01Params, params_data, "params")
    for combo in expand_param_grid(grid):
        validate_params(Strategy01Params(**combo), f"params の組み合わせ {combo}")

    portfolio = build_dataclass(Strategy01Params, portfolio_data, "portfolio")
    validate_params(portfolio, "portfolio")

    if not isinstance(compare_data, list):
        raise ConfigError("エラー: portfolio.compare は [[portfolio.compare]] で指定してください。")
    compare = []
    for i, item in enumerate(compare_data):
        where = f"portfolio.compare[{i}]"
        if not isinstance(item, dict) or not isinstance(item.get("label"), str):
            raise ConfigError(f"エラー: {where} には label（比較表での名前）を文字列で指定してください。")
        diff = {k: v for k, v in item.items() if k != "label"}
        merged = build_dataclass(
            Strategy01Params, {**dataclasses.asdict(portfolio), **diff}, where
        )
        validate_params(merged, where)
        compare.append((item["label"], merged))

    return RunConfig(settings=settings, grid=grid, portfolio=portfolio, compare=compare)


def build_strategy(
    params: Strategy01Params,
    settings: Settings,
    market_df: pd.DataFrame | None = None,
) -> Backtester:
    """
    strategy01 の戦略を、パラメータに合わせて作ります。

    Args:
        params (Strategy01Params): 戦略のパラメータ。
        settings (Settings): 実行全体の設定（初期資金・取引コスト・地合いフィルタの参照元の期間）。
        market_df (pd.DataFrame | None): 地合いフィルタの参照元（TOPIX 連動 ETF）の株価データ。

    Returns:
        Backtester: 新しく作った Backtester。

    Raises:
        ValueError: market_filter が True なのに market_df がない場合。
    """
    indicators: list[AbstractIndicator] = [
        MAIndicator("EMA", params.short, params.long),
        ATRIndicator(params.atr_period),
    ]
    entries: list[AbstractSignal] = [
        GoldenCrossSignal(),
        ATRConditionSignal(lower=params.atr_lower, upper=params.atr_upper),
    ]
    if params.market_filter:
        if market_df is None:
            raise ValueError("エラー: 地合いフィルタを使うには、参照元の株価データ（market_df）が必要です。")
        market = settings.market
        indicators.append(
            ExternalIndicator(
                market_df,
                MAIndicator(
                    "SMA", market.short, market.long, short_col="mkt_short_ma", long_col="mkt_long_ma"
                ),
                name=BENCHMARK_TICKER,
            )
        )
        entries.append(ColumnAboveSignal("mkt_short_ma", "mkt_long_ma"))
    return Backtester(
        indicators=indicators,
        entries=entries,
        exits=[DeadCrossSignal()],
        tp=AtrTakeProfit(params.tp_mult) if params.use_tp else None,
        sl=AtrStopLoss(params.sl_mult, is_trailing=params.trailing),
        position_sizer=RiskPercentageSizer(params.risk_per_trade),
        init_cash=settings.init_cash,
        fees=settings.fees,
        slippage=settings.slippage,
    )


def make_factory(
    settings: Settings, market_df: pd.DataFrame | None = None
) -> Callable[..., Backtester]:
    """
    MultiBacktester に渡す factory（パラメータをキーワード引数で受け取って Backtester を返す関数）を作ります。

    Args:
        settings (Settings): 実行全体の設定。
        market_df (pd.DataFrame | None): 地合いフィルタの参照元の株価データ。

    Returns:
        Callable[..., Backtester]: factory。
    """

    def factory(**params: Any) -> Backtester:
        return build_strategy(Strategy01Params(**params), settings, market_df)

    return factory


def lot_cost_table(data: dict[str, pd.DataFrame], init_cash: float) -> pd.DataFrame:
    """
    銘柄ごとに、1単元（実際の100株）の金額と、初期資金に対する割合を求めます。

    1単元が高い銘柄は、サイズが1単元に届かずエントリー注文が捨てられやすくなります。
    期間中の最小・最大を出すのは、株価が上がって途中から買えなくなる銘柄があるためです。

    Args:
        data (dict[str, pd.DataFrame]): ティッカーをキー、株価データを値とする辞書。
        init_cash (float): 初期資金。

    Returns:
        pd.DataFrame: 銘柄をインデックスとする表。列は lot_cost_min / lot_cost_max / max_ratio。
    """
    rows = {}
    for ticker, df in data.items():
        raw_open = df["RawOpen"] if "RawOpen" in df.columns else df["Open"]
        lot_cost = raw_open * UNIT_SHARES
        rows[ticker] = {
            "lot_cost_min": lot_cost.min(),
            "lot_cost_max": lot_cost.max(),
            "max_ratio": lot_cost.max() / init_cash,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def print_config(config: RunConfig) -> None:
    """読み込んだ設定と、グリッドの組み合わせの数を表示します（--dry-run でも表示する）。"""
    print("【実行の設定】")
    for key, value in dataclasses.asdict(config.settings).items():
        print(f"  {key}: {value}")
    print("【パラメータ】（候補が2つ以上のものを、全組み合わせで試す）")
    for key, values in config.grid.items():
        mark = "*" if len(values) > 1 else " "
        print(f" {mark}{key}: {values if len(values) > 1 else values[0]}")
    print(f"【資金共有モード】 {dataclasses.asdict(config.portfolio)}")
    for label, params in config.compare:
        diff = {
            k: v for k, v in dataclasses.asdict(params).items()
            if getattr(config.portfolio, k) != v
        }
        print(f"  比較: {label} {diff}")
    print(f"組み合わせの数: {config.num_combinations}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読みます。"""
    parser = argparse.ArgumentParser(
        description="strategy01 を、ユニバースの銘柄 × パラメータグリッドで回します。"
    )
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG, help=f"設定ファイル（TOML）のパス。既定値は {DEFAULT_CONFIG}"
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="設定の上書き（複数回指定できる）。カンマ区切りでリスト。例: short=5,10 / market.short=60",
    )
    parser.add_argument("--note", default="", help="実行のメモ（実行記録に残す）")
    parser.add_argument(
        "--runs-dir", default=RUNS_DIR, help=f"実行記録を置くフォルダ。既定値は {RUNS_DIR}"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="データを読まずに、設定と組み合わせの数を表示して終わる"
    )
    return parser.parse_args(argv)


def run_backtests(
    config: RunConfig, record: RunRecord
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], vbt.Portfolio]:
    """
    独立モード・資金共有モードのバックテストを実行し、結果を表示して、CSV を実行のフォルダに出力します。

    Args:
        config (RunConfig): 検証した設定。
        record (RunRecord): 実行の記録（CSV の出力先と、データの最終日などの記録に使う）。

    Returns:
        tuple: 実行記録に残す主な指標、スプレッドシートに出力する表（シート名の接頭辞を除いた名前 -> 表）、
            資金共有モードの Portfolio。
    """
    settings = config.settings
    shown_params = varied_keys(config.grid) or list(config.grid)
    eval_period = {"start": settings.eval_start, "end": settings.eval_end}

    universe = load_universe_file(universe_path(settings.universe))
    report.print_universe_note(universe, settings.universe)
    # 上場前のデータが壊れている銘柄は、ユニバースの data_from の日から使う（#70）
    data = load_universe(
        universe["ticker"], start=settings.data_start, data_from=data_from_map(universe)
    )
    logger.info(
        f"組み合わせ {config.num_combinations} × 銘柄 {len(data)} = {config.num_combinations * len(data)} 回の実行"
    )
    # 結果はデータの時点で変わるため、銘柄ごとのデータの最終日の範囲を記録する（#9）
    last_dates = [df.index.max() for df in data.values()]
    record.update(
        num_tickers=len(data),
        num_backtests=config.num_combinations * len(data),
        data_last_min=min(last_dates).strftime("%Y-%m-%d") if last_dates else None,
        data_last_max=max(last_dates).strftime("%Y-%m-%d") if last_dates else None,
    )
    # TOPIX 連動 ETF。地合いフィルタの参照元と、買い持ちの比較（3'）に使う
    index_df = load_universe(
        [BENCHMARK_TICKER],
        start=settings.data_start,
        data_from={BENCHMARK_TICKER: settings.market.data_from},
    ).get(BENCHMARK_TICKER)
    if index_df is None:
        raise RuntimeError(f"{BENCHMARK_TICKER} のデータが取得できないため、地合いフィルタを検証できません。")
    mb = MultiBacktester(make_factory(settings, index_df), config.grid)

    # 0. 初期資金に対する1単元の金額（高い銘柄はエントリー注文が捨てられやすい）
    lot_costs = lot_cost_table(data, settings.init_cash)
    print("【1単元の金額（初期資金に対する割合）】")
    print(lot_costs)
    for ticker in lot_costs.index[lot_costs["max_ratio"] > 1]:
        logger.warning(f"[{ticker}] 期間中に1単元の金額が初期資金を超えています。")

    # 1. 銘柄 × パラメータごとに独立して実行
    # 業種・規模で集計できるように、ユニバースの属性を結合する。どのユニバースの結果かを CSV に残す
    summary = attach_attributes(mb.run_independent(data, **eval_period), universe)
    summary.insert(0, "universe", settings.universe)
    summary.insert(0, "run_id", record.run_id)
    summary.to_csv(record.path("multi_summary.csv"), index=False)
    # スプレッドシートに出力する表（シート名の接頭辞を除いた名前 -> 表）
    sheet_tables: dict[str, pd.DataFrame] = {"Summary": summary}

    # 2. パラメータごとに銘柄横断で集計（多くの銘柄で安定しているかを見る）
    # CSV には全てのパラメータの列を残し、表示では候補が2つ以上のパラメータだけを出す
    by_params = mb.aggregate(summary)
    by_params.insert(0, "universe", settings.universe)
    by_params.insert(0, "run_id", record.run_id)
    by_params.to_csv(record.path("multi_by_params.csv"), index=False)
    sheet_tables["ByParams"] = by_params
    print("【パラメータごとの銘柄横断集計】")
    print(
        by_params.drop(columns=[k for k in config.grid if k not in shown_params]).sort_values(
            "sharpe_median", ascending=False
        )
    )
    # 銘柄ごとの買い持ちとの比較（#8）。beat_bh_ratio は、買い持ちより CAGR が高かった銘柄の割合
    print("【パラメータごとの、銘柄ごとの買い持ちとの比較】")
    print(
        by_params[
            [*shown_params, "cagr_median", "bh_cagr_median", "excess_cagr_median", "beat_bh_ratio"]
        ].sort_values("excess_cagr_median", ascending=False)
    )

    # 2'. パラメータ × 規模区分・業種で集計（特定の規模・業種だけで効いていないかを見る）
    for col in ["size", "sector"]:
        by_attr = mb.aggregate(summary, by=[col])
        by_attr.insert(0, "universe", settings.universe)
        by_attr.insert(0, "run_id", record.run_id)
        by_attr.to_csv(record.path(f"multi_by_{col}.csv"), index=False)
        sheet_tables[f"By{col.capitalize()}"] = by_attr
    print("【パラメータ × 規模区分の集計（sharpe_median）】")
    print(
        mb.aggregate(summary, by=["size"])
        .pivot_table(index=shown_params, columns="size", values="sharpe_median", sort=False)
    )

    # 3. 資金共有モード（全銘柄を1つの口座で運用）。比較の組は 3' の比較表に並べる
    portfolio = mb.run_portfolio(
        data, params=dataclasses.asdict(config.portfolio), **eval_period
    )
    compared = {
        label: mb.run_portfolio(data, params=dataclasses.asdict(params), **eval_period)
        for label, params in config.compare
    }
    print("【資金共有モードの結果】")
    report.print_summary(portfolio)
    for label, result in compared.items():
        print(f"【資金共有モードの結果（{label}）】")
        report.print_summary(result)
    report.save_trades_csv(portfolio, record.path("multi_portfolio_trades.csv"))

    # 3'. 買い持ちとの比較（#8）。同じ評価期間・初期資金・取引コストで、
    # - ユニバースの等金額の買い持ち: 銘柄の選び方（生存者バイアスを含む）を除いた、戦略だけの差を見る
    # - TOPIX 連動 ETF の買い持ち: 市場全体の追い風を除いても勝っているかを見る
    bh_params = {
        **eval_period,
        "init_cash": settings.init_cash,
        "fees": settings.fees,
        "slippage": settings.slippage,
    }
    benchmarks = {
        **compared,
        "ユニバース等金額 買い持ち": equal_weight_buy_and_hold(data, **bh_params),
        f"{BENCHMARK_TICKER} 買い持ち": buy_and_hold(index_df, **bh_params),
    }
    comparison = report.print_benchmark_comparison(portfolio, benchmarks)
    comparison.to_csv(record.path("multi_benchmark.csv"))
    benchmark_sheet = comparison.reset_index(names="metric")
    benchmark_sheet.insert(0, "run_id", record.run_id)
    sheet_tables["Benchmark"] = benchmark_sheet

    # 4. 実行記録に残す主な指標
    results = run_results(config, by_params, comparison, shown_params)
    return results, sheet_tables, portfolio


def config_summary(config: RunConfig) -> dict[str, Any]:
    """
    実行記録の一覧（index.csv / Runs シート）に入れる、設定の要約を作ります。

    スマホで見ても横に長くなりすぎないように、パラメータは「候補が2つ以上のもの」と
    「既定値から変えた固定のもの」だけを1列の文字列にまとめます。
    """
    defaults = dataclasses.asdict(Strategy01Params())
    parts = []
    for key, values in config.grid.items():
        if len(values) > 1:
            parts.append(f"{key}={','.join(str(v) for v in values)}")
        elif values[0] != defaults[key]:
            parts.append(f"{key}={values[0]}")
    settings = config.settings
    return {
        "universe": settings.universe,
        "eval_start": settings.eval_start,
        "eval_end": settings.eval_end or "",
        "params": " ".join(parts),
    }


def run_results(
    config: RunConfig,
    by_params: pd.DataFrame,
    comparison: pd.DataFrame,
    shown_params: list[str],
) -> dict[str, Any]:
    """
    実行記録に残す主な指標をまとめます。

    独立モードは sharpe_median が最も高い組と、その指標。資金共有モードは口座の指標と、1306.T の買い持ちの CAGR。

    Args:
        config (RunConfig): 検証した設定。
        by_params (pd.DataFrame): パラメータごとの銘柄横断の集計（MultiBacktester.aggregate）。
        comparison (pd.DataFrame): 資金共有モードと買い持ちの比較表（行は指標、列は戦略・ベンチマーク）。
        shown_params (list[str]): 候補が2つ以上のパラメータ。

    Returns:
        dict[str, Any]: 指標の名前と値。
    """
    results: dict[str, Any] = {}
    ranked = by_params.dropna(subset=["sharpe_median"]).sort_values("sharpe_median", ascending=False)
    if not ranked.empty:
        best = ranked.iloc[0]
        results["best_params"] = " ".join(f"{k}={best[k]}" for k in shown_params)
        for col in ["sharpe_median", "cagr_median", "excess_cagr_median", "beat_bh_ratio"]:
            if col in best.index:
                results[f"best_{col}"] = best[col]
    for metric in ["cagr", "max_drawdown", "sharpe"]:
        results[f"portfolio_{metric}"] = comparison.loc[metric, "strategy"]
    bh_col = f"{BENCHMARK_TICKER} 買い持ち"
    if bh_col in comparison.columns:
        results["bh_index_cagr"] = comparison.loc["cagr", bh_col]
    return results


def _sheet_trials(settings: Settings) -> int:
    """
    スプレッドシートの Runs シートから、このスクリプトのこれまでの試行回数を数えます（#75）。

    GitHub Actions では runs/index.csv が毎回空になるため、累計はこれと index.csv の大きい方にします。
    出力しない設定・未設定なら 0。読み込みに失敗しても実行は止めず、警告して 0 を返します（index.csv だけで数える）。
    """
    if not (settings.save_to_sheet and report.sheet_is_configured()):
        return 0
    try:
        return count_trials(report.read_sheet_table(RUNS_SHEET), SCRIPT_NAME)
    except Exception:
        logger.warning(
            "Runs シートから試行回数を読めませんでした。runs/index.csv だけで数えます。", exc_info=True
        )
        return 0


def _append_runs_sheet(row: dict[str, Any], settings: Settings) -> None:
    """実行記録の行を、スプレッドシートの Runs シートに追記します（出力しない設定・未設定なら何もしない）。"""
    if settings.save_to_sheet and report.sheet_is_configured():
        report.append_row_to_sheet(row, RUNS_SHEET)


def main(argv: Sequence[str] | None = None) -> None:
    """
    設定を読み込み、独立モード・資金共有モードのバックテストを実行して、結果を表示・出力します。

    実行ごとに runs/<実行 ID>/ を作り、結果の CSV と実行の記録を残します（#9）。
    設定の誤りで止まった実行は記録しません。設定の検証を通った後に失敗した実行は、
    試行回数に数えるために status=failed で記録します。

    Args:
        argv (Sequence[str] | None): コマンドライン引数（None なら sys.argv）。
    """
    args = parse_args(argv)
    config = load_config(args.config, args.overrides)
    print_config(config)
    if args.dry_run:
        return

    settings = config.settings
    summary = config_summary(config)
    record = start_run(
        SCRIPT_NAME,
        args.config,
        args.overrides,
        config=config.as_dict(),
        note=args.note,
        runs_dir=args.runs_dir,
    )
    record.update(
        universe=settings.universe,
        eval_start=settings.eval_start,
        eval_end=settings.eval_end,
        num_combinations=config.num_combinations,
    )
    try:
        results, sheet_tables, portfolio = run_backtests(config, record)
    except BaseException:
        row = record.finish("failed", summary=summary, other_trials=_sheet_trials(settings))
        try:
            _append_runs_sheet(row, settings)
        except Exception:
            logger.exception("Runs シートへの追記に失敗しました。")
        raise

    row = record.finish(
        "completed",
        results=results,
        summary={**summary, **results},
        other_trials=_sheet_trials(settings),
    )
    print(f"結果の出力先: {record.run_dir}（試行回数の累計: {row['cumulative_trials']}）")

    # スプレッドシートへの出力（Multi_ のシートは実行するたびに上書き、Runs シートは追記）
    if not settings.save_to_sheet:
        return
    if not report.sheet_is_configured():
        logger.warning(
            "SPREADSHEET_ID が設定されていないため、スプレッドシートへの出力を飛ばしました（CSV は出力済み）。"
        )
        return
    for name, table in sheet_tables.items():
        report.save_table_to_sheet(table, f"{SHEET_PREFIX}{name}")
    report.save_trades_to_sheet(portfolio, sheet_name=f"{SHEET_PREFIX}PortfolioTrades")
    _append_runs_sheet(row, settings)


if __name__ == "__main__":
    setup_logging()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    try:
        main()
    except ConfigError as e:
        # 設定の誤りは、トレースバックなしでメッセージだけを出して終わる
        raise SystemExit(str(e)) from None
