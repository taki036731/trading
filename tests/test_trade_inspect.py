"""
1銘柄の売買の検証・分析（lib/trade_inspect.py）と、tools/strategy01_inspect.py のテスト。
"""

import json

import numpy as np
import pandas as pd
import pytest

from lib.backtester import Backtester
from lib.run_config import ConfigError
from lib.run_record import INDEX_NAME
from lib.strategies.exits import AtrStopLoss, AtrTakeProfit
from lib.strategies.position_sizing import RiskPercentageSizer
from lib.strategies.signals import DeadCrossSignal, GoldenCrossSignal
from lib.trade_inspect import (
    EXIT_OPEN,
    EXIT_SIGNAL,
    EXIT_SL,
    EXIT_TP,
    breakeven_win_rate,
    entry_signal_outcomes,
    inspect_trades,
    summarize_trades,
)
from tools import strategy01_inspect as s01i
from tools import strategy01_multi as s01m

from .helpers import create_base_df, create_random_walk_df
from .test_run_config import DEFAULT_CONFIG, REPO_ROOT, _fake_load_universe

# index=10 でゴールデンクロス -> index=11 の始値 1000 でエントリー
ENTRY = 11


def _flat_df(days: int = 30) -> pd.DataFrame:
    """値動きのない DataFrame（O=C=1000, H=1010, L=990, ATR=20）。index=11 の始値でエントリーする。"""
    df = create_base_df(days=days)
    df[["Open", "Close"]] = 1000.0
    df["High"] = 1010.0
    df["Low"] = 990.0
    df.loc[df.index[0:10], "short_ma"] = 990
    df.loc[df.index[10:], "short_ma"] = 1010
    df["long_ma"] = 1000
    return df


def _set_bar(df: pd.DataFrame, i: int, o: float, h: float, low: float, c: float) -> None:
    df.loc[df.index[i], ["Open", "High", "Low", "Close"]] = [o, h, low, c]


def _build(slippage: float = 0.0, trailing: bool = False, tp: float | None = 4) -> Backtester:
    """損切り 2ATR（4%）・利確 4ATR（8%）・デッドクロスで決済する戦略"""
    return Backtester(
        indicators=[],
        entries=[GoldenCrossSignal()],
        exits=[DeadCrossSignal()],
        tp=AtrTakeProfit(tp) if tp is not None else None,
        sl=AtrStopLoss(2, is_trailing=trailing),
        position_sizer=RiskPercentageSizer(0.02),
        init_cash=10_000_000,
        fees=0.0,
        slippage=slippage,
    )


def _inspect(backtester: Backtester, df: pd.DataFrame):
    portfolio = backtester.run(df)
    assert backtester.sim_inputs is not None and backtester.df is not None
    result = inspect_trades(portfolio, backtester.sim_inputs, backtester.df, backtester.slippage)
    return portfolio, result


@pytest.mark.parametrize(
    "bar, reason, raw_price",
    [
        # ラインは約定価格 1001（スリッページ込み）が基準: SL 960.96、TP 1081.08
        ((1000, 1010, 950, 960), EXIT_SL, 1001 * 0.96),  # 安値が SL ラインに届く
        ((940, 950, 930, 940), EXIT_SL, 940.0),  # 窓を開けて SL ラインの下で寄る -> 始値
        ((1000, 1090, 990, 1050), EXIT_TP, 1001 * 1.08),  # 高値が TP ラインに届く
        ((1000, 1090, 950, 1000), EXIT_SL, 1001 * 0.96),  # 両方に届いたら SL が優先
    ],
)
def test_exit_reason_and_price_for_stops(bar, reason, raw_price):
    """SL / TP の決済の理由・行・価格が、vectorbt の約定と一致することをテスト（スリッページあり）"""
    df = _flat_df()
    _set_bar(df, ENTRY + 2, *bar)
    _, result = _inspect(_build(slippage=0.001), df)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == reason
    assert trade["exit_time"] == df.index[ENTRY + 2]
    assert trade["exit_price"] == pytest.approx(raw_price * 0.999)
    assert trade["rule_ok"]
    entry = 1000 * 1.001
    assert trade["sl_line_entry"] == pytest.approx(entry * 0.96)
    assert trade["tp_line"] == pytest.approx(entry * 1.08)
    assert trade["holding_days"] == 2
    assert trade["signal_date"] == df.index[ENTRY - 1]
    assert trade["sig_short_ma"] == 1010
    assert trade["lots"] == trade["size"] / 100


def test_exit_reason_signal_and_open_trade():
    """デッドクロスの決済は売りシグナル、期間の最後まで持ったトレードは保有中になることをテスト"""
    df = _flat_df(days=40)
    df.loc[df.index[20:], "short_ma"] = 990  # index=20 でデッドクロス -> index=21 の始値で決済
    df.loc[df.index[30:], "short_ma"] = 1010  # index=30 で再びゴールデンクロス -> 最後まで保有
    _, result = _inspect(_build(), df)
    trades = result.trades
    assert list(trades["exit_reason"]) == [EXIT_SIGNAL, EXIT_OPEN]
    assert trades["exit_time"].iloc[0] == df.index[21]
    assert trades["rule_ok"].all()
    assert trades["holding_days"].iloc[0] == 10
    assert pd.isna(trades["exit_time"].iloc[1])


def test_mfe_mae_and_r_multiple():
    """MFE / MAE とその R 倍、利確幅に届いたかを、保有中の高値・安値から計算することをテスト"""
    df = _flat_df()
    _set_bar(df, ENTRY + 1, 1000, 1060, 980, 1000)  # +6% / -2%
    _set_bar(df, ENTRY + 2, 1000, 1010, 950, 960)  # SL 960 で決済
    _, result = _inspect(_build(), df)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == EXIT_SL
    assert trade["mfe_pct"] == pytest.approx(0.06)
    assert trade["mae_pct"] == pytest.approx(-0.04)  # 決済価格（960）まで
    assert trade["mfe_r"] == pytest.approx(1.5)
    assert trade["mae_r"] == pytest.approx(-1.0)
    assert trade["r_multiple"] == pytest.approx(-1.0)
    assert not trade["tp_reached"]


def test_trailing_lines_follow_high():
    """トレーリングでは、SL ラインが前の行までの最高値に合わせて上がることをテスト"""
    df = _flat_df()
    _set_bar(df, ENTRY + 1, 1050, 1060, 1040, 1050)
    _set_bar(df, ENTRY + 2, 1090, 1100, 1080, 1090)
    _set_bar(df, ENTRY + 3, 1080, 1085, 1050, 1080)  # 1100 × 0.96 = 1056 を割る
    _, result = _inspect(_build(trailing=True, tp=None), df)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == EXIT_SL
    assert trade["sl_line_exit"] == pytest.approx(1056)
    assert trade["rule_ok"]
    lines = result.lines.set_index("time")["sl_line"]
    # エントリー当日は2行に分かれ、12:00 の行の高値 1010 で翌日のラインが上がる
    assert lines.loc[df.index[ENTRY + 1]] == pytest.approx(1010 * 0.96)
    assert lines.loc[df.index[ENTRY + 3]] == pytest.approx(1100 * 0.96)


@pytest.mark.parametrize("trailing, use_tp", [(False, True), (True, True), (True, False)])
def test_rule_check_matches_vectorbt_on_random_walks(trailing, use_tp):
    """
    インジケーターから通しで動かしたランダムウォークで、全てのトレードの約定が
    売買のルールの検算（決済の理由・行・価格）と一致することをテスト
    """
    params = s01m.Strategy01Params(trailing=trailing, use_tp=use_tp, atr_lower=0.5, atr_upper=20)
    settings = s01m.Settings(slippage=0.001)
    count = 0
    for seed in range(5):
        df = create_random_walk_df(days=600, seed=seed)
        backtester = s01m.build_strategy(params, settings)
        portfolio = backtester.run(df, start="2020-06-01")
        assert backtester.sim_inputs is not None and backtester.df is not None
        trades = inspect_trades(
            portfolio, backtester.sim_inputs, backtester.df, backtester.slippage
        ).trades
        count += len(trades)
        assert trades["rule_ok"].all(), trades[~trades["rule_ok"]]
        assert (trades["exit_reason"] != "不明").all()
        np.testing.assert_allclose(trades["lots"], trades["lots"].round())
    assert count > 30


def test_inspect_trades_rejects_unsplit_bars():
    """vectorbt に渡した入力（足の分割後）以外を渡すとエラーになることをテスト"""
    df = _flat_df()
    _set_bar(df, ENTRY, 1000, 1010, 950, 960)  # エントリー当日に SL に届く -> 足が分かれる
    backtester = _build()
    portfolio = backtester.run(df)
    prepared = backtester.prepare(df)
    with pytest.raises(ValueError, match="sim_inputs"):
        inspect_trades(portfolio, prepared, df, 0.0)


def test_entry_signal_outcomes():
    """エントリーシグナルが、約定・保有中・不成立（1単元に届かない）に分かれることをテスト"""
    df = _flat_df(days=40)
    # index=10 と index=15 にゴールデンクロス（決済のシグナルを使わないので、2回目は保有中）
    df.loc[df.index[12:15], "short_ma"] = 990
    backtester = _build()
    backtester.exits = []
    portfolio = backtester.run(df)
    assert backtester.sim_inputs is not None
    outcomes = entry_signal_outcomes(portfolio, backtester.sim_inputs)
    assert list(outcomes["outcome"]) == ["約定", "保有中"]

    # 初期資金が1単元に届かなければ、注文が捨てられて不成立になる
    poor = Backtester(
        indicators=[],
        entries=[GoldenCrossSignal()],
        exits=[],
        sl=AtrStopLoss(2),
        position_sizer=RiskPercentageSizer(0.02),
        init_cash=50_000,
    )
    portfolio = poor.run(df)
    assert poor.sim_inputs is not None
    outcomes = entry_signal_outcomes(portfolio, poor.sim_inputs)
    assert set(outcomes["outcome"]) == {"不成立"}
    assert outcomes["detail"].iloc[0] != ""


def test_summarize_trades():
    """決済の理由ごとの集計と、全体（決済済み）の行をテスト"""
    trades = pd.DataFrame(
        {
            "status": ["closed", "closed", "closed", "open"],
            "exit_reason": [EXIT_SL, EXIT_TP, EXIT_SL, EXIT_OPEN],
            "pnl": [-1.0, 2.0, -1.0, 0.5],
            "return": [-0.04, 0.08, -0.04, 0.02],
            "r_multiple": [-1.0, 2.0, -1.0, 0.5],
            "mfe_r": [0.5, 2.0, 0.1, 0.6],
            "mae_r": [-1.0, -0.2, -1.0, -0.1],
            "tp_reached": [False, True, False, False],
            "holding_days": [3, 10, 2, 5],
        }
    )
    table = summarize_trades(trades)
    assert table.loc[EXIT_SL, "count"] == 2
    assert table.loc[EXIT_SL, "share"] == pytest.approx(2 / 3)
    overall = "全体（決済済み）"
    assert table.loc[overall, "count"] == 3
    assert table.loc[overall, "win_rate"] == pytest.approx(1 / 3)
    assert table.loc[overall, "avg_r"] == pytest.approx(0.0)
    assert table.loc[overall, "tp_reached_ratio"] == pytest.approx(1 / 3)
    assert summarize_trades(pd.DataFrame()).empty


def test_breakeven_win_rate():
    assert breakeven_win_rate(2, 4) == pytest.approx(1 / 3)
    assert np.isnan(breakeven_win_rate(2, None))


# --- tools/strategy01_inspect.py ---


def test_select_params_requires_single_candidates():
    """グリッドに候補が2つ以上あればエラーにし、1つに絞れば、その組を返すことをテスト"""
    config = s01m.load_config(DEFAULT_CONFIG)
    with pytest.raises(ConfigError, match="short=5,10"):
        s01i.select_params(config, use_portfolio=False)
    assert s01i.select_params(config, use_portfolio=True) == config.portfolio

    narrowed = s01m.load_config(
        DEFAULT_CONFIG, ["short=10", "long=50", "tp_mult=3", "market_filter=true"]
    )
    params = s01i.select_params(narrowed, use_portfolio=False)
    assert (params.short, params.long, params.tp_mult, params.market_filter) == (10, 50, 3, True)


def test_resolve_config_source_from_run(tmp_path):
    """--run では、その実行の設定ファイルのコピーと --set を引き継ぎ、この実行の --set を後ろに足すことをテスト"""
    run_dir = tmp_path / "runs" / "20261213-150000_strategy01_multi"
    run_dir.mkdir(parents=True)
    (run_dir / "config.toml").write_text('universe = "large5"\n', encoding="utf-8")
    (run_dir / "run.json").write_text(
        json.dumps({"overrides": ["trailing=true,false"]}), encoding="utf-8"
    )
    path, overrides = s01i.resolve_config_source(
        None, run_dir.name, ["trailing=true"], str(tmp_path / "runs")
    )
    assert path == str(run_dir / "config.toml")
    assert overrides == ["trailing=true,false", "trailing=true"]

    with pytest.raises(ConfigError, match="見つかりません"):
        s01i.resolve_config_source(None, "nothing", [], str(tmp_path / "runs"))
    assert s01i.resolve_config_source(None, None, ["a=1"], "runs") == (s01m.DEFAULT_CONFIG, ["a=1"])


def test_main_writes_outputs(tmp_path, monkeypatch, capsys):
    """合成データで最後まで実行でき、明細・集計・チャートが実行のフォルダに出ることをテスト"""
    monkeypatch.setattr(s01i, "load_universe", _fake_load_universe)
    universe_path = lambda name: str(REPO_ROOT / "universes" / f"{name}.csv")  # noqa: E731
    monkeypatch.setattr(s01m, "universe_path", universe_path)
    monkeypatch.setattr(s01i, "universe_path", universe_path)
    monkeypatch.chdir(tmp_path)
    s01i.main(
        [
            "--ticker", "7203.T",
            "--config", DEFAULT_CONFIG,
            "--set", "data_start=2015-01-01",
            "--set", "eval_start=2016-01-04",
            "--set", "atr_lower=0.5",
            "--set", "atr_upper=20",
            "--portfolio",
            "--set", "portfolio.market_filter=true",
            "--set", "portfolio.trailing=true",
        ]
    )  # fmt: skip
    (run_dir,) = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    for name in [
        "inspect_trades.csv", "inspect_by_reason.csv", "inspect_signals.csv",
        "inspect_daily.csv", "inspect_chart.html", "run.json",
    ]:  # fmt: skip
        assert (run_dir / name).is_file(), name
    trades = pd.read_csv(run_dir / "inspect_trades.csv")
    assert len(trades) > 0
    assert trades["rule_ok"].all()
    assert "sig_mkt_short_ma" in trades.columns  # 地合いフィルタの値もシグナルの日の値に入る

    data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert data["status"] == "completed"
    assert data["ticker"] == "7203.T"
    assert data["command"].endswith("--ticker 7203.T --portfolio")
    assert data["results"]["rule_mismatches"] == 0
    index = pd.read_csv(tmp_path / "runs" / INDEX_NAME)
    assert list(index["script"]) == [s01i.SCRIPT_NAME]

    out = capsys.readouterr().out
    assert "決済の理由ごとの集計" in out
    assert "売買のルールの検算と一致しました" in out
