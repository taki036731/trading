"""
設定の ON / OFF の効果の集計（lib/effects.py）のテスト。
"""

import io
import itertools

import numpy as np
import pandas as pd
import pytest

from lib import effects


def _summary() -> pd.DataFrame:
    """
    銘柄 3 × short 2 × market_filter 2 × trailing 2 の、独立モードの結果に似た表を作ります。

    銘柄ごとの水準（base）は大きく違い、market_filter を ON にすると cagr が 0.01 上がり、
    max_drawdown が 0.05 浅くなり、num_trades が 3 減ります。trailing は ON で cagr が 0.002 下がります。
    """
    rows = []
    bases = {"A.T": 0.10, "B.T": -0.05, "C.T": 0.30}
    for (ticker, base), short, mf, tr in itertools.product(
        bases.items(), [5, 10], [False, True], [False, True]
    ):
        rows.append(
            {
                "run_id": "r1",
                "universe": "u",
                "ticker": ticker,
                "short": short,
                "market_filter": mf,
                "trailing": tr,
                "use_tp": True,
                "cagr": base + short * 0.001 + (0.01 if mf else 0.0) - (0.002 if tr else 0.0),
                "max_drawdown": -0.3 + (0.05 if mf else 0.0),
                "num_trades": 20 - (3 if mf else 0),
                "win_rate": 0.5,
                "profit_factor": 1.2,
                "sector": "s",
            }
        )
    return pd.DataFrame(rows)


METRICS = ["cagr", "max_drawdown", "num_trades", "win_rate", "profit_factor"]


def test_detect_factors_and_metrics():
    """True と False の両方がある列だけを設定に、結果の列を評価値にする。"""
    df = _summary()
    assert effects.detect_factors(df) == ["market_filter", "trailing"]  # use_tp は True だけ
    assert effects.detect_metrics(df) == METRICS


def test_key_columns_excludes_factor_and_results():
    """組を作る列は、比べる設定・結果の列・評価値以外の全ての列（他の設定を含む）。"""
    keys = effects.key_columns(_summary(), "market_filter", METRICS)
    assert keys == ["run_id", "universe", "ticker", "short", "trailing", "use_tp", "sector"]
    assert "short" not in effects.key_columns(_summary(), "market_filter", METRICS, exclude=["short"])


def test_paired_differences_cancel_ticker_level():
    """ペアの差は銘柄ごとの水準によらず、設定の効果だけになる。"""
    df = _summary()
    keys = effects.key_columns(df, "market_filter", METRICS)
    pairs = effects.paired_differences(df, "market_filter", METRICS, keys)
    # 銘柄 3 × short 2 × trailing 2 = 12 組 × 評価値 5
    assert len(pairs) == 12 * len(METRICS)
    cagr = pairs[pairs["metric"] == "cagr"]
    np.testing.assert_allclose(cagr["diff"], 0.01)
    np.testing.assert_allclose(cagr["on"] - cagr["off"], cagr["diff"])
    np.testing.assert_allclose(pairs.loc[pairs["metric"] == "num_trades", "diff"], -3)


def test_effect_summary_directions():
    """良い向きの評価値は改善の割合、良し悪しを決めない評価値は NaN にする。"""
    df = _summary()
    pairs = effects.paired_differences(
        df, "market_filter", METRICS, effects.key_columns(df, "market_filter", METRICS)
    )
    summary = effects.effect_summary(pairs, METRICS)
    assert summary.loc["cagr", "improved_ratio"] == 1.0
    # max_drawdown はマイナスの値で、浅くなる（上がる）と改善
    assert summary.loc["max_drawdown", "improved_ratio"] == 1.0
    assert summary.loc["max_drawdown", "median_diff"] == pytest.approx(0.05)
    # 取引回数は良し悪しを決めない
    assert pd.isna(summary.loc["num_trades", "improved_ratio"])
    assert summary.loc["num_trades", "down_ratio"] == 1.0
    # 変わらない評価値は、上がった・下がったのどちらにも数えない
    assert summary.loc["win_rate", "up_ratio"] == 0.0
    assert summary.loc["win_rate", "down_ratio"] == 0.0
    assert summary.loc["win_rate", "pairs"] == 12


def test_inf_and_nan_are_excluded():
    """±inf と NaN の組は差を NaN にして、excluded に数える。"""
    df = _summary()
    df.loc[0, "profit_factor"] = np.inf  # A.T / short 5 / OFF / OFF
    df.loc[1, "win_rate"] = np.nan  # A.T / short 5 / OFF / trailing ON
    pairs = effects.paired_differences(
        df, "market_filter", METRICS, effects.key_columns(df, "market_filter", METRICS)
    )
    summary = effects.effect_summary(pairs, METRICS)
    assert summary.loc["profit_factor", "excluded"] == 1
    assert summary.loc["profit_factor", "pairs"] == 11
    assert summary.loc["win_rate", "excluded"] == 1


def test_duplicate_keys_raise():
    """組に使う列が足りず、同じ条件の行が2行以上あるときは ValueError。"""
    df = _summary()
    keys = effects.key_columns(df, "market_filter", METRICS, exclude=["short"])
    with pytest.raises(ValueError, match="2行以上"):
        effects.paired_differences(df, "market_filter", METRICS, keys)


def test_effect_overview_uses_other_factors_as_keys():
    """設定ごとに、他の設定をそろえた組で集計する。"""
    overview = effects.effect_overview(_summary(), ["market_filter", "trailing"], METRICS)
    assert overview.loc[("market_filter", "cagr"), "median_diff"] == pytest.approx(0.01)
    assert overview.loc[("trailing", "cagr"), "median_diff"] == pytest.approx(-0.002)
    assert overview.loc[("trailing", "cagr"), "worsened_ratio"] == 1.0
    assert overview.loc[("trailing", "cagr"), "pairs"] == 12


def test_load_summary_converts_sheet_booleans():
    """スプレッドシートの TRUE / FALSE（空欄あり）も bool として設定に見つかる。"""
    csv = "ticker,market_filter,flag,cagr\nA.T,TRUE,TRUE,0.1\nA.T,FALSE,,0.2\n"
    df = effects.load_summary(io.StringIO(csv))
    assert df["market_filter"].dtype == bool
    assert effects.detect_factors(df) == ["market_filter"]  # flag は True だけ


def test_raw_values_and_interaction():
    """元の値の縦長の表と、2つの設定の組み合わせの中央値。"""
    df = _summary()
    raw = effects.raw_values(df, "market_filter", ["cagr"])
    assert set(raw["setting"]) == {"ON", "OFF"}
    assert len(raw) == len(df)
    table = effects.interaction_table(df, "market_filter", "trailing", "max_drawdown")
    assert list(table.index) == ["OFF", "ON"]
    assert list(table.columns) == ["OFF", "ON"]
    assert table.loc["ON", "OFF"] == pytest.approx(-0.25)
    assert table.loc["OFF", "ON"] == pytest.approx(-0.3)


def test_format_value():
    """割合は %、差は %pt と符号つき。"""
    assert effects.format_value("cagr", 0.0123) == "1.2%"
    assert effects.format_value("cagr", 0.0123, diff=True) == "+1.2%pt"
    assert effects.format_value("sharpe", -0.1, diff=True) == "-0.100"
    assert effects.format_value("num_trades", 3, diff=True) == "+3"
    assert effects.format_value("sharpe", np.nan) == "-"
