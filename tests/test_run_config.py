"""
実行の設定（TOML）の読み込み・上書き・検証（lib/run_config.py）と、
tools/strategy01_multi.py の設定ファイル対応のテスト（#74）。
"""

import dataclasses
import os
import zlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from lib.run_config import (
    ConfigError,
    apply_overrides,
    build_dataclass,
    build_grid,
    check_type,
    parse_overrides,
    varied_keys,
)
from lib.strategies.exits import AtrStopLoss, AtrTakeProfit
from lib.strategies.indicators import ATRIndicator, ExternalIndicator
from lib.strategies.signals import ATRConditionSignal, ColumnAboveSignal
from tools import strategy01_multi as s01m

from .helpers import create_random_walk_df

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = str(REPO_ROOT / s01m.DEFAULT_CONFIG)


@dataclass(frozen=True)
class _Params:
    short: int = 5
    ratio: float = 0.5
    flag: bool = False
    name: str = "a"


@dataclass(frozen=True)
class _Inner:
    days: int = 10


@dataclass(frozen=True)
class _Outer:
    label: str = "x"
    end: str | None = None
    inner: _Inner = dataclasses.field(default_factory=_Inner)


def _write(tmp_path: Path, text: str) -> str:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


# --- lib/run_config.py ---


def test_parse_overrides_converts_values_by_appearance():
    """
    --set の値が、見た目で bool / int / float / str に変換され、カンマでリストになることをテスト。
    日付は文字列のまま
    """
    result = parse_overrides(
        [
            "short=5,10",
            "flag=true",
            "ratio=0.25",
            "name=large5",
            "start=2016-06-25",
            "one=5,",
            "cash=10_000_000",
            "trail=TRUE,false",
        ]
    )
    assert result == {
        "short": [5, 10],
        "flag": True,
        "ratio": 0.25,
        "name": "large5",
        "start": "2016-06-25",
        "one": [5],
        "cash": 10_000_000,
        "trail": [True, False],
    }


@pytest.mark.parametrize("item", ["short", "=5", " =5"])
def test_parse_overrides_rejects_malformed_items(item):
    """key=値 の形でない指定はエラーになることをテスト"""
    with pytest.raises(ConfigError):
        parse_overrides([item])


def test_apply_overrides_routes_keys_without_changing_input():
    """
    ドット付きはそのセクション、最上位のキーは最上位、それ以外は既定のセクションに入ることと、
    元の dict が変わらないことをテスト
    """
    data = {"universe": "a", "params": {"short": [5, 10]}, "market": {"short": 50}}
    result = apply_overrides(
        data,
        {"universe": "b", "short": 7, "market.short": 60, "portfolio.long": 30},
        top_level_keys=["universe"],
        default_section="params",
    )
    assert result == {
        "universe": "b",
        "params": {"short": 7},
        "market": {"short": 60},
        "portfolio": {"long": 30},
    }
    assert data == {"universe": "a", "params": {"short": [5, 10]}, "market": {"short": 50}}


@pytest.mark.parametrize("key", ["a.b.c", "market.", ".short"])
def test_apply_overrides_rejects_bad_dotted_keys(key):
    """ドットの位置がおかしいキーはエラーになることをテスト"""
    with pytest.raises(ConfigError):
        apply_overrides({}, {key: 1}, [], "params")


def test_apply_overrides_rejects_key_under_non_section():
    """セクションではない値の下のキーはエラーになることをテスト"""
    with pytest.raises(ConfigError, match="セクションではない"):
        apply_overrides({"universe": "a"}, {"universe.x": 1}, ["universe"], "params")


@pytest.mark.parametrize(
    ("value", "tp", "expected"),
    [(4, float, 4), (0.5, float, 0.5), (3, int, 3), (True, bool, True), ("a", str, "a"), (None, str | None, None)],
)
def test_check_type_accepts_matching_values(value, tp, expected):
    """型に合う値はそのまま返ることをテスト（float には int も渡せる）"""
    result = check_type(value, tp, "key")
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("value", "tp"),
    [(True, int), (True, float), ("5", int), (1, bool), (5, str), (None, int), (1.5, int)],
)
def test_check_type_rejects_mismatched_values(value, tp):
    """型に合わない値はエラーになることをテスト（bool は数値として扱わない）"""
    with pytest.raises(ConfigError, match="key"):
        check_type(value, tp, "key")


def test_build_dataclass_fills_defaults_and_nested_sections():
    """省略したキーは既定値になり、入れ子の dataclass もセクションから詰められることをテスト"""
    result = build_dataclass(_Outer, {"end": "2020-01-01", "inner": {"days": 3}}, "")
    assert result == _Outer(label="x", end="2020-01-01", inner=_Inner(days=3))


def test_build_dataclass_suggests_close_key():
    """知らないキーは、近い名前の候補を添えてエラーになることをテスト"""
    with pytest.raises(ConfigError, match="lable.*label の打ち間違い"):
        build_dataclass(_Outer, {"lable": "y"}, "")


def test_build_dataclass_rejects_scalar_for_section():
    """セクションの位置に値1つを書くとエラーになることをテスト"""
    with pytest.raises(ConfigError, match="inner"):
        build_dataclass(_Outer, {"inner": 3}, "")


def test_build_grid_treats_scalar_as_fixed_and_list_as_grid():
    """
    値1つは候補1つ、リストはそのまま候補、省略は既定値になり、
    キーの順は dataclass のフィールドの順になることをテスト
    """
    grid = build_grid(_Params, {"flag": [True, False], "short": 7}, "params")
    assert grid == {"short": [7], "ratio": [0.5], "flag": [True, False], "name": ["a"]}
    assert list(grid) == ["short", "ratio", "flag", "name"]
    assert varied_keys(grid) == ["flag"]


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"shrot": 5}, "short の打ち間違い"),
        ({"short": [5, "10"]}, "params.short"),
        ({"short": []}, "空"),
        ({"short": [5, 5]}, "重複"),
    ],
)
def test_build_grid_rejects_bad_values(data, match):
    """知らないキー・型の違う値・空のリスト・重複した候補はエラーになることをテスト"""
    with pytest.raises(ConfigError, match=match):
        build_grid(_Params, data, "params")


# --- tools/strategy01_multi.py ---


def test_default_config_matches_previous_constants():
    """
    default.toml の内容が、設定ファイル化する前の定数（strategy01 と同じ値）と一致することをテスト。
    既定の実行結果を変えないため
    """
    config = s01m.load_config(DEFAULT_CONFIG)
    assert config.settings == s01m.Settings(
        universe="jpx_stratified_100",
        data_start="2010-01-01",
        eval_start="2016-06-25",
        eval_end=None,
        init_cash=10_000_000,
        fees=0.0,
        slippage=0.001,
        save_to_sheet=True,
        market=s01m.MarketSettings(short=50, long=200, data_from="2015-01-06"),
    )
    assert config.grid == {
        "short": [5, 10],
        "long": [20, 50],
        "tp_mult": [3, 4],
        "market_filter": [False, True],
        "sl_mult": [2],
        "risk_per_trade": [0.02],
        "trailing": [False],
        "use_tp": [True],
        "atr_period": [15],
        "atr_lower": [1.5],
        "atr_upper": [5],
    }
    assert config.num_combinations == 16
    assert config.portfolio == s01m.Strategy01Params(short=5, long=20, tp_mult=4, market_filter=False)
    assert config.compare == [
        ("strategy + 地合いフィルタ", dataclasses.replace(config.portfolio, market_filter=True))
    ]


def test_default_params_match_strategy01():
    """dataclass の既定値が strategy01 の戦略（tools/strategy01.py）と同じことをテスト"""
    assert s01m.Strategy01Params() == s01m.Strategy01Params(
        short=5,
        long=20,
        tp_mult=4,
        market_filter=False,
        sl_mult=2,
        risk_per_trade=0.02,
        trailing=False,
        use_tp=True,
        atr_period=15,
        atr_lower=1.5,
        atr_upper=5,
    )


def test_load_config_applies_overrides():
    """--set が、最上位・パラメータ・ドット付きのセクションに反映されることをテスト"""
    config = s01m.load_config(
        DEFAULT_CONFIG,
        [
            "universe=large5",
            "eval_end=2024-12-31",
            "trailing=true,false",
            "use_tp=false",
            "market.short=60",
            "portfolio.trailing=true",
        ],
    )
    assert config.settings.universe == "large5"
    assert config.settings.eval_end == "2024-12-31"
    assert config.settings.market.short == 60
    assert config.grid["trailing"] == [True, False]
    assert config.grid["use_tp"] == [False]
    assert config.num_combinations == 32
    assert config.portfolio.trailing is True
    # 比較の組は portfolio からの差分なので、portfolio の上書きも引き継ぐ
    assert config.compare[0][1].trailing is True


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["sl_mutl=3"], "sl_mult の打ち間違い"),
        (["universen=large5"], "params"),
        (["short=5,30", "long=20"], r"short（30）は long（20）より小さく"),
        (["risk_per_trade=1.5"], "risk_per_trade"),
        (["atr_lower=5", "atr_upper=5"], "atr_lower"),
        (["eval_start=2009-01-01"], "eval_start は data_start 以降"),
        (["eval_end=2016-01-01"], "eval_end は eval_start より後"),
        (["eval_start=2016/06/25"], "YYYY-MM-DD"),
        (["universe=no_such_universe"], "no_such_universe"),
        (["market.short=200"], "market.short"),
        (["portfolio.short=30"], "portfolio"),
        (["short=five"], "params.short"),
    ],
)
def test_load_config_rejects_bad_overrides(overrides, match):
    """打ち間違い・範囲の外の値・矛盾する組み合わせが、データを読む前にエラーになることをテスト"""
    with pytest.raises(ConfigError, match=match):
        s01m.load_config(DEFAULT_CONFIG, overrides)


def test_load_config_requires_label_for_compare(tmp_path):
    """portfolio.compare に label がないとエラーになることをテスト"""
    path = _write(tmp_path, "[[portfolio.compare]]\nmarket_filter = true\n")
    with pytest.raises(ConfigError, match="label"):
        s01m.load_config(path)


def test_load_config_rejects_unknown_top_level_section(tmp_path):
    """知らないセクションはエラーになることをテスト"""
    path = _write(tmp_path, "[parms]\nshort = 5\n")
    with pytest.raises(ConfigError, match="params の打ち間違い"):
        s01m.load_config(path)


def test_load_config_rejects_missing_file(tmp_path):
    """設定ファイルがないとエラーになることをテスト"""
    with pytest.raises(ConfigError, match="見つかりません"):
        s01m.load_config(str(tmp_path / "none.toml"))


def test_build_strategy_passes_params_to_components():
    """各パラメータが、対応する部品に渡ることをテスト"""
    params = s01m.Strategy01Params(
        sl_mult=3, risk_per_trade=0.01, trailing=True, tp_mult=5, atr_period=10, atr_lower=1, atr_upper=4
    )
    bt = s01m.build_strategy(params, s01m.Settings(init_cash=5_000_000, fees=0.001, slippage=0.002))

    assert isinstance(bt.sl, AtrStopLoss)
    assert bt.sl.percent == 3
    assert bt.sl.is_trailing is True
    assert isinstance(bt.tp, AtrTakeProfit)
    assert bt.tp.percent == 5
    assert bt.position_sizer.params["risk_per_trade"] == 0.01
    atr = [i for i in bt.indicators if isinstance(i, ATRIndicator)]
    assert [i.period for i in atr] == [10]
    cond = [s for s in bt.entries if isinstance(s, ATRConditionSignal)]
    assert [(s.lower, s.upper) for s in cond] == [(1, 4)]
    assert (bt.init_cash, bt.fees, bt.slippage) == (5_000_000, 0.001, 0.002)
    # 地合いフィルタなしなら、参照元の indicator もシグナルも足さない
    assert not any(isinstance(i, ExternalIndicator) for i in bt.indicators)
    assert not any(isinstance(s, ColumnAboveSignal) for s in bt.entries)


def test_build_strategy_without_take_profit_and_with_market_filter():
    """use_tp=False で利確なし、market_filter=True で地合いフィルタが入ることをテスト"""
    market_df = create_random_walk_df(days=300, seed=1)
    params = s01m.Strategy01Params(use_tp=False, market_filter=True)
    bt = s01m.build_strategy(params, s01m.Settings(), market_df)

    assert bt.tp is None
    assert isinstance(bt.sl, AtrStopLoss) and bt.sl.is_trailing is False
    assert any(isinstance(i, ExternalIndicator) for i in bt.indicators)
    assert any(isinstance(s, ColumnAboveSignal) for s in bt.entries)

    with pytest.raises(ValueError, match="market_df"):
        s01m.build_strategy(params, s01m.Settings())


def _fake_load_universe(tickers, start=None, end=None, source=None, data_from=None, **kwargs):
    """銘柄ごとに固定のシードで、合成の株価データを返す（yfinance に問い合わせない）。"""
    data = {}
    for ticker in tickers:
        df = create_random_walk_df(
            days=2000, seed=zlib.crc32(ticker.encode()) % 1000, start_date="2015-01-01"
        )
        first = (data_from or {}).get(ticker, start)
        data[ticker] = df if first is None else df[df.index >= pd.Timestamp(first)]
    return data


def _use_repo_universes(monkeypatch):
    """カレントディレクトリによらず、リポジトリの universes/ を読むようにする。"""
    monkeypatch.setattr(
        s01m, "universe_path", lambda name: str(REPO_ROOT / "universes" / f"{name}.csv")
    )


def test_main_dry_run_does_not_load_data(monkeypatch, capsys):
    """--dry-run では、設定と組み合わせの数を表示するだけで、データを読まないことをテスト"""

    def fail(*args, **kwargs):
        raise AssertionError("dry-run でデータを読んではいけない")

    monkeypatch.setattr(s01m, "load_universe", fail)
    s01m.main(["--config", DEFAULT_CONFIG, "--set", "trailing=true,false", "--dry-run"])
    out = capsys.readouterr().out
    assert "組み合わせの数: 32" in out
    assert "*trailing: [True, False]" in out


def test_main_runs_end_to_end_with_overrides(monkeypatch, tmp_path):
    """
    合成データで、上書きした設定（トレーリング・利確なし・リスク割合）が最後まで実行でき、
    CSV に全てのパラメータの列が残ることをテスト
    """
    monkeypatch.setattr(s01m, "load_universe", _fake_load_universe)
    _use_repo_universes(monkeypatch)
    monkeypatch.chdir(tmp_path)

    s01m.main(
        [
            "--config",
            DEFAULT_CONFIG,
            "--set",
            "universe=large5",
            "--set",
            "data_start=2015-01-01",
            "--set",
            "eval_start=2016-01-04",
            "--set",
            "save_to_sheet=false",
            "--set",
            "short=5",
            "--set",
            "long=20",
            "--set",
            "tp_mult=4",
            "--set",
            "trailing=true,false",
            "--set",
            "use_tp=false",
            "--set",
            "risk_per_trade=0.01",
        ]
    )

    # 結果の CSV は実行のフォルダ（runs/<実行 ID>/）に出る（#9）
    (run_dir,) = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    by_params = pd.read_csv(run_dir / "multi_by_params.csv")
    assert len(by_params) == 4  # trailing 2 × market_filter 2
    for key in s01m.Strategy01Params.__dataclass_fields__:
        assert key in by_params.columns
    assert set(by_params["trailing"]) == {True, False}
    assert (by_params["use_tp"] == False).all()  # noqa: E712
    assert (by_params["risk_per_trade"] == 0.01).all()
    assert not os.path.isfile("multi_by_params.csv")
    benchmark = pd.read_csv(run_dir / "multi_benchmark.csv", index_col=0)
    assert "strategy + 地合いフィルタ" in benchmark.columns
