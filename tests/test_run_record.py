"""
バックテストの実行記録（lib/run_record.py、#9）と、Runs シートへの追記、
tools/strategy01_multi.py への組み込みのテスト。
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lib.data_saver as ds
from lib import report, run_record
from lib.run_record import (
    INDEX_NAME,
    JST,
    append_index,
    count_trials,
    git_info,
    runner_info,
    start_run,
    to_jsonable,
)
from tools import strategy01_multi as s01m

from .test_run_config import DEFAULT_CONFIG, _fake_load_universe, _use_repo_universes


@pytest.fixture
def fixed_clock(monkeypatch):
    """実行 ID と時刻が決まるように、現在時刻を固定する（呼ぶたびに1秒進む）。"""
    times = iter(datetime(2026, 12, 5, 9, 30, s, tzinfo=JST) for s in range(60))
    monkeypatch.setattr(run_record, "_now", lambda: next(times))


@pytest.fixture
def config_file(tmp_path) -> str:
    path = tmp_path / "my.toml"
    path.write_text('universe = "large5"\n', encoding="utf-8")
    return str(path)


def test_start_run_creates_folder_and_record(tmp_path, config_file, fixed_clock):
    """
    実行のフォルダに設定ファイルのコピーと run.json ができ、
    run.json に commit・--set・再現用のコマンド・設定が残ることをテスト
    """
    runs_dir = str(tmp_path / "runs")
    record = start_run(
        "demo", config_file, ["short=5,10", "note=a b"], config={"x": 1}, note="メモ", runs_dir=runs_dir
    )

    assert record.run_id == "20261205-093000_demo"
    run_dir = Path(record.run_dir)
    assert (run_dir / "config.toml").read_text(encoding="utf-8") == 'universe = "large5"\n'
    data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert data["status"] == "running"
    assert data["started_at"] == "2026-12-05T09:30:00+09:00"
    assert data["overrides"] == ["short=5,10", "note=a b"]
    assert data["note"] == "メモ"
    assert data["config"] == {"x": 1}
    assert data["command"] == (
        f"python -m tools.demo --config {runs_dir}/20261205-093000_demo/config.toml "
        "--set short=5,10 --set 'note=a b'"
    )
    assert data["commit"]  # git がなければ "unknown"
    assert record.path("a.csv") == str(run_dir / "a.csv")


def test_start_run_adds_suffix_for_same_second(tmp_path, config_file, monkeypatch):
    """同じ秒に2回実行しても、別のフォルダになることをテスト"""
    monkeypatch.setattr(run_record, "_now", lambda: datetime(2026, 12, 5, 9, 30, 0, tzinfo=JST))
    runs_dir = str(tmp_path / "runs")
    first = start_run("demo", config_file, [], config={}, runs_dir=runs_dir)
    second = start_run("demo", config_file, [], config={}, runs_dir=runs_dir)
    assert (first.run_id, second.run_id) == ("20261205-093000_demo", "20261205-093000_demo-2")


def test_finish_writes_record_and_counts_trials_per_script(tmp_path, config_file, fixed_clock):
    """
    finish() で run.json に状態と指標が残り、index.csv に1行ずつ追記され、
    試行回数の累計が同じスクリプトごとに数えられることをテスト（失敗した実行も数える）
    """
    runs_dir = str(tmp_path / "runs")

    def run(script: str, n: int, status):
        record = start_run(script, config_file, [], config={}, runs_dir=runs_dir)
        record.update(num_combinations=n)
        return record, record.finish(status, results={"cagr": np.float64(0.1)}, summary={"universe": "large5"})

    record, row = run("demo", 16, "completed")
    assert row["cumulative_trials"] == 16
    assert row["universe"] == "large5"
    data = json.loads(Path(record.path("run.json")).read_text(encoding="utf-8"))
    assert data["status"] == "completed"
    assert data["results"] == {"cagr": 0.1}
    assert data["finished_at"] == "2026-12-05T09:30:01+09:00"

    assert run("demo", 4, "failed")[1]["cumulative_trials"] == 20
    assert run("other", 3, "completed")[1]["cumulative_trials"] == 3
    assert run("demo", 2, "completed")[1]["cumulative_trials"] == 22

    index = pd.read_csv(Path(runs_dir) / INDEX_NAME)
    assert list(index["script"]) == ["demo", "demo", "other", "demo"]
    assert list(index["status"]) == ["completed", "failed", "completed", "completed"]
    assert list(index["cumulative_trials"]) == [16, 20, 3, 22]


def test_finish_uses_larger_of_index_and_other_trials(tmp_path, config_file, fixed_clock):
    """
    外から渡した試行回数（Runs シートの合計など）と index.csv の合計の大きい方に、
    この実行の組み合わせの数を足して累計にすることをテスト（#75。Actions では index.csv が毎回空のため）
    """
    runs_dir = str(tmp_path / "runs")

    def run(n: int, other: int) -> int:
        record = start_run("demo", config_file, [], config={}, runs_dir=runs_dir)
        record.update(num_combinations=n)
        return record.finish("completed", other_trials=other)["cumulative_trials"]

    assert run(4, 0) == 4  # index.csv だけ
    assert run(4, 30) == 34  # シートの方が多い（Actions の実行が入っている）
    assert run(4, 2) == 12  # index.csv の方が多い（シートに出さなかった実行がある）


def test_count_trials_counts_same_script():
    """同じスクリプトの組み合わせの数だけを合計し、数値でない値・列のない表は 0 として数えることをテスト"""
    table = pd.DataFrame(
        {"script": ["demo", "other", "demo", "demo"], "num_combinations": [16, 3, "", "4"]}
    )
    assert count_trials(table, "demo") == 20
    assert count_trials(pd.DataFrame(), "demo") == 0


def test_runner_info(monkeypatch):
    """GitHub Actions では actions と実行の URL、それ以外では local を返すことをテスト"""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert runner_info() == ("local", None)

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/data")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    assert runner_info() == ("actions", "https://github.com/owner/data/actions/runs/123")


def test_start_run_records_runner(tmp_path, config_file, monkeypatch):
    """実行した場所と Actions の URL が run.json と一覧の行に残ることをテスト"""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/data")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    record = start_run("demo", config_file, [], config={}, runs_dir=str(tmp_path / "runs"))
    assert record.data["runner"] == "actions"
    row = record.finish("completed")
    assert row["runner"] == "actions"
    assert row["ci_run_url"].endswith("/owner/data/actions/runs/123")


def test_append_index_adds_new_columns(tmp_path):
    """前の行にない列は右に足され、前の行は空欄になることをテスト"""
    append_index(str(tmp_path), {"run_id": "a", "x": 1})
    append_index(str(tmp_path), {"run_id": "b", "y": 2})
    index = pd.read_csv(tmp_path / INDEX_NAME)
    assert list(index.columns) == ["run_id", "x", "y"]
    assert index["x"].isna().tolist() == [False, True]
    assert index["y"].isna().tolist() == [True, False]


def test_git_info_unknown_without_git(monkeypatch):
    """git が使えないときは、止まらずに unknown を返すことをテスト"""

    def fail(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", fail)
    assert git_info() == ("unknown", None)


def test_to_jsonable_converts_numpy_nan_and_dates():
    """numpy の数値・NaN・inf・日時が JSON に書ける値になることをテスト"""
    value = {
        "a": np.float64(1.5),
        "b": np.int64(3),
        "c": float("nan"),
        "d": [np.inf, np.bool_(True)],
        "e": pd.Timestamp("2026-01-02"),
    }
    assert to_jsonable(value) == {"a": 1.5, "b": 3, "c": None, "d": [None, True], "e": "2026-01-02T00:00:00"}
    json.dumps(to_jsonable(value), allow_nan=False)


class _FakeWorksheet:
    """gspread の Worksheet の、追記で使うメソッドだけを真似る。"""

    def __init__(self, rows: list[list] | None = None, cols: int = 3):
        self.rows = rows or []
        self.col_count = cols

    def row_values(self, i: int) -> list:
        return list(self.rows[i - 1]) if len(self.rows) >= i else []

    def update(self, values, range_name):
        row, col = ds.gspread.utils.a1_to_rowcol(range_name)
        assert row == 1
        while len(self.rows) < 1:
            self.rows.append([])
        header = self.rows[0]
        header.extend([""] * (col - 1 + len(values[0]) - len(header)))
        header[col - 1 : col - 1 + len(values[0])] = values[0]

    def add_cols(self, n: int):
        self.col_count += n

    def append_row(self, values, value_input_option=None):
        assert len(values) <= self.col_count
        self.rows.append(list(values))

    def get_all_records(self):
        header = self.rows[0]
        return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in self.rows[1:]]


class _FakeSpreadsheet:
    def __init__(self):
        self.sheets: dict[str, _FakeWorksheet] = {}

    def worksheet(self, name):
        if name not in self.sheets:
            raise ds.gspread.exceptions.WorksheetNotFound(name)
        return self.sheets[name]

    def add_worksheet(self, title, rows, cols):
        self.sheets[title] = _FakeWorksheet(cols=cols)
        return self.sheets[title]


def test_append_row_to_sheet_creates_header_and_adds_columns(monkeypatch):
    """
    シートがなければ見出しを作って追記し、見出しにない列は右に足して追記することをテスト。
    NaN・inf・None は空欄、numpy の数値は Python の数値になる
    """
    book = _FakeSpreadsheet()
    monkeypatch.setattr(ds, "_spreadsheet", book)
    monkeypatch.setattr(ds, "_initialize", lambda: None)

    report.append_row_to_sheet({"run_id": "a", "cagr": np.float64(0.1), "pf": np.inf}, "Runs")
    report.append_row_to_sheet({"run_id": "b", "note": "x", "cagr": None}, "Runs")

    assert book.sheets["Runs"].rows == [
        ["run_id", "cagr", "pf", "note"],
        ["a", 0.1, ""],
        ["b", "", "", "x"],
    ]
    assert book.sheets["Runs"].col_count == 4


def test_read_sheet_table(monkeypatch):
    """Runs シートを表で読めること、シートがなければ空の表になることをテスト"""
    book = _FakeSpreadsheet()
    monkeypatch.setattr(ds, "_spreadsheet", book)
    monkeypatch.setattr(ds, "_initialize", lambda: None)
    assert report.read_sheet_table("Runs").empty

    report.append_row_to_sheet({"script": "demo", "num_combinations": 16}, "Runs")
    report.append_row_to_sheet({"script": "demo", "num_combinations": 4, "note": "x"}, "Runs")
    table = report.read_sheet_table("Runs")
    assert list(table.columns) == ["script", "num_combinations", "note"]
    assert count_trials(table, "demo") == 20


def _run_main(tmp_path, monkeypatch, *extra: str):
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
            "tp_mult=4",
            *extra,
        ]
    )


def test_main_records_run(tmp_path, monkeypatch):
    """
    strategy01_multi の実行で、実行のフォルダに CSV と記録が残り、一覧に設定の要約と主な指標が入ることをテスト
    """
    _run_main(tmp_path, monkeypatch, "--set", "sl_mult=3", "--note", "SL を広げる")

    (run_dir,) = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    for name in ["multi_summary.csv", "multi_by_params.csv", "multi_benchmark.csv", "config.toml", "run.json"]:
        assert (run_dir / name).is_file(), name
    by_params = pd.read_csv(run_dir / "multi_by_params.csv")
    assert (by_params["run_id"] == run_dir.name).all()

    data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert data["status"] == "completed"
    assert data["note"] == "SL を広げる"
    assert data["num_combinations"] == 4  # long 2 × market_filter 2
    assert data["num_tickers"] == 5
    assert data["num_backtests"] == 20
    assert data["data_last_min"] <= data["data_last_max"]
    assert data["config"]["grid"]["sl_mult"] == [3]
    assert "--set sl_mult=3" in data["command"]
    assert set(data["results"]) >= {"best_params", "best_sharpe_median", "portfolio_cagr", "bh_index_cagr"}

    index = pd.read_csv(tmp_path / "runs" / INDEX_NAME)
    assert len(index) == 1
    row = index.iloc[0]
    assert row["status"] == "completed"
    assert row["cumulative_trials"] == 4
    # 候補が2つ以上のパラメータと、既定値から変えた固定のパラメータだけを要約に入れる
    assert row["params"] == "long=20,50 market_filter=False,True sl_mult=3"
    assert row["universe"] == "large5"


def test_main_records_failed_run(tmp_path, monkeypatch):
    """設定の検証を通った後に失敗した実行は、failed で記録され、試行回数に数えられることをテスト"""

    def broken(*args, **kwargs):
        raise RuntimeError("データが壊れている")

    monkeypatch.setattr(s01m, "run_backtests", broken)
    with pytest.raises(RuntimeError):
        _run_main(tmp_path, monkeypatch)

    index = pd.read_csv(tmp_path / "runs" / INDEX_NAME)
    assert list(index["status"]) == ["failed"]
    assert list(index["cumulative_trials"]) == [4]


def test_main_counts_trials_from_runs_sheet(tmp_path, monkeypatch):
    """
    シートに出す設定なら、Runs シートの試行回数も数えて累計にすること（#75）と、
    シートを読めなくても実行は止まらず index.csv だけで数えることをテスト
    """
    monkeypatch.setattr(s01m.report, "sheet_is_configured", lambda: True)
    monkeypatch.setattr(s01m.report, "save_table_to_sheet", lambda *a, **k: None)
    monkeypatch.setattr(s01m.report, "save_trades_to_sheet", lambda *a, **k: None)
    appended: list[dict] = []
    monkeypatch.setattr(s01m.report, "append_row_to_sheet", lambda row, name: appended.append(row))
    sheet = pd.DataFrame({"script": [s01m.SCRIPT_NAME, "other"], "num_combinations": [30, 100]})
    monkeypatch.setattr(s01m.report, "read_sheet_table", lambda name: sheet)

    _run_main(tmp_path, monkeypatch, "--set", "save_to_sheet=true")
    assert appended[-1]["cumulative_trials"] == 34

    def broken(name):
        raise RuntimeError("API error")

    monkeypatch.setattr(s01m.report, "read_sheet_table", broken)
    _run_main(tmp_path, monkeypatch, "--set", "save_to_sheet=true")
    assert appended[-1]["cumulative_trials"] == 8  # index.csv の 4 + 4


def test_main_does_not_record_config_errors_or_dry_run(tmp_path, monkeypatch):
    """設定の誤りで止まった実行と --dry-run は、記録しないことをテスト"""
    _use_repo_universes(monkeypatch)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(s01m.ConfigError):
        s01m.main(["--config", DEFAULT_CONFIG, "--set", "short=50"])
    s01m.main(["--config", DEFAULT_CONFIG, "--dry-run"])
    assert not (tmp_path / "runs").exists()
