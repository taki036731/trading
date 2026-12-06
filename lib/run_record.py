"""
バックテストの実行記録（#9）。

実行するたびに `runs/<実行 ID>/` を作り、使った設定ファイルのコピーと `run.json`（実行の記録）を置きます。
結果の CSV もこのフォルダに出すと、どの設定・コード・データの時点で出した結果かが後から分かります。
あわせて、1実行1行の一覧を `runs/index.csv` に追記し、同じスクリプトで試した組み合わせの数の累計
（`cumulative_trials`。多重検定の補正に使う試行回数）を数えます。
GitHub Actions のように `runs/` が毎回空になる環境のため、累計は外から渡した試行回数
（スプレッドシートの Runs シートで数えたものなど）と、一覧で数えたものの大きい方にできます（#75）。

`runs/` は Git に入れません（結果に株価由来の値が入り、このリポジトリは public のため）。

使い方:
    record = start_run("strategy01_multi", config_path, overrides, config=..., note=...)
    df.to_csv(record.path("multi_summary.csv"))
    record.update(num_tickers=100)
    row = record.finish("completed", results={...}, summary={...})
"""

import json
import logging
import math
import os
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 実行記録を置くフォルダ（.gitignore 済み）
RUNS_DIR = "runs"
# 1実行1行の一覧
INDEX_NAME = "index.csv"
# 実行の記録
RECORD_NAME = "run.json"
# 使った設定ファイルのコピー
CONFIG_COPY_NAME = "config.toml"
# 実行 ID と時刻は日本時間
JST = ZoneInfo("Asia/Tokyo")

RunStatus = Literal["running", "completed", "failed"]


def git_info(cwd: str | None = None) -> tuple[str, bool | None]:
    """
    git の commit と、未 commit の変更の有無を返します。

    git がない・リポジトリの外などで取れない場合は ("unknown", None) を返します（実行は止めない）。

    Args:
        cwd (str | None): git を実行するフォルダ。None ならカレントディレクトリ。

    Returns:
        tuple[str, bool | None]: commit のハッシュと、未 commit の変更（追跡外のファイルを含む）があるか。
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None
    return commit, bool(status.strip())


def to_jsonable(value: Any) -> Any:
    """
    JSON に書ける値に直します（numpy の数値・pandas の日時を Python の値に、NaN と ±inf を None に）。
    """
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def _now() -> datetime:
    """現在時刻（日本時間）。テストで差し替えられるように関数にしています。"""
    return datetime.now(JST)


class RunRecord:
    """
    1回の実行の記録。`start_run()` で作ります。

    Attributes:
        run_id (str): 実行 ID（`<開始時刻 YYYYmmdd-HHMMSS>_<スクリプト名>`）。
        run_dir (str): 実行のフォルダ。
        runs_dir (str): 実行記録を置くフォルダ（一覧の置き場所）。
        data (dict[str, Any]): run.json に書く内容。
    """

    def __init__(self, run_id: str, run_dir: str, runs_dir: str, data: dict[str, Any]):
        self.run_id = run_id
        self.run_dir = run_dir
        self.runs_dir = runs_dir
        self.data = data

    def path(self, name: str) -> str:
        """実行のフォルダの中のファイルのパスを返します（結果の CSV の出力先などに使う）。"""
        return os.path.join(self.run_dir, name)

    def update(self, **fields: Any) -> None:
        """記録に項目を足します（書き出しは save() / finish() で行う）。"""
        self.data.update(fields)

    def save(self) -> None:
        """run.json を書き出します。"""
        with open(self.path(RECORD_NAME), "w", encoding="utf-8") as f:
            json.dump(to_jsonable(self.data), f, ensure_ascii=False, indent=2)

    def finish(
        self,
        status: RunStatus,
        results: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        other_trials: int = 0,
    ) -> dict[str, Any]:
        """
        実行を終え、run.json を書き出して、一覧（index.csv）に1行追記します。

        Args:
            status (RunStatus): "completed" か "failed"。
            results (Mapping[str, Any] | None): run.json の results に入れる主な指標。
            summary (Mapping[str, Any] | None): 一覧の行に足す項目（設定の要約や主な指標）。
            other_trials (int): 一覧（index.csv）の外で数えた、これまでの試行回数（Runs シートの合計など）。
                一覧で数えた回数とこれの大きい方に、この実行の組み合わせの数を足して累計にする（#75。
                GitHub Actions では index.csv が毎回空のため）。

        Returns:
            dict[str, Any]: 一覧に追記した行（スプレッドシートの Runs シートにも同じ行を書く）。
        """
        finished_at = _now()
        self.update(status=status, finished_at=finished_at.isoformat(timespec="seconds"))
        if results is not None:
            self.update(results=dict(results))
        self.save()

        script = self.data.get("script")
        num_combinations = self.data.get("num_combinations")
        previous = max(previous_trials(self.runs_dir, script), int(other_trials))
        row: dict[str, Any] = {
            "run_id": self.run_id,
            "script": script,
            "status": status,
            "started_at": self.data.get("started_at"),
            "finished_at": self.data["finished_at"],
            "commit": str(self.data.get("commit", ""))[:12],
            "dirty": self.data.get("dirty"),
            "runner": self.data.get("runner"),
            "ci_run_url": self.data.get("ci_run_url"),
            "note": self.data.get("note", ""),
            "num_combinations": num_combinations,
            "cumulative_trials": previous + int(num_combinations or 0),
            **(summary or {}),
        }
        append_index(self.runs_dir, row)
        logger.info(f"実行の記録を {self.run_dir} に保存しました（{status}）。")
        return row


def previous_trials(runs_dir: str, script: Any) -> int:
    """
    一覧（index.csv）から、同じスクリプトでこれまでに試した組み合わせの数の合計を返します。

    失敗した実行も、結果を見ていなくても試行として数えます（数えないと試行回数を少なく見積もるため）。
    """
    index_path = os.path.join(runs_dir, INDEX_NAME)
    if not os.path.isfile(index_path):
        return 0
    return count_trials(pd.read_csv(index_path), script)


def count_trials(index: pd.DataFrame, script: Any) -> int:
    """
    一覧の表（index.csv や Runs シート）から、同じスクリプトで試した組み合わせの数の合計を返します。

    Args:
        index (pd.DataFrame): 一覧の表（`script` 列と `num_combinations` 列を使う）。
        script (Any): スクリプト名。

    Returns:
        int: 組み合わせの数の合計。列がなければ 0。
    """
    if "script" not in index.columns or "num_combinations" not in index.columns:
        return 0
    same = index[index["script"] == script]
    return int(pd.to_numeric(same["num_combinations"], errors="coerce").fillna(0).sum())


def append_index(runs_dir: str, row: Mapping[str, Any]) -> None:
    """
    一覧（index.csv）に1行追記します。前の行にない列は右に足します（前の行は空欄）。
    """
    index_path = os.path.join(runs_dir, INDEX_NAME)
    new = pd.DataFrame([to_jsonable(dict(row))])
    if os.path.isfile(index_path):
        new = pd.concat([pd.read_csv(index_path), new], ignore_index=True)
    new.to_csv(index_path, index=False)


def runner_info() -> tuple[str, str | None]:
    """
    どこで実行したか（`actions` / `local`）と、GitHub Actions なら実行のページの URL を返します（#75）。

    Returns:
        tuple[str, str | None]: (実行した場所, Actions の実行の URL。Actions でなければ None)。
    """
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return "local", None
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    url = f"{server}/{repo}/actions/runs/{run_id}" if repo and run_id else None
    return "actions", url


def _new_run_id(runs_dir: str, script: str, started_at: datetime) -> str:
    """開始時刻とスクリプト名から実行 ID を作ります。同じ秒に2回実行したら、末尾に番号を付けます。"""
    base = f"{started_at:%Y%m%d-%H%M%S}_{script}"
    run_id, n = base, 2
    while os.path.exists(os.path.join(runs_dir, run_id)):
        run_id, n = f"{base}-{n}", n + 1
    return run_id


def start_run(
    script: str,
    config_path: str,
    overrides: Sequence[str],
    config: Mapping[str, Any],
    note: str = "",
    runs_dir: str = RUNS_DIR,
) -> RunRecord:
    """
    実行の記録を始めます。実行のフォルダを作り、設定ファイルをコピーして、run.json を書き出します。

    Args:
        script (str): スクリプト名（`python -m tools.<script>` で実行できる名前）。
        config_path (str): 使った設定ファイルのパス。
        overrides (Sequence[str]): `--set` で渡された `key=値` の文字列。
        config (Mapping[str, Any]): `--set` を反映した後の設定（全ての値）。
        note (str): 実行のメモ（`--note`）。
        runs_dir (str): 実行記録を置くフォルダ。

    Returns:
        RunRecord: 実行の記録。
    """
    # 株価の取得の部品は重いので、使うときだけ import する
    from lib.data_loader import resolve_data_mode

    started_at = _now()
    os.makedirs(runs_dir, exist_ok=True)
    run_id = _new_run_id(runs_dir, script, started_at)
    run_dir = os.path.join(runs_dir, run_id)
    os.makedirs(run_dir)
    shutil.copyfile(config_path, os.path.join(run_dir, CONFIG_COPY_NAME))

    commit, dirty = git_info()
    runner, ci_run_url = runner_info()
    # 再現用のコマンド。コピーした設定ファイルと同じ --set を、記録した commit で実行すれば同じ条件になる
    copied = f"{runs_dir}/{run_id}/{CONFIG_COPY_NAME}"
    command = " ".join(
        [f"python -m tools.{script}", "--config", shlex.quote(copied)]
        + [f"--set {shlex.quote(o)}" for o in overrides]
    )
    data: dict[str, Any] = {
        "run_id": run_id,
        "script": script,
        "status": "running",
        "started_at": started_at.isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": dirty,
        "runner": runner,
        "ci_run_url": ci_run_url,
        "config_path": config_path,
        "overrides": list(overrides),
        "command": command,
        "note": note,
        "data_mode": resolve_data_mode(),
        "config": dict(config),
    }
    record = RunRecord(run_id, run_dir, runs_dir, data)
    record.save()
    if dirty:
        logger.warning("未 commit の変更があります。この実行は commit だけでは再現できません。")
    logger.info(f"実行 ID: {run_id}（結果は {run_dir} に出力します）")
    return record
