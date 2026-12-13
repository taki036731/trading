"""
設定（地合いフィルタ・トレーリングストップ・固定利確など）の ON / OFF が、成績にどう効いたかを集計します。

入力は `MultiBacktester.run_independent()` の結果（`runs/<実行 ID>/multi_summary.csv`、
スプレッドシートの `Multi_Summary` シート）で、1行1実行（銘柄 × パラメータの組）の表です。

銘柄ごとの成績の違いは設定の効果よりずっと大きいため、ON と OFF の成績をそのまま比べると、
効果が銘柄の違いに埋もれます。そこで、銘柄も他のパラメータも同じで、その設定だけが違う2行を組にして、
「ON の値 − OFF の値」（ペアの差）を集計します。

画面は `tools/effects_viewer.py`（Streamlit）にあり、このモジュールは表の計算だけを受け持ちます。
"""

from collections.abc import Sequence
from typing import IO

import numpy as np
import pandas as pd

from lib.benchmark import BH_METRIC_COLUMNS, EXCESS_COLUMN
from lib.metrics import METRIC_COLUMNS

# 既定で表示する評価値
DEFAULT_METRICS = [
    "total_return",
    "cagr",
    "max_drawdown",
    "sharpe",
    "sortino",
    "num_trades",
    "win_rate",
    "profit_factor",
    "expectancy",
    "avg_trade_return",
    "exposure",
    "avg_gross_exposure",
]

# 評価値の「良い」向き。1 は大きいほど良い、0 は良し悪しを決めない（なぜそうなったかを見る値）。
# max_drawdown はマイナスの値（-0.2 = 20% の下落）なので、大きい（0 に近い）ほど良い。
# ここにない評価値は 0 として扱う
METRIC_DIRECTIONS: dict[str, int] = {
    "total_return": 1,
    "cagr": 1,
    "max_drawdown": 1,
    "sharpe": 1,
    "sortino": 1,
    "win_rate": 1,
    "profit_factor": 1,
    "expectancy": 1,
    "avg_trade_return": 1,
    "excess_cagr": 1,
    "entry_fill_rate": 1,
}

# 評価値の表示名と説明（初めて見る人向け）
METRIC_LABELS: dict[str, str] = {
    "total_return": "トータルリターン",
    "cagr": "年率リターン（CAGR）",
    "max_drawdown": "最大ドローダウン",
    "sharpe": "シャープレシオ",
    "sortino": "ソルティノレシオ",
    "num_trades": "取引回数",
    "win_rate": "勝率",
    "profit_factor": "プロフィットファクター",
    "expectancy": "期待値（1取引の損益額）",
    "avg_trade_return": "1取引の平均リターン",
    "exposure": "保有日の割合",
    "avg_gross_exposure": "平均の株式比率",
}

METRIC_HELP: dict[str, str] = {
    "total_return": "評価期間の最初から最後までで、資産が何倍になったか（0.5 = +50%）。含み損益を含む。",
    "cagr": "1年あたりに直したリターン（複利）。期間の長さが違っても比べられる。",
    "max_drawdown": "資産がそれまでの最高値から最も大きく下がった割合（-0.2 = 20% の下落）。0 に近いほど良い。",
    "sharpe": "リターン ÷ 値動きの大きさ。同じリターンなら、値動きが小さいほど大きくなる。",
    "sortino": "シャープレシオの、下落の値動きだけを数える版。上がる値動きは減点しない。",
    "num_trades": "決済済みの取引の数。良し悪しではなく、設定でどれだけ取引が増減したかを見る。",
    "win_rate": "決済済みの取引のうち、利益が出た取引の割合。",
    "profit_factor": "利益の合計 ÷ 損失の合計。1 を超えれば、トータルで勝っている。",
    "expectancy": "1回の取引で平均いくら儲かったか（円）。",
    "avg_trade_return": "1回の取引の平均リターン（0.01 = +1%）。",
    "exposure": "終値の時点で株を持っていた日の割合。良し悪しではなく、市場にいた時間の長さを見る。",
    "avg_gross_exposure": "資産のうち株で持っていた割合の平均。良し悪しではなく、リスクをとっていた量を見る。",
}

# 割合で表す評価値（表示を % にする）
PERCENT_METRICS = frozenset(
    [
        "total_return",
        "cagr",
        "max_drawdown",
        "win_rate",
        "avg_trade_return",
        "exposure",
        "avg_gross_exposure",
        "excess_cagr",
        "entry_fill_rate",
    ]
)

# 設定の表示名
FACTOR_LABELS: dict[str, str] = {
    "market_filter": "地合いフィルタ",
    "trailing": "トレーリングストップ",
    "use_tp": "固定利確",
}

# 結果の列（組を作るときの「同じ条件」に使わない列）
RESULT_COLUMNS = frozenset([*METRIC_COLUMNS, *BH_METRIC_COLUMNS, EXCESS_COLUMN])

_BOOL_STRINGS = {"true": True, "false": False}


def metric_label(metric: str) -> str:
    """評価値の表示名（「表示名（列名）」）を返します。表示名がなければ列名のまま。"""
    label = METRIC_LABELS.get(metric)
    return f"{label}（{metric}）" if label else metric


def factor_label(factor: str) -> str:
    """設定の表示名（「表示名（列名）」）を返します。表示名がなければ列名のまま。"""
    label = FACTOR_LABELS.get(factor)
    return f"{label}（{factor}）" if label else factor


def format_value(metric: str, value: float, diff: bool = False) -> str:
    """
    評価値を表示用の文字列にします。割合の評価値は %（差なら %pt）、それ以外は小数3桁（差は符号つき）。

    Args:
        metric (str): 評価値の列名。
        value (float): 値。
        diff (bool): 差（ON − OFF）なら True。

    Returns:
        str: 表示用の文字列。NaN なら "-"。
    """
    if pd.isna(value):
        return "-"
    sign = "+" if diff else ""
    if metric in PERCENT_METRICS:
        return f"{value * 100:{sign}.1f}{'%pt' if diff else '%'}"
    if metric in ("num_trades", "expectancy"):
        return f"{value:{sign},.0f}"
    return f"{value:{sign}.3f}"


def load_summary(source: str | IO[bytes] | IO[str]) -> pd.DataFrame:
    """
    独立モードの結果の CSV を読み込みます。

    スプレッドシートからダウンロードした CSV では true / false が `TRUE` / `FALSE` になり、
    空欄があると文字列の列として読まれるため、true / false だけの列は bool に直します
    （空欄は NaN のまま残すので、その列は object 型になる）。

    Args:
        source (str | IO): CSV のパス、またはファイルのオブジェクト（Streamlit のアップロードなど）。

    Returns:
        pd.DataFrame: 読み込んだ表。
    """
    return normalize_bool_columns(pd.read_csv(source))


def normalize_bool_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    true / false（大文字・小文字は問わない）の文字列だけの列を bool に直した、新しい DataFrame を返します。
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            continue
        values = df[col].dropna()
        lowered = values.astype(str).str.strip().str.lower()
        if len(values) and lowered.isin(list(_BOOL_STRINGS)).all():
            mapped = lowered.map(_BOOL_STRINGS)
            df[col] = mapped.astype(bool) if len(values) == len(df) else mapped.reindex(df.index)
    return df


def detect_factors(df: pd.DataFrame) -> list[str]:
    """
    ON / OFF を比べられる設定の列（True と False の両方がある列）を、表の列の順で返します。
    """
    factors = []
    for col in df.columns:
        if col in RESULT_COLUMNS:
            continue
        values = set(df[col].dropna().unique().tolist())
        if values == {True, False} and all(isinstance(v, (bool, np.bool_)) for v in values):
            factors.append(col)
    return factors


def detect_metrics(df: pd.DataFrame) -> list[str]:
    """
    評価値の候補（数値の列のうち、結果の列と DEFAULT_METRICS にあるもの）を返します。

    DEFAULT_METRICS にあるものを先に、その順で並べます。
    """
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]
    known = [m for m in DEFAULT_METRICS if m in numeric]
    others = [c for c in numeric if c in RESULT_COLUMNS and c not in known]
    return [*known, *others]


def key_columns(
    df: pd.DataFrame, factor: str, metrics: Sequence[str], exclude: Sequence[str] = ()
) -> list[str]:
    """
    ON と OFF の行を組にするときに「同じ」でなければならない列を返します。

    設定の列そのもの・結果の列・評価値・`exclude` 以外の全ての列（銘柄、他のパラメータ、他の設定など）です。

    Args:
        df (pd.DataFrame): 独立モードの結果。
        factor (str): 比べる設定の列。
        metrics (Sequence[str]): 評価値の列。
        exclude (Sequence[str]): 組を作るときに見ない列（結果の列の名前が増えたときなどに使う）。

    Returns:
        list[str]: 組を作る列。
    """
    skip = {factor, *RESULT_COLUMNS, *metrics, *exclude}
    return [c for c in df.columns if c not in skip]


def paired_differences(
    df: pd.DataFrame, factor: str, metrics: Sequence[str], keys: Sequence[str]
) -> pd.DataFrame:
    """
    設定だけが違う ON / OFF の2行を組にして、評価値ごとの差（ON − OFF）を返します。

    ±inf（負けが0回のプロフィットファクターなど）は NaN として扱い、どちらかが NaN の組の差は NaN にします
    （取引0回の銘柄の勝率など）。件数は effect_summary() の `excluded` に数えます。

    Args:
        df (pd.DataFrame): 独立モードの結果。
        factor (str): 比べる設定の列（True / False）。
        metrics (Sequence[str]): 評価値の列。
        keys (Sequence[str]): 組を作る列（key_columns() の戻り値）。

    Returns:
        pd.DataFrame: 1行が「1組 × 1評価値」の縦長の表。列は keys、`metric`、`off`、`on`、`diff`。

    Raises:
        ValueError: 同じ条件の行が ON / OFF のどちらかに2行以上あり、組を1つに決められない場合。
    """
    keys = list(keys)
    flags = df[factor]
    on = df[flags == True]  # noqa: E712（object 型の列の NaN を除くため、is True ではなく == で比べる）
    off = df[flags == False]  # noqa: E712
    for side, rows in [("ON", on), ("OFF", off)]:
        if keys and rows.duplicated(subset=keys).any():
            raise ValueError(
                f"{factor} が {side} の行に、同じ条件（{', '.join(keys)}）の行が2行以上あります。"
                "組を作る列が足りないので、条件を区別する列を「組に使わない列」から外してください。"
            )
    values = list(metrics)
    merged = on[[*keys, *values]].merge(off[[*keys, *values]], on=keys, suffixes=("_on", "_off"))
    parts = []
    for metric in values:
        on_values = merged[f"{metric}_on"].replace([np.inf, -np.inf], np.nan)
        off_values = merged[f"{metric}_off"].replace([np.inf, -np.inf], np.nan)
        part = merged[keys].copy()
        part["metric"] = metric
        part["off"] = off_values.to_numpy()
        part["on"] = on_values.to_numpy()
        part["diff"] = (on_values - off_values).to_numpy()
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=[*keys, "metric", "off", "on", "diff"])
    return pd.concat(parts, ignore_index=True)


def effect_summary(pairs: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """
    評価値ごとに、ペアの差を集計します。

    Args:
        pairs (pd.DataFrame): paired_differences() の戻り値。
        metrics (Sequence[str]): 評価値の列（この順で行を並べる）。

    Returns:
        pd.DataFrame: 評価値をインデックスとする表。列は次のとおり。
            - pairs: 差を計算できた組の数
            - excluded: どちらかの値が NaN / ±inf で除いた組の数
            - median_diff / mean_diff: 差の中央値・平均
            - up_ratio / down_ratio: ON で値が上がった・下がった組の割合（同じ値の組は、どちらにも数えない）
            - direction: 良い向き（METRIC_DIRECTIONS。1 は大きいほど良い、0 は良し悪しを決めない）
            - improved_ratio / worsened_ratio: ON で良くなった・悪くなった組の割合（direction が 0 なら NaN）
    """
    rows = {}
    for metric in metrics:
        diff = pairs.loc[pairs["metric"] == metric, "diff"]
        valid = diff.dropna()
        n = len(valid)
        up = float((valid > 0).mean()) if n else np.nan
        down = float((valid < 0).mean()) if n else np.nan
        direction = METRIC_DIRECTIONS.get(metric, 0)
        if direction > 0:
            improved, worsened = up, down
        elif direction < 0:
            improved, worsened = down, up
        else:
            improved, worsened = np.nan, np.nan
        rows[metric] = {
            "pairs": n,
            "excluded": int(diff.isna().sum()),
            "median_diff": float(valid.median()) if n else np.nan,
            "mean_diff": float(valid.mean()) if n else np.nan,
            "up_ratio": up,
            "down_ratio": down,
            "direction": direction,
            "improved_ratio": improved,
            "worsened_ratio": worsened,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def effect_overview(
    df: pd.DataFrame,
    factors: Sequence[str],
    metrics: Sequence[str],
    exclude: Sequence[str] = (),
) -> pd.DataFrame:
    """
    設定ごとに effect_summary() を計算し、縦に並べた表を返します（一覧の表とヒートマップ用）。

    Args:
        df (pd.DataFrame): 独立モードの結果。
        factors (Sequence[str]): 比べる設定の列。
        metrics (Sequence[str]): 評価値の列。
        exclude (Sequence[str]): 組を作るときに見ない列（key_columns() を参照）。

    Returns:
        pd.DataFrame: (設定, 評価値) の MultiIndex を持つ表。列は effect_summary() と同じ。
    """
    tables = {}
    for factor in factors:
        keys = key_columns(df, factor, metrics, exclude)
        pairs = paired_differences(df, factor, metrics, keys)
        tables[factor] = effect_summary(pairs, metrics)
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, names=["factor", "metric"])


def raw_values(df: pd.DataFrame, factor: str, metrics: Sequence[str]) -> pd.DataFrame:
    """
    設定の ON / OFF ごとの評価値を、縦長の表で返します（元の値の箱ひげ図用）。±inf は NaN にします。

    Returns:
        pd.DataFrame: 列は `setting`（"ON" / "OFF"）、`metric`、`value`。NaN の行は除きます。
    """
    rows = df[df[factor].isin([True, False])]
    long = rows[[factor, *metrics]].melt(id_vars=factor, var_name="metric", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    long["setting"] = np.where(long[factor] == True, "ON", "OFF")  # noqa: E712
    return long.dropna(subset=["value"])[["setting", "metric", "value"]].reset_index(drop=True)


def interaction_table(df: pd.DataFrame, first: str, second: str, metric: str) -> pd.DataFrame:
    """
    2つの設定の ON / OFF の組み合わせ（2×2）ごとの、評価値の中央値を返します。

    Returns:
        pd.DataFrame: 行が `first` の OFF / ON、列が `second` の OFF / ON の、中央値の表。
    """
    rows = df[df[first].isin([True, False]) & df[second].isin([True, False])]
    values = pd.to_numeric(rows[metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
    table = (
        pd.DataFrame(
            {
                first: np.where(rows[first] == True, "ON", "OFF"),  # noqa: E712
                second: np.where(rows[second] == True, "ON", "OFF"),  # noqa: E712
                "value": values.to_numpy(),
            }
        )
        .pivot_table(index=first, columns=second, values="value", aggfunc="median", dropna=False)
        .reindex(index=["OFF", "ON"], columns=["OFF", "ON"])
    )
    return table
