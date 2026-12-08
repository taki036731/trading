"""
設定（地合いフィルタ・トレーリングストップ・固定利確など）の ON / OFF が、成績にどう効いたかを見る Streamlit のアプリ。

入力は独立モードの結果の CSV（`runs/<実行 ID>/multi_summary.csv`、またはスプレッドシートの
`Multi_Summary` シートをダウンロードしたもの）です。集計は `lib/effects.py` で行います。

起動（リポジトリのルートで）:
    streamlit run tools/effects_viewer.py

バックテストとは独立していて、株価データもスプレッドシートの設定も使いません。
"""

import glob
import os
import sys
from collections.abc import Sequence
from typing import cast

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# streamlit run はスクリプトのフォルダ（tools/）を import の起点にするため、リポジトリのルートを足す
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from lib import effects  # noqa: E402
from lib.run_record import RUNS_DIR  # noqa: E402

# 色（ON / OFF の区別と、改善・悪化の向き）
OFF_COLOR = "#257de0"
ON_COLOR = "#f47230"
BETTER_COLOR = "#257de0"
WORSE_COLOR = "#ec4647"
NEUTRAL_COLOR = "#efefef"
GRID_COLOR = "#e7e7e7"
# 小さなグラフを横に並べる数
SUBPLOT_COLS = 4


@st.cache_data
def _load(source_key: str, data: bytes | None) -> pd.DataFrame:
    """CSV を読み込みます（アップロードされたファイルは data、手元のファイルは source_key のパス）。"""
    if data is not None:
        import io

        return effects.load_summary(io.BytesIO(data))
    return effects.load_summary(source_key)


def _local_summaries() -> list[str]:
    """手元の runs/ にある独立モードの結果の CSV を、新しい順に返します。"""
    paths = glob.glob(os.path.join(_ROOT, RUNS_DIR, "*", "multi_summary.csv"))
    return sorted(paths, reverse=True)


def _choose_data() -> pd.DataFrame | None:
    """サイドバーで入力の CSV を選び、読み込んだ表を返します。"""
    st.sidebar.header("入力")
    uploaded = st.sidebar.file_uploader(
        "CSV をアップロード（Multi_Summary.csv / multi_summary.csv）", type="csv"
    )
    if uploaded is not None:
        return _load(uploaded.name, uploaded.getvalue())
    local = _local_summaries()
    if not local:
        st.info(
            "左のサイドバーから CSV をアップロードしてください。"
            f"手元の `{RUNS_DIR}/<実行 ID>/multi_summary.csv` があれば、ここで選べるようになります。"
        )
        return None
    path = st.sidebar.selectbox(
        "または手元の実行の結果", local, format_func=lambda p: os.path.basename(os.path.dirname(p))
    )
    return _load(path, None)


def _overview_heatmap(overview: pd.DataFrame, factors: Sequence[str], metrics: Sequence[str]) -> go.Figure:
    """評価値 × 設定の「ON で良くなった組の割合」のヒートマップを作ります（行が評価値、列が設定）。"""
    z: list[list[float | None]] = []
    text: list[list[str]] = []
    for metric in metrics:
        z_row: list[float | None] = []
        text_row: list[str] = []
        for factor in factors:
            row = _stats(overview, (factor, metric))
            median = effects.format_value(metric, row["median_diff"], diff=True)
            if row["direction"] == 0:
                # 良し悪しを決めない評価値は色をつけず、増えた組の割合を出す
                z_row.append(None)
                text_row.append(f"増えた {_pct(row['up_ratio'])}（中央値 {median}）")
            else:
                value = row["improved_ratio"]
                z_row.append(None if pd.isna(value) else value)
                text_row.append(f"<b>{_pct(value)}</b>（中央値 {median}）")
        z.append(z_row)
        text.append(text_row)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[effects.FACTOR_LABELS.get(f, f) for f in factors],
            y=[effects.METRIC_LABELS.get(m, m) for m in metrics],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14},
            zmin=0,
            zmax=1,
            colorscale=[[0, WORSE_COLOR], [0.5, NEUTRAL_COLOR], [1, BETTER_COLOR]],
            colorbar={"title": "良くなった<br>組の割合", "tickformat": ".0%"},
            hovertemplate="%{x} × %{y}<br>%{text}<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        height=80 + 44 * len(metrics),
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        plot_bgcolor="white",
    )
    fig.update_xaxes(side="top", tickfont={"size": 14})
    fig.update_yaxes(autorange="reversed", tickfont={"size": 13})
    return fig


def _stats(table: pd.DataFrame, key: str | tuple[str, str]) -> dict[str, float]:
    """effect_summary() / effect_overview() の表の1行を、列名 -> 値（float）の辞書にします。"""
    row = cast(pd.Series, table.loc[key])
    return {str(k): float(v) for k, v in row.items()}


def _pct(value: float) -> str:
    """割合を % の文字列にします（NaN は "-"）。"""
    return "-" if pd.isna(value) else f"{value:.0%}"


def _hover_labels(pairs: pd.DataFrame, keys: Sequence[str], shown: Sequence[str]) -> pd.Series:
    """ペアの点に出す説明（銘柄と、候補が2つ以上ある条件）を作ります。"""
    cols = [c for c in keys if c in shown]
    if not cols:
        return pd.Series([""] * len(pairs), index=pairs.index)
    return pairs[cols].astype(str).agg(lambda r: " / ".join(f"{c}={v}" for c, v in r.items()), axis=1)


def _grid(n: int) -> tuple[int, int]:
    """n 個のグラフを並べる行数と列数を返します。"""
    cols = min(SUBPLOT_COLS, max(n, 1))
    return (n + cols - 1) // cols, cols


def _diff_boxes(
    pairs: pd.DataFrame, summary: pd.DataFrame, metrics: Sequence[str], hover_cols: Sequence[str]
) -> go.Figure:
    """評価値ごとに、ペアの差（ON − OFF）の箱ひげ図を並べます。"""
    rows, cols = _grid(len(metrics))
    titles = []
    for metric in metrics:
        row = _stats(summary, metric)
        if row["direction"] == 0:
            note = f"増えた {_pct(row['up_ratio'])}"
        else:
            note = f"良くなった {_pct(row['improved_ratio'])}"
        titles.append(f"{effects.METRIC_LABELS.get(metric, metric)}<br><sup>{note}（{int(row['pairs'])} 組）</sup>")
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=0.12)
    keys = [c for c in pairs.columns if c not in ("metric", "off", "on", "diff")]
    for i, metric in enumerate(metrics):
        part = pairs[(pairs["metric"] == metric) & pairs["diff"].notna()]
        labels = _hover_labels(part, keys, hover_cols)
        scale = 100 if metric in effects.PERCENT_METRICS else 1
        fig.add_trace(
            go.Box(
                y=part["diff"] * scale,
                name="",
                boxpoints="all",
                jitter=0.5,
                pointpos=0,
                marker={"size": 4, "color": OFF_COLOR, "opacity": 0.45},
                line={"color": OFF_COLOR, "width": 2},
                fillcolor="rgba(37,125,224,0.12)",
                text=labels,
                hovertemplate="%{text}<br>差: %{y:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=i // cols + 1,
            col=i % cols + 1,
        )
        fig.update_yaxes(
            title_text="%pt" if scale == 100 else None,
            gridcolor=GRID_COLOR,
            # 0 の線（ON と OFF で同じ値）。add_hline は plotly の型注釈が row / col を str にしているため使わない
            zeroline=True,
            zerolinecolor="#666666",
            zerolinewidth=1.5,
            row=i // cols + 1,
            col=i % cols + 1,
        )
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(height=300 * rows, margin={"l": 10, "r": 10, "t": 60, "b": 10}, plot_bgcolor="white")
    return fig


def _raw_boxes(raw: pd.DataFrame, metrics: Sequence[str]) -> go.Figure:
    """評価値ごとに、OFF と ON の元の値の箱ひげ図を並べます。"""
    rows, cols = _grid(len(metrics))
    titles = [effects.METRIC_LABELS.get(m, m) for m in metrics]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=0.1)
    for i, metric in enumerate(metrics):
        scale = 100 if metric in effects.PERCENT_METRICS else 1
        for setting, color in [("OFF", OFF_COLOR), ("ON", ON_COLOR)]:
            values = raw.loc[(raw["metric"] == metric) & (raw["setting"] == setting), "value"]
            fig.add_trace(
                go.Box(
                    y=values * scale,
                    name=setting,
                    marker={"color": color, "size": 3},
                    line={"width": 2},
                    boxpoints="outliers",
                    showlegend=False,
                ),
                row=i // cols + 1,
                col=i % cols + 1,
            )
        fig.update_yaxes(
            title_text="%" if scale == 100 else None, gridcolor=GRID_COLOR, row=i // cols + 1, col=i % cols + 1
        )
    fig.update_layout(
        height=300 * rows,
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        plot_bgcolor="white",
    )
    return fig


def _interaction_heatmap(table: pd.DataFrame, first: str, second: str, metric: str) -> go.Figure:
    """2つの設定の組み合わせ（2×2）ごとの中央値のヒートマップを作ります。"""
    text = [[effects.format_value(metric, float(v)) for v in row] for row in table.to_numpy()]
    fig = go.Figure(
        go.Heatmap(
            z=table.to_numpy(),
            x=[f"{effects.FACTOR_LABELS.get(second, second)} {c}" for c in table.columns],
            y=[f"{effects.FACTOR_LABELS.get(first, first)} {i}" for i in table.index],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale=[[0, "#cce3fd"], [1, "#1757ac"]],
            showscale=False,
            hovertemplate="%{y} × %{x}<br>中央値: %{text}<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(height=260, margin={"l": 10, "r": 10, "t": 10, "b": 10}, plot_bgcolor="white")
    fig.update_yaxes(autorange="reversed")
    return fig


def _varied_columns(df: pd.DataFrame, cols: Sequence[str]) -> list[str]:
    """値が2種類以上ある列だけを返します（点の説明に出す列）。"""
    return [c for c in cols if df[c].nunique(dropna=False) > 1]


def main() -> None:
    """アプリの画面を作ります。"""
    st.set_page_config(page_title="設定ごとの効果", layout="wide")
    st.title("設定ごとの効果")
    st.caption(
        "銘柄も他のパラメータも同じで、その設定だけが違う2つの実行を組にして、「ON の値 − OFF の値」を比べます。"
        "銘柄ごとの成績の違いが消えるので、設定そのものの効果が見えます。"
    )

    df = _choose_data()
    if df is None:
        return

    st.sidebar.header("観点と評価値")
    detected = effects.detect_factors(df)
    if not detected:
        st.error("true / false の列（ON / OFF を比べられる設定）が見つかりません。")
        return
    factors = st.sidebar.multiselect(
        "比べる設定（true / false の列）", detected, default=detected, format_func=effects.factor_label
    )
    candidates = effects.detect_metrics(df)
    metrics = st.sidebar.multiselect(
        "評価値",
        candidates,
        default=[m for m in effects.DEFAULT_METRICS if m in candidates],
        format_func=effects.metric_label,
    )
    with st.sidebar.expander("組の作り方（詳細）"):
        others = [c for c in df.columns if c not in effects.RESULT_COLUMNS and c not in metrics]
        exclude = st.multiselect(
            "組に使わない列",
            others,
            help="ここにない列（銘柄・他のパラメータ・他の設定など）が全て同じ行どうしを組にします。"
            "CSV に結果の列が増えて組ができなくなったら、その列を選んでください。",
        )
    if not factors or not metrics:
        st.warning("比べる設定と評価値を、1つ以上選んでください。")
        return

    n_tickers = df["ticker"].nunique() if "ticker" in df.columns else None
    info = f"{len(df):,} 行"
    if n_tickers is not None:
        info += f"（{n_tickers} 銘柄）"
    if "run_id" in df.columns:
        info += f" / 実行: {', '.join(map(str, df['run_id'].dropna().unique()))}"
    st.caption(info)
    fixed = [f for f in effects.FACTOR_LABELS if f in df.columns and f not in detected]
    if fixed:
        st.info(
            "次の設定は CSV の中で値が1つしかないため、比べられません: "
            + "、".join(effects.factor_label(f) for f in fixed)
            + "。グリッドで両方を試すには、例えば "
            "`python -m tools.strategy01_multi --set trailing=true,false --set use_tp=true,false --set tp_mult=4` "
            "のように実行してください。"
        )

    try:
        overview = effects.effect_overview(df, factors, metrics, exclude)
    except ValueError as e:
        st.error(str(e))
        return

    # 1. 一覧
    st.header("一覧: ON にして良くなった組の割合")
    st.caption(
        "各マスは「ON にして良くなった組の割合」と、差の中央値です。青は良くなった組が多く、赤は悪くなった組が多いことを表します。"
        "取引回数・保有日の割合・株式比率は良し悪しではなく「なぜそうなったか」を見る値なので、色をつけず、増えた組の割合を出しています。"
    )
    st.plotly_chart(_overview_heatmap(overview, factors, metrics))
    with st.expander("一覧の表（数値）"):
        st.dataframe(overview)

    # 2. 設定ごとの詳細
    st.header("設定ごとの詳細")
    factor = st.radio("設定", factors, format_func=effects.factor_label, horizontal=True)
    keys = effects.key_columns(df, factor, metrics, exclude)
    pairs = effects.paired_differences(df, factor, metrics, keys)
    summary = effects.effect_summary(pairs, metrics)
    excluded = summary["excluded"]
    if excluded.any():
        st.caption(
            "どちらかの値が計算できない組（取引0回の銘柄の勝率、負けが0回のプロフィットファクターなど）は除いています: "
            + "、".join(f"{effects.METRIC_LABELS.get(str(m), str(m))} {int(n)} 組" for m, n in excluded.items() if n)
        )
    hover_cols = _varied_columns(df, keys)

    tab_diff, tab_raw, tab_cross = st.tabs(["ペアの差（おすすめ）", "元の値", "2つの設定の組み合わせ"])
    with tab_diff:
        st.caption(
            "1つの点が1組（同じ銘柄・同じ条件）の「ON − OFF」です。0 の線より上の点は ON で値が上がった組です。"
            "最大ドローダウンはマイナスの値なので、上がる（0 に近づく）ほど良くなっています。"
        )
        st.plotly_chart(_diff_boxes(pairs, summary, metrics, hover_cols))
    with tab_raw:
        st.caption(
            "ON と OFF の値をそのまま並べた箱ひげ図です。箱の幅は主に銘柄ごとの違いで決まるので、"
            "効果を見るときは「ペアの差」と合わせて見てください。"
        )
        st.plotly_chart(_raw_boxes(effects.raw_values(df, factor, metrics), metrics))
    with tab_cross:
        rest = [f for f in factors if f != factor]
        if not rest:
            st.info("比べる設定を2つ以上選ぶと、組み合わせを見られます。")
        else:
            col1, col2 = st.columns(2)
            second = col1.selectbox("もう1つの設定", rest, format_func=effects.factor_label)
            metric = col2.selectbox("評価値", metrics, format_func=effects.metric_label)
            st.caption(
                "2つの設定の ON / OFF の組み合わせごとの中央値です。"
                "片方の設定の効果が、もう片方の設定によって変わるかを見ます（例: トレーリングは利確なしのときだけ効く）。"
            )
            table = effects.interaction_table(df, factor, second, metric)
            st.plotly_chart(_interaction_heatmap(table, factor, second, metric))

    with st.expander("評価値の説明"):
        for metric in metrics:
            st.markdown(f"- **{effects.metric_label(metric)}**: {effects.METRIC_HELP.get(metric, '')}")
    with st.expander("ペアの差の表"):
        st.dataframe(pairs)


main()
