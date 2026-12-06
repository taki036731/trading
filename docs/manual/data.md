# 株価データとユニバース

## 株価の取得とキャッシュ

```python
from lib import data_loader as dl

df = dl.fetch_stock_data("7203.T", start="2010-01-01")
```

- 取得元(既定値は yfinance)から取得し、`data/yfinance/<ticker>.parquet` にキャッシュします
- 2回目以降は、キャッシュの最終日以降だけを取得して結合します(差分更新)。新しい分割・配当で過去の調整後価格が変わっていれば、全期間を取り直します
- 列は `Open` / `High` / `Low` / `Close` / `Volume`(分割・配当の調整後)と `RawOpen`(当時の実際の始値)です

### 取得モード

引数 `mode`、環境変数 `TRADING_DATA_MODE`、既定値 `auto` の順に決まります。

| モード | 動き |
| :--- | :--- |
| `auto` | 最後に取得元へ問い合わせてから `max_age_days`(環境変数 `TRADING_CACHE_MAX_AGE_DAYS`、既定値7日)以内なら問い合わせない。取得に失敗したら、キャッシュがあれば警告してそれを使う |
| `offline` | 取得元に一切問い合わせない。キャッシュがなければ `FileNotFoundError` |
| `refresh` | キャッシュを使わず全期間を取り直す |

結果はキャッシュの時点で変わるため、銘柄ごとのデータの最終日をログに出します。

### 複数銘柄をまとめて読む

```python
from lib.multi_backtester import load_universe

data = load_universe(["7203.T", "6758.T"], start="2010-01-01")  # {ticker: df}
```

取得できなかった銘柄はスキップし、最後に件数をまとめて警告します。

### キャッシュの共有

```bash
python -m tools.cache_sync push   # 手元の PC: キャッシュと JPX の一覧を zip でアップロード
python -m tools.cache_sync pull   # Codespaces など: ダウンロードして展開
```

private のデータ用リポジトリ(`taki036731/trading-data`。環境変数 `TRADING_DATA_REPO` で変更可)のリリース `cache-latest` に置きます。
`gh` を使うので、手元の PC では `gh auth login` が必要です。

## データの検査

`fetch_stock_data()` は返す前に `lib.data_quality.clean_price_data()` でデータを検査し、明らかな誤りの行を取り除いて警告します。

- 終値が 0 以下の行
- 終値が1日で2倍以上・半分以下に動き、5行以内に元の水準(±25%)へ戻った行(yfinance のデータの誤り)

戻らない急変は本当の値動きの可能性があるので、警告だけで残します。キャッシュには取得元のデータをそのまま保存します。
検査を止めるときは `fetch_stock_data(..., check_quality=False)` とします。

## ユニバース(銘柄リスト)

ユニバースは `universes/<名前>.csv`(UTF-8)に置きます。

| 列 | 必須 | 内容 |
| :--- | :--- | :--- |
| `ticker` | ○ | ティッカー(例: `7203.T`) |
| `name` | ○ | 銘柄名 |
| `sector` | ○ | 東証33業種 |
| `size` | ○ | TOPIX の規模区分 |
| `data_from` | | データを使い始める日(上場前のデータが壊れている銘柄など) |
| `delisted_on` | | 上場廃止日 |

```python
from lib.universe import data_from_map, load_universe_file, universe_path

universe = load_universe_file(universe_path("jpx_stratified_100"))
data = load_universe(universe["ticker"], start="2010-01-01", data_from=data_from_map(universe))
```

| ユニバース | 内容 |
| :--- | :--- |
| `jpx_stratified_100` | TOPIX の構成銘柄から、規模区分ごとの件数を33業種で層化して、固定のシードで選んだ100銘柄 |
| `large5` | 以前の検証銘柄(大型株5銘柄) |

`jpx_stratified_100.csv` は `tools/build_universe.py` が JPX の東証上場銘柄一覧から作ります。

```bash
python -m tools.build_universe --download   # JPX の最新の一覧をダウンロード・変換して universes/source/ に保存する
python -m tools.build_universe              # 一覧(build_universe.py の SOURCE_PATH)からユニバースを作り直す
```

新しい一覧で作り直すときは、`SOURCE_PATH` を書き換えてから実行します。

JPX の一覧は利用規約で再配信が禁じられているため Git で管理せず、`cache_sync` で共有します。
設定や一覧を変えたら作り直して commit します(`tests/test_universe.py` が一致を確かめます)。

!!! warning "生存者バイアス"
    今のユニバースは、現在上場している銘柄から選んでいます(`delisted_on` の列がない)。
    評価期間の途中で上場廃止になった銘柄が入らないため、成績は実際より良く出ます。
