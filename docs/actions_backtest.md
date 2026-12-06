# GitHub Actions からバックテストを実行する（#75）

スマホの GitHub アプリからバックテストを起動し、結果を Google スプレッドシートで見るための手順です。
起動した後は GitHub 側で処理が進むので、回線が切れても止まりません。

## 仕組み

- ワークフローは private のデータ用リポジトリ `taki036731/trading-data` で動かします。
  trading は public で、Actions のログ（取引の価格などが出る）が誰でも見られるためです。
- ワークフローは trading を checkout して、そのコードで `tools.strategy01_multi` を実行します。
- 株価は、同じリポジトリのリリース `cache-latest` に置いたキャッシュ（`python -m tools.cache_sync push`。#66）を使い、
  `TRADING_DATA_MODE=offline` で yfinance には問い合わせません。結果は**最後に push したキャッシュの時点**のデータになります。
- スプレッドシートの認証情報は、Secrets の `GOOGLE_CREDENTIALS_JSON`（サービスアカウントの JSON の中身）で渡します。
  `lib/data_saver.py` は、この環境変数があれば `CREDENTIALS_FILE` より優先して使います。
- 実行の記録（`runs/<実行 ID>/`。#9）は、Actions の artifact に90日残します。`Runs` シートの行の `runner` は `actions`、
  `ci_run_url` は Actions の実行ページの URL になります。
- Actions では `runs/index.csv` が毎回空になるため、試行回数の累計（`cumulative_trials`）は、
  `Runs` シートの合計と `runs/index.csv` の合計の大きい方に、その実行の組み合わせの数を足したものにします。
  手元の PC とスマホの実行が合算されます（`save_to_sheet = false` の実行はシートに入らないので、手元の `index.csv` だけで数えます）。

## 準備（最初の1回）

1. **サービスアカウントの鍵をクラウド用に発行する**。Google Cloud Console の「IAM と管理」→「サービスアカウント」で、
   今使っているサービスアカウントの「鍵」タブから JSON の鍵を新しく作ります。
   手元の鍵と分けておくと、漏れたときにその鍵だけ無効にできます。
   別のサービスアカウントにする場合は、そのメールアドレスをスプレッドシートの編集者として共有します。
2. **trading-data の Secrets を登録する**。trading-data の Settings → Secrets and variables → Actions で、
   次の2つを Repository secret として登録します。
   - `SPREADSHEET_ID`: スプレッドシートの ID（`.env` と同じ値）
   - `GOOGLE_CREDENTIALS_JSON`: 1. でダウンロードした JSON ファイルの中身をそのまま貼る
3. **ワークフローをコピーする**。trading の `docs/workflows/backtest.yml` を、trading-data の
   `.github/workflows/backtest.yml` として commit します。
4. **通知をオンにする**。GitHub アプリの設定で、Actions の通知（実行の成功・失敗）をオンにします。
5. **株価キャッシュを push する**。手元の PC で `python -m tools.cache_sync push` を実行します。
   キャッシュを更新したら、その都度 push します。

## 使い方（スマホ）

1. GitHub アプリで trading-data を開き、Actions → Backtest → 「Run workflow」をタップします。
2. 入力を埋めて実行します。
   - `config`: 設定ファイル（`configs/` からの相対パス）。既定値は `strategy01_multi/default.toml`
   - `set`: 設定の上書き。スペース区切りで複数指定し、値の中のカンマはリスト
     （例: `trailing=true,false universe=large5`）。手元の `--set` と同じ書き方です
   - `ref`: trading のブランチ・タグ・commit。既定値は `main`
   - `note`: メモ（`Runs` シートに残ります）
3. 終わったら通知が届きます。結果はスプレッドシートの `Runs` シート（1行追記）と `Multi_` で始まるシート（上書き）で見ます。

同時に実行できるのは1つだけで、後から起動したものは前の実行が終わるまで待ちます（`Multi_` のシートの上書きがぶつかるため）。
タイムアウトは60分です。長くかかる設定で止まる場合は、ワークフローの `timeout-minutes` を延ばします。

設定の誤り（`short >= long` など）は、データを読む前にエラーになり、実行は失敗として通知されます（`Runs` シートには記録しません）。

## 手元の結果と比べる（動作確認）

1. 手元の PC で `python -m tools.cache_sync push` を実行する。
2. スマホから `set` に `universe=large5` を入れて起動する（短く終わる）。
3. `Runs` シートに `runner = actions` の行が1行増え、Actions の実行ページに artifact `runs-<番号>` があることを確かめる。
4. 手元の PC で、`Runs` シートの `commit` と同じ commit を checkout して、同じ設定で実行する。
   ```bash
   TRADING_DATA_MODE=offline python -m tools.strategy01_multi --set universe=large5
   ```
5. `Runs` シートの2行（`actions` と `local`）の主な指標と、artifact と手元の `runs/<実行 ID>/` の CSV が一致することを確かめる。
