# 環境構築とデータの準備

## 開発環境

Dev Container（VS Code / GitHub Codespaces）で開発する前提です。
コンテナを作ると `.devcontainer/setup.sh` が `uv` で依存パッケージを入れます。手動で入れ直すときは次のとおりです。

```bash
uv pip install --system -r requirements.txt
```

動作確認には、テストを実行します（合成データだけで動くので、ネットワークは要りません）。

```bash
pytest
```

## 株価データ

株価は yfinance から取得し、`data/yfinance/<ticker>.parquet` にキャッシュします。
2回目以降は、キャッシュの最終日より後の分だけを取得します（差分更新）。詳しくは [株価データとユニバース](data.md) を参照してください。

### 手元の PC: yfinance から取得する

そのまま実行すれば、必要な銘柄を取得してキャッシュします。

```bash
python -m tools.strategy01
```

### Codespaces・クラウド: 共有したキャッシュを使う

Codespaces などから Yahoo Finance に届かない場合や、手元と同じデータで再現したい場合は、
手元の PC で作ったキャッシュを、private のデータ用リポジトリ（`taki036731/trading-data`）のリリースで共有します。

```bash
# 手元の PC（gh auth login 済み）: キャッシュを zip にしてアップロード
python -m tools.cache_sync push

# Codespaces: ダウンロードして展開
python -m tools.cache_sync pull

# yfinance に一切問い合わせずに実行
TRADING_DATA_MODE=offline python -m tools.strategy01
```

!!! note "株価データを public の場所に置かない"
    このリポジトリは public です。Yahoo の株価や JPX の銘柄一覧（再配信禁止）は、コミット・リリース・Actions の artifact に置かず、
    必ず private の `trading-data` で共有します。バックテストの結果（`runs/`）も株価由来の値が入るため、Git で管理しません。

## Google スプレッドシートへの出力（任意）

結果をスプレッドシートにも出す場合は、リポジトリの直下に `.env` を作り、次の環境変数を設定します。
設定しなくても、画面の表示と CSV の出力は動きます。

| 環境変数 | 内容 |
| :--- | :--- |
| `SPREADSHEET_ID` | 書き込むスプレッドシートの ID |
| `CREDENTIALS_FILE` | Google サービスアカウントの JSON 鍵のパス（`cread/` に置く） |
| `GOOGLE_CREDENTIALS_JSON` | JSON 鍵の中身（GitHub Actions 用。あれば `CREDENTIALS_FILE` より優先） |

サービスアカウントのメールアドレスを、スプレッドシートの編集者として共有しておきます。
`.env` と `cread/` は gitignore 済みです。

## 型チェック

Pylance と同じ判定を、コマンドでも実行できます（設定は `pyrightconfig.json`）。

```bash
npx -y pyright@1.1.408
```

## このドキュメントをローカルで見る

```bash
uv pip install --system -r docs/requirements.txt
zensical serve
```

ブラウザで <http://localhost:8000/trading/> を開きます。`docs/` や docstring を編集すると自動で更新されます。
