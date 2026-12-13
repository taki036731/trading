# API リファレンス

`lib/` の各モジュールの docstring から自動で生成したページです。
コードの docstring を直すと、次のデプロイでこのページにも反映されます。

| ページ | モジュール | 内容 |
| :--- | :--- | :--- |
| [バックテスト本体](backtester.md) | `lib.backtester` | `Backtester`、`PreparedSignals` |
| [複数銘柄](multi_backtester.md) | `lib.multi_backtester` | `MultiBacktester`、`load_universe` |
| [インジケーター](indicators.md) | `lib.strategies.indicators` | 移動平均、ATR、別銘柄の指標 |
| [シグナル](signals.md) | `lib.strategies.signals` | クロス、フィルター、期間 |
| [損切り・利確](exits.md) | `lib.strategies.exits` | ATR ベースの SL/TP |
| [ポジションサイジング](position_sizing.md) | `lib.strategies.position_sizing` | リスク割合のサイザー |
| [成績の指標](metrics.md) | `lib.metrics` | CAGR、シャープレシオ、約定率など |
| [ベンチマーク](benchmark.md) | `lib.benchmark` | 買い持ちとの比較 |
| [1銘柄の売買の検証](trade_inspect.md) | `lib.trade_inspect` | トレードの明細、決済の理由、ルールの検算 |
| [結果の出力](report.md) | `lib.report` | 表示、CSV、Google Sheets |
| [株価データ](data.md) | `lib.data_loader` ほか | 取得、キャッシュ、データの検査 |
| [ユニバース](universe.md) | `lib.universe` | 銘柄リストの読み込み |
| [実行の設定と記録](run.md) | `lib.run_config`、`lib.run_record` | TOML の設定、`runs/` の記録 |
| [その他](misc.md) | `lib`、`lib.validation`、`lib.data_saver` | ログ設定、列の検証、Sheets への書き込み |

先頭が `_` の関数・メソッド（内部実装）は載せていません。
ただし、部品を自作するときに実装する抽象メソッド（`_calculate()` など）は、各基底クラスに載せています。
