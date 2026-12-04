import logging
import os

import gspread
import pandas as pd
from dotenv import load_dotenv
from gspread_dataframe import set_with_dataframe

_logger = logging.getLogger(__name__)

# 内部状態
_spreadsheet = None


def _initialize():
    """
    Googleスプレッドシートへの接続を初期化します。

    .envファイルから環境変数を読み込み、サービスアカウントの認証情報を使用して
    指定されたスプレッドシートを開きます。既に初期化済みの場合はスキップします。

    Raises:
        ValueError: 環境変数 SPREADSHEET_ID が設定されていない場合に発生します。
    """
    global _spreadsheet
    if _spreadsheet is None:
        # .envファイルを読み込む
        load_dotenv()

        # 環境変数を取得
        spreadsheet_id = os.getenv("SPREADSHEET_ID")
        credentials_file = os.getenv(
            "CREDENTIALS_FILE", "credentials.json"
        )  # デフォルト値も指定可能

        if not spreadsheet_id:
            raise ValueError("環境変数 SPREADSHEET_ID が設定されていません。")

        _logger.info("Googleスプレッドシートへの接続を初期化しています...")
        gc = gspread.service_account(filename=credentials_file)
        _spreadsheet = gc.open_by_key(spreadsheet_id)
        _logger.info("接続が完了しました。")


def is_configured() -> bool:
    """
    スプレッドシートへの出力先（環境変数 SPREADSHEET_ID）が設定されているかを返します。

    接続はしないので、認証情報が正しいかまでは確かめません。

    Returns:
        bool: SPREADSHEET_ID が設定されていれば True。
    """
    load_dotenv()
    return bool(os.getenv("SPREADSHEET_ID"))


def write_df_to_sheet(sheet_name: str, df: pd.DataFrame, include_index: bool = False):
    """
    指定されたシート名に Pandas DataFrame を書き込みます。

    シートが存在しない場合は新規作成し、既存のデータはすべて消去してから
    DataFrame の内容を書き込みます。

    Args:
        sheet_name (str): 書き込み対象のシート名。
        df (pd.DataFrame): 書き込むデータを含む DataFrame。
        include_index (bool): インデックスを書き込むかどうか。デフォルトは False。

    Raises:
        ValueError: スプレッドシートの初期化に失敗した場合に発生します。
    """
    _initialize()

    if _spreadsheet is None:
        _initialize()
    if _spreadsheet is None:
        raise ValueError("Spreadsheet has not been initialized.")

    try:
        worksheet = _spreadsheet.worksheet(sheet_name)
    except gspread.exceptions.WorksheetNotFound:
        worksheet = _spreadsheet.add_worksheet(title=sheet_name, rows=100, cols=10)

    if not worksheet:
        _logger.error("シートが作成できませんでした。")

    worksheet.clear()
    set_with_dataframe(worksheet, df, include_index=include_index)
    _logger.info(f"'{sheet_name}' シートの更新が完了しました。")


def append_row_to_sheet(sheet_name: str, row: dict) -> None:
    """
    指定されたシートの末尾に、1行を追記します（既存の行は消しません）。

    1行目を見出しとして扱います。シートがない・空なら、row のキーを見出しにして作ります。
    見出しにないキーは、見出しの右に列を足してから書きます（前の行のその列は空欄）。

    Args:
        sheet_name (str): 追記先のシート名。
        row (dict): 見出し（列名）をキー、値を値とする辞書。値は JSON に書けるもの（NaN・inf 以外）。

    Raises:
        ValueError: スプレッドシートの初期化に失敗した場合に発生します。
    """
    _initialize()
    if _spreadsheet is None:
        raise ValueError("Spreadsheet has not been initialized.")

    try:
        worksheet = _spreadsheet.worksheet(sheet_name)
    except gspread.exceptions.WorksheetNotFound:
        worksheet = _spreadsheet.add_worksheet(title=sheet_name, rows=1, cols=max(len(row), 1))

    header = worksheet.row_values(1)
    if not header:
        header = [str(k) for k in row]
        _ensure_cols(worksheet, len(header))
        worksheet.update([header], "A1")
    else:
        missing = [str(k) for k in row if str(k) not in header]
        if missing:
            _ensure_cols(worksheet, len(header) + len(missing))
            start = gspread.utils.rowcol_to_a1(1, len(header) + 1)
            worksheet.update([missing], start)
            header += missing

    values = [row.get(name, "") for name in header]
    worksheet.append_row(values, value_input_option=gspread.utils.ValueInputOption.raw)
    _logger.info(f"'{sheet_name}' シートに1行追記しました。")


def _ensure_cols(worksheet, cols: int) -> None:
    """シートの列数が足りなければ、足します。"""
    if worksheet.col_count < cols:
        worksheet.add_cols(cols - worksheet.col_count)
