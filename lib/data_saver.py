"""
DataFrame を Google スプレッドシートに書き込む・読み込む（gspread）。

スプレッドシートの ID と認証情報は、環境変数 SPREADSHEET_ID と、CREDENTIALS_FILE または
GOOGLE_CREDENTIALS_JSON から、初めて使うときに読み込みます。
"""

import json
import logging
import os

import gspread
import pandas as pd
from dotenv import load_dotenv
from gspread_dataframe import set_with_dataframe

_logger = logging.getLogger(__name__)

# サービスアカウントの JSON の中身を渡す環境変数（GitHub Actions 用。#75）
CREDENTIALS_JSON_ENV = "GOOGLE_CREDENTIALS_JSON"

# 内部状態
_spreadsheet = None


def _initialize():
    """
    Googleスプレッドシートへの接続を初期化します。

    .envファイルから環境変数を読み込み、サービスアカウントの認証情報を使用して
    指定されたスプレッドシートを開きます。既に初期化済みの場合はスキップします。
    認証情報の読み込み方は _open_client() を参照してください。

    Raises:
        ValueError: 環境変数 SPREADSHEET_ID が設定されていない場合に発生します。
    """
    global _spreadsheet
    if _spreadsheet is None:
        # .envファイルを読み込む
        load_dotenv()

        # 環境変数を取得
        spreadsheet_id = os.getenv("SPREADSHEET_ID")
        if not spreadsheet_id:
            raise ValueError("環境変数 SPREADSHEET_ID が設定されていません。")

        _logger.info("Googleスプレッドシートへの接続を初期化しています...")
        gc = _open_client()
        _spreadsheet = gc.open_by_key(spreadsheet_id)
        _logger.info("接続が完了しました。")


def _open_client() -> gspread.Client:
    """
    サービスアカウントの認証情報で、gspread のクライアントを作ります。

    環境変数 GOOGLE_CREDENTIALS_JSON（サービスアカウントの JSON の中身）があればそれを使い（#75。
    GitHub Actions の Secrets から渡すため）、なければ CREDENTIALS_FILE（既定値は credentials.json）の
    ファイルを読みます。両方あれば GOOGLE_CREDENTIALS_JSON を優先します。

    Returns:
        gspread.Client: 認証済みのクライアント。

    Raises:
        ValueError: GOOGLE_CREDENTIALS_JSON が JSON のオブジェクトとして読めない場合
            （鍵がログに出ないよう、メッセージに中身は入れません）。
    """
    credentials_json = os.getenv(CREDENTIALS_JSON_ENV)
    if credentials_json:
        try:
            info = json.loads(credentials_json)
        except json.JSONDecodeError:
            raise ValueError(f"環境変数 {CREDENTIALS_JSON_ENV} を JSON として読めません。") from None
        if not isinstance(info, dict):
            raise ValueError(f"環境変数 {CREDENTIALS_JSON_ENV} が JSON のオブジェクトではありません。")
        _logger.info(f"環境変数 {CREDENTIALS_JSON_ENV} の認証情報を使います。")
        return gspread.service_account_from_dict(info)

    credentials_file = os.getenv("CREDENTIALS_FILE", "credentials.json")
    _logger.info("CREDENTIALS_FILE の認証情報を使います。")
    return gspread.service_account(filename=credentials_file)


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


def read_sheet_records(sheet_name: str) -> list[dict]:
    """
    指定されたシートの全ての行を、1行目を見出しとした辞書のリストで読みます。

    Args:
        sheet_name (str): 読み込むシート名。

    Returns:
        list[dict]: 1行1つの辞書。シートがない・空なら空のリスト。

    Raises:
        ValueError: スプレッドシートの初期化に失敗した場合に発生します。
    """
    _initialize()
    if _spreadsheet is None:
        raise ValueError("Spreadsheet has not been initialized.")

    try:
        worksheet = _spreadsheet.worksheet(sheet_name)
    except gspread.exceptions.WorksheetNotFound:
        return []
    if not worksheet.row_values(1):
        return []
    return worksheet.get_all_records()


def _ensure_cols(worksheet, cols: int) -> None:
    """シートの列数が足りなければ、足します。"""
    if worksheet.col_count < cols:
        worksheet.add_cols(cols - worksheet.col_count)
