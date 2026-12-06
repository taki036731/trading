"""
lib/data_saver.py の認証情報の読み込み（#75）のテスト。gspread はモックし、ネットワークには出ない。
"""

import json

import pytest

import lib.data_saver as ds


@pytest.fixture
def fake_gspread(monkeypatch):
    """gspread の認証の関数を、呼ばれた引数を記録するだけのものに差し替える。"""
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(ds.gspread, "service_account_from_dict", lambda info: calls.append(("dict", info)))
    monkeypatch.setattr(
        ds.gspread, "service_account", lambda filename: calls.append(("file", filename))
    )
    monkeypatch.delenv(ds.CREDENTIALS_JSON_ENV, raising=False)
    monkeypatch.delenv("CREDENTIALS_FILE", raising=False)
    return calls


def test_uses_credentials_json_first(monkeypatch, fake_gspread):
    """GOOGLE_CREDENTIALS_JSON があれば、CREDENTIALS_FILE より優先して使うことをテスト"""
    info = {"type": "service_account", "client_email": "a@example.com"}
    monkeypatch.setenv(ds.CREDENTIALS_JSON_ENV, json.dumps(info))
    monkeypatch.setenv("CREDENTIALS_FILE", "cread/key.json")
    ds._open_client()
    assert fake_gspread == [("dict", info)]


def test_falls_back_to_credentials_file(monkeypatch, fake_gspread):
    """GOOGLE_CREDENTIALS_JSON がなければ、CREDENTIALS_FILE（既定値 credentials.json）を使うことをテスト"""
    ds._open_client()
    monkeypatch.setenv("CREDENTIALS_FILE", "cread/key.json")
    ds._open_client()
    assert fake_gspread == [("file", "credentials.json"), ("file", "cread/key.json")]


@pytest.mark.parametrize("value", ['{"private_key": "SECRET"', '["SECRET"]'])
def test_invalid_credentials_json_does_not_leak(monkeypatch, fake_gspread, value):
    """壊れた JSON・オブジェクトでない JSON は ValueError になり、メッセージに中身が出ないことをテスト"""
    monkeypatch.setenv(ds.CREDENTIALS_JSON_ENV, value)
    with pytest.raises(ValueError) as excinfo:
        ds._open_client()
    assert "SECRET" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert fake_gspread == []
