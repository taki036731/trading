"""
バックテストの実行の設定（TOML）の読み込み・上書き・検証（#74）。

戦略によらない部品だけを置きます。設定の項目は、各エントリーポイントのスクリプトが
dataclass で宣言し（フィールドの型と既定値が、そのまま設定の型と既定値になる）、
ここの関数で TOML の値をその dataclass に詰めます。

- `load_toml()`: TOML ファイルを読み込む（標準ライブラリの tomllib）
- `parse_overrides()` / `apply_overrides()`: コマンドラインの `--set key=値` を、読み込んだ設定に反映する
- `build_dataclass()`: 設定の dict を dataclass に詰める。知らないキーと型の違う値はエラーにする
- `build_grid()`: パラメータの dict を、パラメータグリッド（パラメータ名 -> 候補のリスト）にする。
  値が1つなら固定（候補1つ）、リストならグリッドとして扱う

打ち間違いで長い実行を無駄にしないように、問題は全て `ConfigError` にして、データを読む前に止めます。
"""

import dataclasses
import difflib
import re
import tomllib
import types
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar, Union, cast, get_args, get_origin, get_type_hints

T = TypeVar("T")

_INT_RE = re.compile(r"^[+-]?\d[\d_]*$")
_FLOAT_RE = re.compile(r"^[+-]?(\d[\d_]*)?\.?\d[\d_]*([eE][+-]?\d+)?$")


class ConfigError(ValueError):
    """設定ファイル・`--set` の内容に問題がある場合のエラー。"""


def load_toml(path: str | Path) -> dict[str, Any]:
    """
    TOML ファイルを読み込みます。

    Args:
        path (str | Path): 設定ファイルのパス。

    Returns:
        dict[str, Any]: 読み込んだ設定。

    Raises:
        ConfigError: ファイルがない場合、TOML として読めない場合。
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"エラー: 設定ファイル {path} が見つかりません。")
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"エラー: 設定ファイル {path} を TOML として読めません: {e}") from e


def _parse_scalar(text: str) -> Any:
    """
    `--set` の値1つを、bool / int / float / str のどれかに変換します。

    型は値の見た目で決め、設定の型に合っているかは `build_dataclass()` などで確かめます。
    日付（2016-06-25 など）は文字列のまま扱います（設定では日付を文字列で持つため）。
    """
    text = text.strip()
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if _INT_RE.match(text):
        return int(text.replace("_", ""))
    if _FLOAT_RE.match(text):
        return float(text.replace("_", ""))
    return text


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """
    `--set key=値` の文字列を、キーと値の dict にします。

    値をカンマで区切るとリストになります（`short=5,10` -> `[5, 10]`）。
    1つだけの値をリストにしたい場合は、末尾にカンマを付けます（`short=5,` -> `[5]`）。

    Args:
        items (Iterable[str]): `key=値` の形の文字列。

    Returns:
        dict[str, Any]: キー（ドット区切りのまま）と値の dict。同じキーは後の指定が優先。

    Raises:
        ConfigError: `=` がない、キーが空の場合。
    """
    overrides: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ConfigError(f"エラー: --set は key=値 の形で指定してください: {item!r}")
        if "," in raw:
            overrides[key] = [_parse_scalar(v) for v in raw.split(",") if v.strip() != ""]
        else:
            overrides[key] = _parse_scalar(raw)
    return overrides


def apply_overrides(
    data: Mapping[str, Any],
    overrides: Mapping[str, Any],
    top_level_keys: Iterable[str],
    default_section: str,
) -> dict[str, Any]:
    """
    `parse_overrides()` の結果を、読み込んだ設定に反映した新しい dict を返します（data は変えない）。

    キーの振り分け:
    - `market.short` のようにドットを含むキーは、そのセクションのキー
    - `top_level_keys` にあるキーは、最上位のキー
    - それ以外は `default_section`（パラメータのセクション）のキー

    知らないキーもそのまま入れ、後の `build_dataclass()` / `build_grid()` でエラーにします。

    Args:
        data (Mapping[str, Any]): 読み込んだ設定。
        overrides (Mapping[str, Any]): 上書きするキーと値。
        top_level_keys (Iterable[str]): 最上位のキーの名前。
        default_section (str): ドットのないキーの既定のセクション名。

    Returns:
        dict[str, Any]: 上書きした設定。

    Raises:
        ConfigError: ドットが2つ以上のキー、セクションではない値の下にキーを指定した場合。
    """
    result: dict[str, Any] = {
        k: dict(v) if isinstance(v, Mapping) else v for k, v in data.items()
    }
    top_level = set(top_level_keys)
    for key, value in overrides.items():
        if "." in key:
            parts = key.split(".")
            if len(parts) != 2 or not all(parts):
                raise ConfigError(f"エラー: --set のキーは section.key までです: {key!r}")
            section, name = parts
        elif key in top_level:
            result[key] = value
            continue
        else:
            section, name = default_section, key
        current = result.setdefault(section, {})
        if not isinstance(current, dict):
            raise ConfigError(f"エラー: {section} はセクションではないため、{key} は指定できません。")
        current[name] = value
    return result


def _suggest(name: str, candidates: Iterable[str]) -> str:
    """打ち間違いと思われるキーに、近い名前の候補を添えます。"""
    close = difflib.get_close_matches(name, list(candidates), n=1)
    return f"（{close[0]} の打ち間違いですか？）" if close else ""


def check_unknown_keys(data: Mapping[str, Any], known: Iterable[str], where: str) -> None:
    """
    知らないキーがあれば、近い名前の候補を添えて `ConfigError` にします。

    Args:
        data (Mapping[str, Any]): 調べる設定。
        known (Iterable[str]): 使えるキーの名前。
        where (str): エラーに表示する場所（セクション名など）。

    Raises:
        ConfigError: 知らないキーがある場合。
    """
    known = list(known)
    unknown = [k for k in data if k not in known]
    if unknown:
        details = "、".join(f"{k}{_suggest(k, known)}" for k in unknown)
        raise ConfigError(f"エラー: {where} に知らないキーがあります: {details}")


def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", str(tp))


def check_type(value: Any, tp: Any, where: str) -> Any:
    """
    値が型に合っているかを確かめ、合っていればそのまま返します。

    使える型は bool / int / float / str と、それらの `| None`。
    float には int も渡せます（`tp_mult = 4` など）。bool は int・float として扱いません。

    Args:
        value (Any): 調べる値。
        tp (Any): 期待する型。
        where (str): エラーに表示する場所（キー名など）。

    Returns:
        Any: 確かめた値。

    Raises:
        ConfigError: 型が合わない場合。
    """
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        args = get_args(tp)
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        if len(inner) == 1:
            return check_type(value, inner[0], where)
        raise TypeError(f"{where}: 対応していない型です: {tp}")
    if tp is bool:
        ok = isinstance(value, bool)
    elif tp is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif tp is float:
        # int は float に直さずにそのまま返す（結果の CSV で 4 が 4.0 にならないように）
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif tp is str:
        ok = isinstance(value, str)
    else:
        raise TypeError(f"{where}: 対応していない型です: {tp}")
    if not ok:
        raise ConfigError(
            f"エラー: {where} の値 {value!r} は {_type_name(tp)} ではありません。"
        )
    return value


def _fields(cls: type) -> dict[str, Any]:
    """dataclass のフィールド名と型（文字列の注釈も解決したもの）を返します。"""
    hints = get_type_hints(cls)
    return {f.name: hints[f.name] for f in dataclasses.fields(cls)}


def build_dataclass(cls: type[T], data: Mapping[str, Any], where: str) -> T:
    """
    設定の dict を dataclass に詰めます。

    dict にないフィールドは dataclass の既定値を使います。フィールドの型が dataclass なら、
    そのセクション（dict）を再帰的に詰めます。

    Args:
        cls (type[T]): 詰める先の dataclass。
        data (Mapping[str, Any]): 設定。
        where (str): エラーに表示する場所。

    Returns:
        T: 詰めた dataclass。

    Raises:
        ConfigError: 知らないキー、型の違う値がある場合、既定値のないフィールドがない場合。
    """
    if not isinstance(data, Mapping):
        raise ConfigError(f"エラー: {where} はセクション（[{where}]）で指定してください。")
    fields = _fields(cls)
    check_unknown_keys(data, fields, where)
    kwargs: dict[str, Any] = {}
    for name, tp in fields.items():
        if name not in data:
            continue
        key = f"{where}.{name}" if where else name
        if dataclasses.is_dataclass(tp):
            kwargs[name] = build_dataclass(cast(type, tp), data[name], key)
        else:
            kwargs[name] = check_type(data[name], tp, key)
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ConfigError(f"エラー: {where} の設定が足りません: {e}") from e


def build_grid(
    cls: type, data: Mapping[str, Any], where: str
) -> dict[str, list[Any]]:
    """
    パラメータの dict を、パラメータグリッド（パラメータ名 -> 候補のリスト）にします。

    値が1つなら候補1つ（固定）、リストならその全てを候補にします。
    dict にないパラメータは、dataclass の既定値を候補1つにします。
    キーの順は dataclass のフィールドの順です（グリッドの組み合わせの順になる）。

    Args:
        cls (type): パラメータを宣言した dataclass（全フィールドに既定値が必要）。
        data (Mapping[str, Any]): パラメータの設定。
        where (str): エラーに表示する場所。

    Returns:
        dict[str, list[Any]]: パラメータグリッド。

    Raises:
        ConfigError: 知らないキー、型の違う値、空のリスト、重複した候補がある場合。
    """
    if not isinstance(data, Mapping):
        raise ConfigError(f"エラー: {where} はセクション（[{where}]）で指定してください。")
    fields = _fields(cls)
    check_unknown_keys(data, fields, where)
    defaults = cls()
    grid: dict[str, list[Any]] = {}
    for name, tp in fields.items():
        key = f"{where}.{name}"
        raw = data.get(name, getattr(defaults, name))
        values = list(raw) if isinstance(raw, list) else [raw]
        if not values:
            raise ConfigError(f"エラー: {key} の候補が空です。")
        checked = [check_type(v, tp, key) for v in values]
        if len(set(checked)) != len(checked):
            raise ConfigError(f"エラー: {key} の候補が重複しています: {values}")
        grid[name] = checked
    return grid


def varied_keys(grid: Mapping[str, list[Any]]) -> list[str]:
    """グリッドのうち、候補が2つ以上ある（実際に比べている）パラメータの名前を返します。"""
    return [k for k, v in grid.items() if len(v) > 1]
