"""通达信 vipdoc 日线本地读取（δ-2 最小钩子）。

环境变量 ``ASHARE_TDX_VIPDOC`` 或 CLI ``--vipdoc`` 指向 vipdoc 目录
（或通达信安装根，其下有 ``vipdoc/``）。目录不存在时日更走线上，
并打 ``daily_refresh_degraded=no_vipdoc``。

``.day`` 记录按通达信 32 字节小端格式：日期、开高低收（价格×100）、
成交额（元）、成交量（股）。布局对不上时抛 ``NotImplementedError``，
由日更改走线上，不阻断 δ-1。
"""

from __future__ import annotations

import os
import struct
from datetime import date, datetime
from pathlib import Path

import pandas as pd

_RECORD = struct.Struct("<IIIIIfII")
_RECORD_SIZE = _RECORD.size

_OHLC_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]


def resolve_vipdoc_root(explicit: str | None = None) -> tuple[Path | None, str | None]:
    """返回 ``(目录, 降级原因)``。

    目录可用时原因为 ``None``。未配置、路径不存在，或路径在但没有
    ``sh/lday`` / ``sz/lday`` 时原因分别为 ``no_vipdoc`` 与 ``vipdoc_unreadable``。
    """
    raw = explicit if explicit is not None and str(explicit).strip() else os.environ.get("ASHARE_TDX_VIPDOC", "")
    text = str(raw or "").strip()
    if not text:
        return None, "no_vipdoc"
    path = Path(text).expanduser()
    if not path.exists():
        return None, "no_vipdoc"
    if _layout_ok(path):
        return path, None
    nested = path / "vipdoc"
    if nested.is_dir() and _layout_ok(nested):
        return nested, None
    return None, "vipdoc_unreadable"


def read_vipdoc_daily(root: Path, symbol: str, start: date, end: date) -> pd.DataFrame:
    """读一只证券在 ``[start, end]`` 内的日线。文件不存在时返回空表。

    记录长度不是 32 字节时抛 ``NotImplementedError``，调用方应改走线上。
    """
    path = vipdoc_symbol_path(root, symbol)
    if not path.is_file():
        return pd.DataFrame(columns=_OHLC_COLUMNS)
    blob = path.read_bytes()
    if not blob:
        return pd.DataFrame(columns=_OHLC_COLUMNS)
    if len(blob) % _RECORD_SIZE != 0:
        raise NotImplementedError(f"vipdoc 日线不是 32 字节记录，留待 δ-2: {path}")
    rows: list[dict] = []
    for ymd, open_, high, low, close, amount, volume, _reserved in _RECORD.iter_unpack(blob):
        day = _ymd(ymd)
        if day is None or day < start or day > end:
            continue
        rows.append(
            {
                "date": day,
                "open": open_ / 100.0,
                "high": high / 100.0,
                "low": low / 100.0,
                "close": close / 100.0,
                "volume": float(volume),
                "amount": float(amount),
            }
        )
    if not rows:
        return pd.DataFrame(columns=_OHLC_COLUMNS)
    return pd.DataFrame(rows, columns=_OHLC_COLUMNS)


def vipdoc_symbol_path(root: Path, symbol: str) -> Path:
    code, _, exch = str(symbol).upper().partition(".")
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(exch)
    if prefix is None or not code:
        raise NotImplementedError(f"vipdoc 还不认识这个代码: {symbol}")
    return root / prefix / "lday" / f"{prefix}{code}.day"


def _layout_ok(root: Path) -> bool:
    return (root / "sh" / "lday").is_dir() or (root / "sz" / "lday").is_dir()


def _ymd(value: int) -> date | None:
    text = str(int(value))
    if len(text) != 8:
        return None
    try:
        return datetime.strptime(text, "%Y%m%d").date()
    except ValueError:
        return None
