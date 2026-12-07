"""Parquet 分区行情 + SQLite 元数据。"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ashare_quant.models import as_date, normalize_bars
from ashare_quant.universe import normalize_constituents


@dataclass
class Dataset:
    id: int
    name: str
    source: str
    content_hash: str
    bars: pd.DataFrame
    symbols: pd.DataFrame
    calendar: list
    constituents: pd.DataFrame
    fundamentals: pd.DataFrame


class DataStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "meta.sqlite"
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dataset_versions (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                note TEXT
            );
            CREATE TABLE IF NOT EXISTS symbols (
                dataset_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                name TEXT,
                asset_type TEXT,
                exchange TEXT,
                list_date TEXT,
                delist_date TEXT,
                lot_size INTEGER,
                limit_pct REAL,
                is_st INTEGER,
                PRIMARY KEY (dataset_id, symbol)
            );
            CREATE TABLE IF NOT EXISTS calendar (
                dataset_id INTEGER NOT NULL,
                trade_date TEXT NOT NULL,
                PRIMARY KEY (dataset_id, trade_date)
            );
            CREATE TABLE IF NOT EXISTS index_constituents (
                dataset_id INTEGER NOT NULL,
                index_code TEXT NOT NULL,
                symbol TEXT NOT NULL,
                in_date TEXT NOT NULL,
                out_date TEXT
            );
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset_id INTEGER,
                params_json TEXT,
                seed INTEGER,
                code_version TEXT,
                git_commit TEXT,
                report_path TEXT,
                metrics_json TEXT
            );
            """
        )
        self._conn.commit()

    def find_by_hash(self, content_hash: str) -> int | None:
        row = self._conn.execute(
            "SELECT id FROM dataset_versions WHERE content_hash = ? ORDER BY id DESC LIMIT 1",
            (content_hash,),
        ).fetchone()
        return None if row is None else int(row["id"])

    def ingest(
        self,
        *,
        name: str,
        source: str,
        bars: pd.DataFrame,
        symbols: pd.DataFrame,
        calendar: list,
        constituents: pd.DataFrame,
        fundamentals: pd.DataFrame | None = None,
        note: str = "",
        content_hash: str | None = None,
    ) -> Dataset:
        fundamentals = fundamentals if fundamentals is not None else pd.DataFrame()
        digest = content_hash or hash_frames(
            {
                "bars": normalize_bars(bars),
                "symbols": symbols,
                "constituents": normalize_constituents(constituents) if len(constituents) else constituents,
                "fundamentals": fundamentals,
            }
        )
        existing = self.find_by_hash(digest)
        if existing is not None:
            return self.load(existing)
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cursor = self._conn.execute(
            "INSERT INTO dataset_versions (name, source, content_hash, created_at, note) VALUES (?, ?, ?, ?, ?)",
            (name, source, digest, created, note),
        )
        dataset_id = int(cursor.lastrowid)
        self._write_symbols(dataset_id, symbols)
        self._write_calendar(dataset_id, calendar)
        self._write_constituents(dataset_id, constituents)
        self._write_bars(dataset_id, bars)
        self._write_fundamentals(dataset_id, fundamentals)
        self._conn.commit()
        return self.load(dataset_id)

    def load(self, dataset_id: int) -> Dataset:
        row = self._conn.execute("SELECT * FROM dataset_versions WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            raise KeyError(f"数据集不存在: {dataset_id}")
        symbols = pd.read_sql_query(
            "SELECT symbol, name, asset_type, exchange, list_date, delist_date, lot_size, limit_pct, is_st "
            "FROM symbols WHERE dataset_id = ? ORDER BY symbol",
            self._conn,
            params=(dataset_id,),
        )
        calendar_rows = self._conn.execute(
            "SELECT trade_date FROM calendar WHERE dataset_id = ? ORDER BY trade_date",
            (dataset_id,),
        ).fetchall()
        calendar = [as_date(item["trade_date"]) for item in calendar_rows]
        constituents = pd.read_sql_query(
            "SELECT index_code, symbol, in_date, out_date FROM index_constituents WHERE dataset_id = ?",
            self._conn,
            params=(dataset_id,),
        )
        bars = self._read_bars(dataset_id)
        fundamentals = self._read_fundamentals(dataset_id)
        return Dataset(
            id=dataset_id,
            name=row["name"],
            source=row["source"],
            content_hash=row["content_hash"],
            bars=bars,
            symbols=symbols,
            calendar=calendar,
            constituents=constituents,
            fundamentals=fundamentals,
        )

    def record_experiment(
        self,
        *,
        run_id: str,
        dataset_id: int,
        params_json: str,
        seed: int,
        code_version: str,
        git_commit: str,
        report_path: str,
        metrics_json: str,
    ) -> None:
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._conn.execute(
            """
            INSERT OR REPLACE INTO experiments
            (id, created_at, dataset_id, params_json, seed, code_version, git_commit, report_path, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, created, dataset_id, params_json, seed, code_version, git_commit, report_path, metrics_json),
        )
        self._conn.commit()

    def _write_symbols(self, dataset_id: int, symbols: pd.DataFrame) -> None:
        for record in symbols.to_dict("records"):
            self._conn.execute(
                """
                INSERT INTO symbols
                (dataset_id, symbol, name, asset_type, exchange, list_date, delist_date, lot_size, limit_pct, is_st)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    str(record["symbol"]),
                    record.get("name"),
                    record.get("asset_type"),
                    record.get("exchange"),
                    _iso(record.get("list_date")),
                    _iso(record.get("delist_date")),
                    int(record.get("lot_size") or 100),
                    record.get("limit_pct"),
                    1 if _truthy(record.get("is_st")) else 0,
                ),
            )

    def _write_calendar(self, dataset_id: int, calendar: list) -> None:
        for day in calendar:
            self._conn.execute(
                "INSERT OR IGNORE INTO calendar (dataset_id, trade_date) VALUES (?, ?)",
                (dataset_id, _iso(day)),
            )

    def _write_constituents(self, dataset_id: int, constituents: pd.DataFrame) -> None:
        if constituents is None or constituents.empty:
            return
        frame = normalize_constituents(constituents)
        for record in frame.to_dict("records"):
            self._conn.execute(
                """
                INSERT INTO index_constituents (dataset_id, index_code, symbol, in_date, out_date)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    record["index_code"],
                    record["symbol"],
                    _iso(record["in_date"]),
                    _iso(record["out_date"]),
                ),
            )

    def _write_bars(self, dataset_id: int, bars: pd.DataFrame) -> None:
        frame = normalize_bars(bars)
        frame["date"] = frame["date"].map(lambda value: value.isoformat())
        frame["year"] = frame["date"].str.slice(0, 4)
        for year, part in frame.groupby("year"):
            path = self.root / "bars" / f"dataset_id={dataset_id}" / f"year={year}"
            path.mkdir(parents=True, exist_ok=True)
            part.drop(columns=["year"]).to_parquet(path / "bars.parquet", index=False)

    def _read_bars(self, dataset_id: int) -> pd.DataFrame:
        root = self.root / "bars" / f"dataset_id={dataset_id}"
        files = sorted(root.glob("year=*/bars.parquet"))
        if not files:
            return normalize_bars(pd.DataFrame(columns=[
                "date", "symbol", "open", "high", "low", "close", "volume", "amount",
                "adj_factor", "limit_up", "limit_down", "is_suspended", "split_ratio",
            ]))
        frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
        return normalize_bars(frame)

    def _write_fundamentals(self, dataset_id: int, fundamentals: pd.DataFrame) -> None:
        path = self.root / "fundamentals" / f"dataset_id={dataset_id}"
        path.mkdir(parents=True, exist_ok=True)
        frame = fundamentals.copy() if fundamentals is not None else pd.DataFrame()
        if not frame.empty:
            for column in ("report_period", "announce_date"):
                if column in frame.columns:
                    frame[column] = frame[column].map(lambda value: "" if _iso(value) is None else _iso(value))
        frame.to_parquet(path / "fundamentals.parquet", index=False)

    def _read_fundamentals(self, dataset_id: int) -> pd.DataFrame:
        path = self.root / "fundamentals" / f"dataset_id={dataset_id}" / "fundamentals.parquet"
        if not path.exists():
            return pd.DataFrame(columns=["symbol", "report_period", "announce_date", "bps"])
        frame = pd.read_parquet(path)
        if frame.empty:
            return frame
        for column in ("report_period", "announce_date"):
            if column in frame.columns:
                frame[column] = frame[column].map(lambda value: None if value == "" else value)
        return frame


def _iso(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    parsed = as_date(value)
    if parsed is None:
        text = str(value).strip()
        return text or None
    return parsed.isoformat()


def _truthy(value) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def hash_frames(frames: dict[str, pd.DataFrame]) -> str:
    digest = hashlib.sha256()
    for name in sorted(frames):
        frame = frames[name]
        digest.update(name.encode())
        if frame is None or frame.empty:
            digest.update(b"empty")
            continue
        stable = frame.copy()
        digest.update(stable.to_csv(index=False).encode())
    return digest.hexdigest()


def hash_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
