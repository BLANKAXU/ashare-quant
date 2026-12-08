"""Parquet 分区行情 + SQLite 元数据。"""

from __future__ import annotations

import hashlib
import json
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

    def list_datasets(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, name, source, content_hash, created_at, note FROM dataset_versions ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]

    def latest_id(self, source: str | None = None) -> int | None:
        if source:
            row = self._conn.execute(
                "SELECT id FROM dataset_versions WHERE source = ? ORDER BY id DESC LIMIT 1",
                (source,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT id FROM dataset_versions ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return None if row is None else int(row["id"])

    def coverage(self, dataset_id: int) -> dict:
        dataset = self.load(dataset_id)
        bars = dataset.bars
        if bars is None or bars.empty:
            return {
                "dataset_id": dataset_id,
                "name": dataset.name,
                "source": dataset.source,
                "n_symbols": int(len(dataset.symbols)),
                "n_bars": 0,
                "start": None,
                "end": None,
                "n_calendar": len(dataset.calendar),
                "n_constituents": int(len(dataset.constituents)),
            }
        return {
            "dataset_id": dataset_id,
            "name": dataset.name,
            "source": dataset.source,
            "n_symbols": int(dataset.bars["symbol"].nunique()),
            "n_bars": int(len(bars)),
            "start": min(bars["date"]).isoformat() if len(bars) else None,
            "end": max(bars["date"]).isoformat() if len(bars) else None,
            "n_calendar": len(dataset.calendar),
            "n_constituents": int(len(dataset.constituents)),
            "note": self._conn.execute(
                "SELECT note FROM dataset_versions WHERE id = ?", (dataset_id,)
            ).fetchone()["note"],
        }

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
        dataset = self.load(dataset_id)
        self.write_manifest(dataset.id)
        return dataset


    def extend(
        self,
        dataset_id: int,
        *,
        bars: pd.DataFrame,
        symbols: pd.DataFrame | None = None,
        calendar: list | None = None,
        constituents: pd.DataFrame | None = None,
        fundamentals: pd.DataFrame | None = None,
        note: str | None = None,
    ) -> Dataset:
        """把新抓取的行情增量合并进已有数据集，按 (date, symbol) 去重保留最新。"""
        existing = self.load(dataset_id)
        merged_bars = existing.bars
        if bars is not None and not bars.empty:
            merged_bars = pd.concat([existing.bars, normalize_bars(bars)], ignore_index=True)
            merged_bars = merged_bars.drop_duplicates(subset=["date", "symbol"], keep="last")
            merged_bars = merged_bars.sort_values(["symbol", "date"]).reset_index(drop=True)
        merged_symbols = existing.symbols
        if symbols is not None and not symbols.empty:
            merged_symbols = pd.concat([existing.symbols, symbols], ignore_index=True)
            merged_symbols = merged_symbols.drop_duplicates(subset=["symbol"], keep="last")
        merged_calendar = list(existing.calendar)
        if calendar:
            merged_calendar = sorted({day for day in list(existing.calendar) + list(calendar) if day is not None})
        merged_constituents = existing.constituents
        if constituents is not None and not constituents.empty:
            if existing.constituents is None or existing.constituents.empty:
                merged_constituents = constituents
            else:
                merged_constituents = pd.concat([existing.constituents, constituents], ignore_index=True)
                merged_constituents = normalize_constituents(merged_constituents)
                merged_constituents = merged_constituents.drop_duplicates(
                    subset=["index_code", "symbol", "in_date"], keep="last"
                )
        merged_fundamentals = existing.fundamentals
        if fundamentals is not None and not fundamentals.empty:
            merged_fundamentals = pd.concat([existing.fundamentals, fundamentals], ignore_index=True)
            subset = [col for col in ("symbol", "report_period") if col in merged_fundamentals.columns]
            if subset:
                merged_fundamentals = merged_fundamentals.drop_duplicates(subset=subset, keep="last")
        digest = hash_frames(
            {
                "bars": normalize_bars(merged_bars),
                "symbols": merged_symbols,
                "constituents": normalize_constituents(merged_constituents)
                if len(merged_constituents)
                else merged_constituents,
                "fundamentals": merged_fundamentals,
            }
        )
        self._conn.execute("DELETE FROM symbols WHERE dataset_id = ?", (dataset_id,))
        self._conn.execute("DELETE FROM calendar WHERE dataset_id = ?", (dataset_id,))
        self._conn.execute("DELETE FROM index_constituents WHERE dataset_id = ?", (dataset_id,))
        self._write_symbols(dataset_id, merged_symbols)
        self._write_calendar(dataset_id, merged_calendar)
        self._write_constituents(dataset_id, merged_constituents)
        self._replace_bars(dataset_id, merged_bars)
        self._write_fundamentals(dataset_id, merged_fundamentals)
        note_value = note
        if note_value is None:
            row = self._conn.execute("SELECT note FROM dataset_versions WHERE id = ?", (dataset_id,)).fetchone()
            note_value = row["note"] if row else ""
        self._conn.execute(
            "UPDATE dataset_versions SET content_hash = ?, note = ? WHERE id = ?",
            (digest, note_value, dataset_id),
        )
        self._conn.commit()
        dataset = self.load(dataset_id)
        self.write_manifest(dataset.id)
        return dataset

    def update_note(self, dataset_id: int, note: str) -> None:
        """只改数据集备注，不改行情，也不改 content_hash。"""
        row = self._conn.execute("SELECT id FROM dataset_versions WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            raise KeyError(f"数据集不存在: {dataset_id}")
        self._conn.execute(
            "UPDATE dataset_versions SET note = ? WHERE id = ?",
            (note, int(dataset_id)),
        )
        self._conn.commit()

    def write_manifest(self, dataset_id: int | None = None) -> Path:
        """导出简单 manifest（id/hash/symbols/n_bars），便于审计；不入库行情本身。

        写 store 根目录 ``manifests.json``（全量摘要），并写
        ``manifests/dataset_<id>.json``（单库详情）。``dataset_id`` 仅用于
        优先刷新该库；全量摘要仍按 list_datasets 重建。
        """

        def _entry(did: int) -> dict:
            cov = self.coverage(int(did))
            dataset = self.load(int(did))
            symbols = (
                sorted(str(s) for s in dataset.symbols["symbol"].astype(str).tolist())
                if len(dataset.symbols)
                else []
            )
            return {
                "id": int(did),
                "name": cov.get("name") or dataset.name,
                "source": cov.get("source") or dataset.source,
                "content_hash": dataset.content_hash,
                "symbols": symbols,
                "n_symbols": int(cov.get("n_symbols") or len(symbols)),
                "n_bars": int(cov.get("n_bars") or 0),
                "start": cov.get("start"),
                "end": cov.get("end"),
                "n_calendar": int(cov.get("n_calendar") or 0),
                "n_constituents": int(cov.get("n_constituents") or 0),
                "note": cov.get("note"),
            }

        per_dir = self.root / "manifests"
        per_dir.mkdir(parents=True, exist_ok=True)
        # 先刷新调用方关心的 id（若给了）
        if dataset_id is not None:
            entry = _entry(int(dataset_id))
            (per_dir / f"dataset_{int(dataset_id)}.json").write_text(
                json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        all_rows = []
        for item in self.list_datasets():
            did = int(item["id"])
            entry = _entry(did)
            (per_dir / f"dataset_{did}.json").write_text(
                json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            all_rows.append(entry)
        payload = {
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datasets": all_rows,
        }
        out = self.root / "manifests.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def missing_range(self, dataset_id: int, start, end) -> tuple:
        """返回相对本地行情覆盖仍缺的闭区间；已覆盖则 (None, None)。

        以本地 bars 的日期范围为准。请求起点早于首根 K 线但终点已覆盖时，
        只有在数据集交易日历里确实存在缺口交易日才需要补拉。
        """
        from datetime import timedelta

        cov = self.coverage(dataset_id)
        want_start = as_date(start)
        want_end = as_date(end)
        if want_start is None or want_end is None:
            return start, end
        if not cov["start"] or not cov["end"]:
            return want_start, want_end
        have_start = as_date(cov["start"])
        have_end = as_date(cov["end"])
        if want_start >= have_start and want_end <= have_end:
            return None, None

        dataset = self.load(dataset_id)
        calendar = [day for day in dataset.calendar if day is not None]
        if want_end <= have_end and want_start < have_start:
            gap_days = [day for day in calendar if want_start <= day < have_start]
            if not gap_days:
                return None, None
            return gap_days[0], gap_days[-1]
        if want_start >= have_start and want_end > have_end:
            return have_end + timedelta(days=1), want_end
        if want_start < have_start and want_end > have_end:
            return want_start, want_end
        return want_start, want_end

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

    def _replace_bars(self, dataset_id: int, bars: pd.DataFrame) -> None:
        root = self.root / "bars" / f"dataset_id={dataset_id}"
        if root.exists():
            for path in root.glob("year=*"):
                file = path / "bars.parquet"
                if file.exists():
                    file.unlink()
                try:
                    path.rmdir()
                except OSError:
                    pass
        self._write_bars(dataset_id, bars)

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
