"""
The central number store: saving and reading NumberRecords.

One SQLite file per study (studies/<study_id>/store.sqlite). SQLite is built
into Python, needs no server, and the whole study's numbers live in one file.

Safeguards enforced here (framework v2.1, "Built-in safeguards"):
  * One answer per question: for any one thing measured (same metric, scope,
    year, unit, currency and price level) only one record is "active". Saving
    a new answer replaces the old one, and the old one is kept as history.
  * Estimates must point at inputs that really exist in the store.
  * Every record is checked by models.py before it is saved, and again when
    it is read back.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

from pipeline.store.models import Kind, NumberRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    record_id     TEXT PRIMARY KEY,
    study_id      TEXT NOT NULL,
    answer_key    TEXT NOT NULL,       -- same key = same question
    status        TEXT NOT NULL,       -- 'active' or 'replaced'
    replaced_by   TEXT,                -- record_id of the newer answer
    step          INTEGER NOT NULL,
    sub_step      TEXT NOT NULL,
    metric        TEXT NOT NULL,
    country       TEXT,
    company       TEXT,
    year          INTEGER NOT NULL,
    kind          TEXT NOT NULL,
    not_found     INTEGER NOT NULL,
    created_at    TEXT NOT NULL,
    data          TEXT NOT NULL        -- the full record as JSON
);
CREATE INDEX IF NOT EXISTS idx_active_key ON records(answer_key, status);
CREATE INDEX IF NOT EXISTS idx_step       ON records(step, sub_step);
CREATE INDEX IF NOT EXISTS idx_metric     ON records(metric);
"""


class StoreError(Exception):
    """Raised when a save would break a store safeguard."""


def answer_key(r: NumberRecord) -> str:
    """
    Fingerprint of *what question this number answers*, ignoring the answer
    itself. Two records with the same key are two answers to one question.
    """
    parts = {
        "metric": r.metric,
        "scope": r.scope.model_dump(),
        "year": r.year,
        "year_type": str(r.year_type),
        "unit_type": str(r.unit_type),
        "currency": r.currency,
        "price_level": str(r.price_level) if r.price_level else None,
    }
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class NumberStore:
    """
    Usage:
        with NumberStore("studies/ip-camera-india/store.sqlite") as store:
            store.save(record)
            prices = store.find(metric="shelf_price", country="India")
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "NumberStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- write
    def save(self, record: NumberRecord, replace: bool = False) -> NumberRecord:
        """
        Save a record. If an active answer to the same question already
        exists, refuse unless replace=True; with replace=True the old answer
        is kept as history and marked as replaced by this one.
        """
        record = NumberRecord.model_validate(record.model_dump())  # re-check
        key = answer_key(record)

        if record.kind == Kind.ESTIMATE and record.inputs:
            missing = [i for i in record.inputs if self.get(i) is None]
            if missing:
                raise StoreError(f"estimate uses inputs that are not in the store: {missing}")

        with self.conn:  # one transaction: all or nothing
            current = self.conn.execute(
                "SELECT record_id FROM records WHERE answer_key=? AND status='active'",
                (key,),
            ).fetchone()
            if current and current["record_id"] == record.record_id:
                raise StoreError("this record is already saved; create a new record to change it")
            if current and not replace:
                raise StoreError(
                    f"an answer to this question already exists ({current['record_id']}); "
                    "use replace=True to supersede it"
                )
            if current:
                self.conn.execute(
                    "UPDATE records SET status='replaced', replaced_by=? WHERE record_id=?",
                    (record.record_id, current["record_id"]),
                )
            self.conn.execute(
                """INSERT INTO records (record_id, study_id, answer_key, status, replaced_by,
                       step, sub_step, metric, country, company, year, kind, not_found,
                       created_at, data)
                   VALUES (?, ?, ?, 'active', NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record.record_id, record.study_id, key,
                    record.step, record.sub_step, record.metric,
                    record.scope.country, record.scope.company,
                    record.year, str(record.kind), int(record.not_found),
                    record.created_at.isoformat(), record.model_dump_json(),
                ),
            )
        return record

    # ----------------------------------------------------------------- read
    def get(self, record_id: str) -> Optional[NumberRecord]:
        """Any record by id, active or replaced."""
        row = self.conn.execute("SELECT data FROM records WHERE record_id=?", (record_id,)).fetchone()
        return NumberRecord.model_validate_json(row["data"]) if row else None

    def find(
        self,
        step: Optional[int] = None,
        sub_step: Optional[str] = None,
        metric: Optional[str] = None,
        country: Optional[str] = None,
        company: Optional[str] = None,
        year: Optional[int] = None,
        include_replaced: bool = False,
    ) -> list[NumberRecord]:
        """Current answers matching every filter given (filters left out match all)."""
        sql = "SELECT data FROM records WHERE 1=1"
        args: list = []
        for col, val in (("step", step), ("sub_step", sub_step), ("metric", metric),
                         ("country", country), ("company", company), ("year", year)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        if not include_replaced:
            sql += " AND status='active'"
        sql += " ORDER BY step, sub_step, metric, created_at"
        return [NumberRecord.model_validate_json(r["data"]) for r in self.conn.execute(sql, args)]

    def current_answer(self, record: NumberRecord) -> Optional[NumberRecord]:
        """The active answer to the same question as `record`, if any."""
        row = self.conn.execute(
            "SELECT data FROM records WHERE answer_key=? AND status='active'",
            (answer_key(record),),
        ).fetchone()
        return NumberRecord.model_validate_json(row["data"]) if row else None

    def history(self, record_id: str) -> list[NumberRecord]:
        """Every answer ever saved to the same question, oldest first."""
        row = self.conn.execute("SELECT answer_key FROM records WHERE record_id=?", (record_id,)).fetchone()
        if not row:
            return []
        rows = self.conn.execute(
            "SELECT data FROM records WHERE answer_key=? ORDER BY created_at", (row["answer_key"],)
        )
        return [NumberRecord.model_validate_json(r["data"]) for r in rows]

    def all_active(self) -> Iterator[NumberRecord]:
        for r in self.conn.execute("SELECT data FROM records WHERE status='active' ORDER BY step, sub_step"):
            yield NumberRecord.model_validate_json(r["data"])

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM records WHERE status='active'").fetchone()[0]