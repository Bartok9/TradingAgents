"""LangGraph checkpoint support for resumable analysis runs.

Per-ticker SQLite databases so concurrent tickers don't contend.

Resume is intentional for interrupted runs (same ticker + date + graph-shape
signature). Completed leftovers and corrupt DBs are not resumed: a finished
thread would stream zero chunks on the CLI path, and a corrupt file would crash
the next run. Wrong-thread state is already isolated by :func:`thread_id`.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.sqlite import SqliteSaver

from tradingagents.dataflows.utils import safe_ticker_component

logger = logging.getLogger(__name__)

CheckpointKind = Literal["interrupted", "completed"]


def _db_path(data_dir: str | Path, ticker: str) -> Path:
    """Return the SQLite checkpoint DB path for a ticker."""
    # Reject ticker values that would escape the checkpoints directory.
    safe = safe_ticker_component(ticker).upper()
    p = Path(data_dir) / "checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{safe}.db"


def purge_checkpoint_db(data_dir: str | Path, ticker: str) -> bool:
    """Delete the per-ticker checkpoint DB file. Returns True if a file was removed."""
    db = _db_path(data_dir, ticker)
    if not db.exists():
        return False
    db.unlink()
    return True


def thread_id(ticker: str, date: str, signature: str = "") -> str:
    """Deterministic thread ID for a ticker+date pair.

    ``signature`` folds in graph-shape-affecting run choices so a resume under a
    different graph can't reuse this checkpoint (#1089); omitting it keeps the
    legacy ID.
    """
    base = f"{ticker.upper()}:{date}"
    if signature:
        base = f"{base}:{signature}"
    return hashlib.sha256(base.encode()).hexdigest()[:16]


@contextmanager
def get_checkpointer(data_dir: str | Path, ticker: str) -> Generator[SqliteSaver, None, None]:
    """Context manager yielding a SqliteSaver backed by a per-ticker DB.

    A corrupt SQLite file is deleted once and replaced with a fresh DB so a
    bad leftover cannot crash the next ``--checkpoint`` run.
    """
    db = _db_path(data_dir, ticker)
    conn = sqlite3.connect(str(db), check_same_thread=False)
    try:
        try:
            saver = SqliteSaver(conn)
            saver.setup()
        except sqlite3.DatabaseError:
            conn.close()
            logger.warning("Corrupt checkpoint DB for %s; purging %s", ticker, db)
            db.unlink(missing_ok=True)
            conn = sqlite3.connect(str(db), check_same_thread=False)
            saver = SqliteSaver(conn)
            saver.setup()
        yield saver
    finally:
        conn.close()


def classify_checkpoint(
    data_dir: str | Path, ticker: str, date: str, signature: str = ""
) -> CheckpointKind | None:
    """Classify the latest checkpoint for ticker+date+signature.

    Returns:
      - ``"interrupted"``: resumable mid-run state (pending next node and/or error)
      - ``"completed"``: finished thread that should not be resumed
      - ``None``: no checkpoint (or unreadable / empty)
    """
    db = _db_path(data_dir, ticker)
    if not db.exists():
        return None
    tid = thread_id(ticker, date, signature)
    try:
        with get_checkpointer(data_dir, ticker) as saver:
            config = {"configurable": {"thread_id": tid}}
            cp = saver.get_tuple(config)
            if cp is None:
                return None
            values = (cp.checkpoint or {}).get("channel_values") or {}
            pending = cp.pending_writes or []
            has_pending_branch = any(
                isinstance(k, str) and k.startswith("branch:to:") for k in values
            )
            has_error = any(len(w) > 1 and w[1] == "__error__" for w in pending)
            if has_pending_branch or has_error:
                return "interrupted"
            if values:
                return "completed"
            return None
    except sqlite3.DatabaseError:
        logger.warning("Unreadable checkpoint for %s on %s; treating as absent", ticker, date)
        return None


def has_checkpoint(data_dir: str | Path, ticker: str, date: str, signature: str = "") -> bool:
    """Check whether a resumable (interrupted) checkpoint exists for ticker+date."""
    return checkpoint_step(data_dir, ticker, date, signature) is not None


def checkpoint_step(data_dir: str | Path, ticker: str, date: str, signature: str = "") -> int | None:
    """Return the step of an interrupted checkpoint, or None if none is resumable.

    Completed leftovers are ignored here so callers that only check
    ``checkpoint_step is not None`` do not treat a finished run as resumable.
    """
    if classify_checkpoint(data_dir, ticker, date, signature) != "interrupted":
        return None
    db = _db_path(data_dir, ticker)
    if not db.exists():
        return None
    tid = thread_id(ticker, date, signature)
    try:
        with get_checkpointer(data_dir, ticker) as saver:
            config = {"configurable": {"thread_id": tid}}
            cp = saver.get_tuple(config)
            if cp is None:
                return None
            return cp.metadata.get("step")
    except sqlite3.DatabaseError:
        return None


def clear_all_checkpoints(data_dir: str | Path) -> int:
    """Remove all checkpoint DBs. Returns number of files deleted."""
    cp_dir = Path(data_dir) / "checkpoints"
    if not cp_dir.exists():
        return 0
    dbs = list(cp_dir.glob("*.db"))
    for db in dbs:
        db.unlink()
    return len(dbs)


def clear_checkpoint(data_dir: str | Path, ticker: str, date: str, signature: str = "") -> None:
    """Remove checkpoint for a specific ticker+date by deleting the thread's rows."""
    db = _db_path(data_dir, ticker)
    if not db.exists():
        return
    tid = thread_id(ticker, date, signature)
    conn = sqlite3.connect(str(db))
    try:
        for table in ("writes", "checkpoints"):
            conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (tid,))
        conn.commit()
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()
