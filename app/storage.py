"""Jobs live in SQLite (data/jobs.db); uploads in data/uploads, results in data/results.
Everything survives restarts; old jobs are purged by purge_old()."""

import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from . import crypto
from .config import settings

log = logging.getLogger("localscribe.storage")

DATA = settings.data_dir
UPLOADS = DATA / "uploads"
RESULTS = DATA / "results"
for d in (DATA, UPLOADS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()
_db = sqlite3.connect(DATA / "jobs.db", check_same_thread=False, isolation_level=None)
_db.row_factory = sqlite3.Row
_db.execute("PRAGMA journal_mode=WAL")
_db.execute(
    """CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        client_id TEXT,                -- owner: "user:NAME" with sign-in, a browser id without
        filename TEXT NOT NULL,
        upload_path TEXT NOT NULL,
        size_bytes INTEGER,
        language TEXT,
        status TEXT NOT NULL,          -- queued | processing | done | error | cancelled
        progress REAL DEFAULT 0,
        audio_duration REAL,
        detected_language TEXT,
        processing_seconds REAL,
        error TEXT,
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL
    )"""
)

COLUMNS = {r[1] for r in _db.execute("PRAGMA table_info(jobs)")}


def _q(sql: str, args: tuple = ()) -> list[dict]:
    with _lock:
        return [dict(r) for r in _db.execute(sql, args).fetchall()]


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def create_job(
    job_id: str,
    client_id: str,
    filename: str,
    upload_path: Path,
    size: int,
    language: str,
    audio_duration: float | None,
) -> None:
    with _lock:
        _db.execute(
            "INSERT INTO jobs (id, client_id, filename, upload_path, size_bytes, language, status,"
            " audio_duration, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, client_id, filename, str(upload_path), size, language, "queued", audio_duration, time.time()),
        )


def update(job_id: str, **fields) -> None:
    bad = set(fields) - COLUMNS
    if bad:
        raise ValueError(f"unknown columns {bad}")
    sets = ", ".join(f"{k}=?" for k in fields)
    with _lock:
        _db.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))


def get(job_id: str) -> dict | None:
    rows = _q("SELECT * FROM jobs WHERE id=?", (job_id,))
    return rows[0] if rows else None


def list_jobs(client_id: str | None, limit: int = 100) -> list[dict]:
    if client_id:
        return _q("SELECT * FROM jobs WHERE client_id=? ORDER BY created_at DESC LIMIT ?", (client_id, limit))
    return _q("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))


def queued_ids() -> list[str]:
    """Queued job ids in processing order (oldest first)."""
    return [r["id"] for r in _q("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at")]


def next_queued() -> dict | None:
    rows = _q("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1")
    return rows[0] if rows else None


def requeue_interrupted() -> int:
    """Jobs that were 'processing' when the server stopped go back to the queue."""
    with _lock:
        cur = _db.execute("UPDATE jobs SET status='queued', progress=0, started_at=NULL WHERE status='processing'")
        return cur.rowcount


def result_paths(job_id: str) -> tuple[Path, Path]:
    """(encrypted, plain): results of signed-in users are sealed to their key, others are plain JSON."""
    return RESULTS / f"{job_id}.enc", RESULTS / f"{job_id}.json"


def save_result(job_id: str, result: dict, public_key: str | None) -> None:
    data = json.dumps(result, ensure_ascii=False).encode("utf-8")
    enc, plain = result_paths(job_id)
    dest = enc if public_key else plain
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(crypto.seal(public_key, data) if public_key else data)
    tmp.replace(dest)


def load_result(job_id: str, private_key: bytes | None) -> dict | None:
    """Raises crypto.DecryptError if the result is encrypted and the key does not open it."""
    enc, plain = result_paths(job_id)
    if enc.exists():
        if private_key is None:
            raise crypto.DecryptError("no key")
        return json.loads(crypto.open_sealed(private_key, enc.read_bytes()))
    return json.loads(plain.read_text(encoding="utf-8")) if plain.exists() else None


def delete_upload(job: dict) -> None:
    try:
        Path(job["upload_path"]).unlink(missing_ok=True)
    except OSError as e:
        log.warning("could not delete upload of job %s: %s", job["id"], e)


def delete_job(job_id: str) -> None:
    job = get(job_id)
    if not job:
        return
    for p in (Path(job["upload_path"]), *result_paths(job_id)):
        try:
            p.unlink(missing_ok=True)
        except OSError as e:  # file may still be open on Windows; purge_old retries later
            log.warning("could not delete %s: %s", p, e)
    with _lock:
        _db.execute("DELETE FROM jobs WHERE id=?", (job_id,))


def purge_old() -> int:
    cutoff = time.time() - settings.retention_days * 86400
    old = _q("SELECT id FROM jobs WHERE created_at < ? AND status != 'processing'", (cutoff,))
    for r in old:
        delete_job(r["id"])
    # Orphan files (e.g. failed uploads) older than the cutoff.
    known = {r["id"] for r in _q("SELECT id FROM jobs")}
    for folder in (UPLOADS, RESULTS):
        for f in folder.iterdir():
            if f.stem.split(".")[0] not in known and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
    if old:
        log.info("purged %d jobs older than %s days", len(old), settings.retention_days)
    return len(old)
