"""Single background thread that runs jobs strictly one at a time (one GPU, one model)."""

import logging
import threading
import time
import traceback

from . import auth, storage, transcribe
from .config import settings

log = logging.getLogger("localscribe.worker")

_wake = threading.Event()
_stop = threading.Event()
_cancel_ids: set[str] = set()
_cancel_lock = threading.Lock()
current_job_id: str | None = None


def notify() -> None:
    _wake.set()


def cancel(job_id: str) -> None:
    with _cancel_lock:
        _cancel_ids.add(job_id)


def _run_job(job: dict) -> None:
    global current_job_id
    job_id = job["id"]
    current_job_id = job_id
    lang = None if job["language"] in (None, "", "auto") else job["language"]
    owner = job["client_id"] or ""
    public_key = None
    if owner.startswith("user:"):
        public_key = auth.public_key(owner[5:])
        if public_key is None:
            log.error("job %s: user %s has no encryption key (deleted?), dropping the job", job_id, owner[5:])
            storage.delete_job(job_id)
            current_job_id = None
            return
    storage.update(job_id, status="processing", started_at=time.time(), progress=0, error=None)
    # with sign-in, file names and texts are private: the log gets only ids and numbers
    shown = job_id if settings.auth_enabled else f"{job_id} {job['filename']!r}"
    log.info("job %s started (lang=%s, %.0f s of audio)", shown, lang or "auto", job["audio_duration"] or 0)
    t0 = time.perf_counter()
    last = [0.0]

    def on_progress(p: float) -> None:
        now = time.perf_counter()
        if now - last[0] > 1.0:
            last[0] = now
            storage.update(job_id, progress=round(p * 100, 1))

    def should_cancel() -> bool:
        with _cancel_lock:
            return job_id in _cancel_ids

    try:
        result = transcribe.transcribe(job["upload_path"], lang, on_progress, should_cancel)
        elapsed = time.perf_counter() - t0
        result["processing_seconds"] = round(elapsed, 2)
        storage.save_result(job_id, result, public_key)
        storage.update(
            job_id,
            status="done",
            progress=100,
            finished_at=time.time(),
            processing_seconds=round(elapsed, 2),
            detected_language=result["language"],
            audio_duration=result["duration"],
        )
        speed = result["duration"] / elapsed if elapsed else 0
        log.info(
            "job %s done: %.1f s of audio in %.1f s (%.1fx realtime), %d segments kept, %d dropped",
            job_id,
            result["duration"],
            elapsed,
            speed,
            len(result["segments"]),
            result["dropped_segments"],
        )
    except transcribe.Cancelled:
        log.info("job %s cancelled", job_id)
        storage.delete_job(job_id)
    except Exception as e:  # noqa: BLE001
        log.error("job %s failed: %s\n%s", job_id, e, traceback.format_exc())
        storage.update(job_id, status="error", error=str(e)[:500], finished_at=time.time())
    finally:
        # the audio is not needed once there is a result (or an error): don't keep a readable copy
        storage.delete_upload(job)
        with _cancel_lock:
            _cancel_ids.discard(job_id)
        current_job_id = None


def _loop() -> None:
    while not _stop.is_set():
        job = storage.next_queued()
        if job is None:
            _wake.wait(timeout=5)
            _wake.clear()
            continue
        _run_job(job)


def _cleanup_loop() -> None:
    while not _stop.is_set():
        try:
            storage.purge_old()
        except Exception:  # noqa: BLE001
            log.exception("cleanup failed")
        _stop.wait(timeout=3600)


def start() -> None:
    n = storage.requeue_interrupted()
    if n:
        log.info("re-queued %d job(s) interrupted by the last shutdown", n)
    threading.Thread(target=_loop, name="transcribe-worker", daemon=True).start()
    threading.Thread(target=_cleanup_loop, name="cleanup", daemon=True).start()


def stop() -> None:
    _stop.set()
    _wake.set()
