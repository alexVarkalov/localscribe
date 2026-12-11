"""Shared test setup. Nothing here needs a GPU, a Whisper model or the network.

The app reads its config at import time, so a throwaway config.toml (with its own data folder and log)
is put in place before any `app` module is imported.
"""

import os
import shutil
import tempfile
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="localscribe-tests-"))
BASE_CONFIG = (
    (ROOT / "config.example.toml")
    .read_text(encoding="utf-8")
    .replace('data_dir = "data"', f"data_dir = '{TMP / 'data'}'")
    .replace('file = "logs/localscribe.log"', f"file = '{TMP / 'test.log'}'")
)
CONFIG = TMP / "config.toml"
CONFIG.write_text(BASE_CONFIG, encoding="utf-8")
os.environ["LOCALSCRIBE_CONFIG"] = str(CONFIG)

from app import __main__ as entry  # noqa: E402  (after the config is in place)
from app import auth, storage, transcribe, worker  # noqa: E402
from app.config import settings  # noqa: E402

entry.setup_logging()  # the real log file, so tests can check what ends up in it

SPOKEN = "Secret meeting about the quarterly budget"


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(TMP, ignore_errors=True)


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Every test starts with no users, no jobs and sign-in on."""
    CONFIG.write_text(BASE_CONFIG, encoding="utf-8")
    auth._invalidate()
    for job in storage.list_jobs(None, limit=10_000):
        storage.delete_job(job["id"])
    monkeypatch.setattr(settings, "auth_enabled", True)
    yield


@pytest.fixture
def fake_whisper(monkeypatch):
    """Replace recognition with a fixed result; the rest of the pipeline (encryption, storage) is real."""

    def fake_transcribe(path, language, on_progress=None, should_cancel=None):
        assert Path(path).exists(), "the upload must still be there while it is transcribed"
        return {
            "language": language or "en",
            "language_probability": 1.0,
            "duration": 1.0,
            "duration_after_vad": 1.0,
            "dropped_segments": 0,
            "segments": [{"start": 0.0, "end": 1.0, "text": SPOKEN}],
        }

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)


def make_wav(path: Path, seconds: float = 1.0) -> Path:
    """A short silent WAV that PyAV can open."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return path


def run_queue() -> None:
    """Process all queued jobs synchronously, the way the background worker would."""
    while (job := storage.next_queued()) is not None:
        worker._run_job(job)
