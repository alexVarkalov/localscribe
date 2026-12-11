"""Web API: sign-in, per-user isolation, encryption at rest, errors. FastAPI TestClient, no real server."""

import sys

import pytest
from fastapi.testclient import TestClient

from app import __main__ as entry
from app import auth, storage, transcribe
from app.config import settings
from app.main import app

from .conftest import CONFIG, SPOKEN, TMP, make_wav, run_queue

FILENAME = "Budget meeting.wav"


def client(name=None, password=None) -> TestClient:
    c = TestClient(app)
    if name:
        r = c.post("/login", data={"name": name, "password": password}, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/", "sign-in failed"
    return c


def upload(c: TestClient, filename=FILENAME, language="en", body=None):
    if body is None:
        body = make_wav(TMP / "upload.wav").read_bytes()
    return c.put("/api/jobs", params={"filename": filename, "language": language}, content=body)


@pytest.fixture
def two_users():
    auth.create_user("anna", "anna-pass-1")
    auth.create_user("boris", "boris-pass-1")


@pytest.fixture
def anna_job(two_users, fake_whisper):
    c = client("anna", "anna-pass-1")
    job_id = upload(c).json()["id"]
    run_queue()
    return c, job_id


# ---------- sign-in ----------


def test_everything_needs_sign_in(two_users):
    c = client()
    assert c.get("/", follow_redirects=False).headers["location"] == "/login"
    for path in ["/api/config", "/api/jobs", "/api/jobs/x", "/api/jobs/x/download.txt", "/api/health"]:
        assert c.get(path).status_code == 401, path
    assert upload(c).status_code == 401
    # the login page and its assets are public: they hold no data
    for path in ["/login", "/static/i18n.js", "/static/locales/en.json", "/static/locales/ru.json"]:
        assert c.get(path).status_code == 200, path


def test_wrong_password_unknown_user_forged_cookie(two_users):
    c = client()
    for name, pw in [("anna", "nope"), ("ghost", "x")]:
        r = c.post("/login", data={"name": name, "password": pw}, follow_redirects=False)
        assert r.headers["location"] == "/login?error=1"
    c.cookies.set(auth.COOKIE, "anna.9999999999.deadbeef")
    assert c.get("/api/jobs").status_code == 401


def test_name_is_case_insensitive_and_logout(two_users):
    c = client("Anna", "anna-pass-1")
    assert c.get("/api/config").json()["user"] == "anna"
    c.post("/logout")
    assert c.get("/api/config").status_code == 401


def test_session_without_unlocked_key_must_sign_in_again(two_users):
    c = client("anna", "anna-pass-1")
    c.cookies.delete(auth.KEY_COOKIE)
    assert c.get("/api/jobs").status_code == 401


def test_user_from_before_encryption_gets_keys_at_sign_in():
    auth._write_user("old", {"password": auth.hash_password("old-pass-1")})
    assert not auth.users()["old"]["private_key"]
    client("old", "old-pass-1")
    assert auth.users()["old"]["public_key"] and auth.users()["old"]["private_key"]


# ---------- isolation ----------


def test_users_see_only_their_own_jobs(anna_job):
    anna, job_id = anna_job
    boris = client("boris", "boris-pass-1")
    assert [j["filename"] for j in anna.get("/api/jobs").json()["jobs"]] == [FILENAME]
    assert boris.get("/api/jobs").json()["jobs"] == []
    assert boris.get("/api/jobs?all=true").json()["jobs"] == []  # "all" means nothing with sign-in
    for r in [
        boris.get(f"/api/jobs/{job_id}"),
        boris.get(f"/api/jobs/{job_id}/download.txt"),
        boris.delete(f"/api/jobs/{job_id}"),
    ]:
        assert r.status_code == 404 and r.json()["code"] == "not_found"
    assert storage.get(job_id) is not None  # boris's delete did nothing


def test_owner_reads_text_and_downloads(anna_job):
    anna, job_id = anna_job
    job = anna.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done" and job["result"]["segments"][0]["text"] == SPOKEN
    txt = anna.get(f"/api/jobs/{job_id}/download.txt")
    assert SPOKEN in txt.content.decode("utf-8-sig")
    assert "Budget%20meeting.txt" in txt.headers["content-disposition"]
    srt = anna.get(f"/api/jobs/{job_id}/download.srt").content.decode("utf-8-sig")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\n" + SPOKEN)


# ---------- encryption at rest ----------


def test_nothing_readable_on_disk(anna_job):
    _, job_id = anna_job
    enc, plain = storage.result_paths(job_id)
    assert enc.exists() and not plain.exists()
    assert not list(storage.UPLOADS.iterdir()), "the audio must be deleted after transcription"
    secret_bits = [SPOKEN.encode(), b"Budget meeting", b"quarterly"]
    files = [enc, storage.DATA / "jobs.db", settings.log_file, CONFIG]
    for f in files:
        data = f.read_bytes()
        for bit in secret_bits:
            assert bit not in data, f"{bit!r} readable in {f.name}"


def test_password_change_keeps_texts_and_ends_sessions(anna_job):
    anna, job_id = anna_job
    assert auth.change_password("anna", "anna-pass-1", "anna-pass-2")
    assert anna.get("/api/jobs").status_code == 401
    again = client("anna", "anna-pass-2")
    assert again.get(f"/api/jobs/{job_id}").json()["result"]["segments"][0]["text"] == SPOKEN


def test_password_reset_makes_old_texts_unreadable(anna_job):
    _, job_id = anna_job
    auth.create_user("anna", "anna-pass-3")  # reset without the old password: new keys
    anna = client("anna", "anna-pass-3")
    assert anna.get("/api/jobs").json()["jobs"][0]["filename"] is None
    r = anna.get(f"/api/jobs/{job_id}")
    assert r.status_code == 409 and r.json()["code"] == "locked"


def test_deleted_user_is_signed_out(anna_job):
    anna, _ = anna_job
    assert auth.delete_user("anna")
    assert anna.get("/api/jobs").status_code == 401


# ---------- uploads and errors ----------


@pytest.mark.parametrize(
    ("filename", "language", "body", "status", "code"),
    [
        ("notes.txt", "en", None, 400, "bad_format"),
        ("x.mp3", "en", b"not audio at all", 400, "unreadable"),
        ("x.wav", "de", None, 400, "bad_language"),
        ("x.wav", "en", b"", 400, "empty"),
    ],
)
def test_upload_errors_have_codes(two_users, filename, language, body, status, code):
    c = client("anna", "anna-pass-1")
    r = upload(c, filename, language, body)
    assert r.status_code == status and r.json()["code"] == code, r.text
    assert "detail" in r.json() and "params" in r.json()
    assert not list(storage.UPLOADS.iterdir()), "a rejected upload must not stay on disk"


def test_too_long_recording_is_rejected(two_users, monkeypatch):
    monkeypatch.setattr(settings, "max_duration_minutes", 0.01)  # 0.6 s
    r = upload(client("anna", "anna-pass-1"), body=make_wav(TMP / "long.wav", seconds=2).read_bytes())
    assert r.status_code == 400 and r.json()["code"] == "too_long"


def test_queue_positions(two_users, fake_whisper):
    c = client("anna", "anna-pass-1")
    first, second = upload(c).json()["id"], upload(c).json()["id"]
    jobs = {j["id"]: j for j in c.get("/api/jobs").json()["jobs"]}
    assert (jobs[first]["queue_position"], jobs[second]["queue_position"]) == (1, 2)
    run_queue()
    assert all(j["status"] == "done" for j in c.get("/api/jobs").json()["jobs"])


# ---------- without sign-in ----------


def test_without_sign_in_each_browser_has_its_own_list(fake_whisper, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", False)
    a, b = TestClient(app), TestClient(app)
    upload(a)
    run_queue()
    assert len(a.get("/api/jobs").json()["jobs"]) == 1
    assert b.get("/api/jobs").json()["jobs"] == []
    assert len(b.get("/api/jobs?all=true").json()["jobs"]) == 1
    enc, plain = storage.result_paths(a.get("/api/jobs").json()["jobs"][0]["id"])
    assert plain.exists() and not enc.exists()  # no user, no key: stored as plain JSON


def test_listen_host_without_sign_in(monkeypatch):
    from app.config import listen_host

    monkeypatch.setattr(settings, "host", "0.0.0.0")
    assert listen_host(settings) == "0.0.0.0"  # sign-in on
    monkeypatch.setattr(settings, "auth_enabled", False)
    assert listen_host(settings) == "127.0.0.1"
    monkeypatch.setattr(settings, "lan_without_sign_in", True)
    assert listen_host(settings) == "0.0.0.0"


def test_refuses_to_start_with_sign_in_and_no_users(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app"])
    with pytest.raises(SystemExit) as e:
        entry.main()
    assert e.value.code == 2


def test_refuses_to_start_twice(monkeypatch):
    import socket

    auth.create_user("anna", "anna-pass-1")
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setattr(settings, "host", "127.0.0.1")
        monkeypatch.setattr(settings, "port", taken.getsockname()[1])
        monkeypatch.setattr(sys, "argv", ["app"])
        with pytest.raises(SystemExit) as e:
            entry.main()
    assert e.value.code == 3
    assert "already in use" in settings.log_file.read_text(encoding="utf-8")


def test_page_gets_paragraphs_but_not_word_timestamps(two_users, monkeypatch):
    words = [[0.0, 0.5, " Hello"], [0.5, 1.0, " there."], [60.0, 60.5, " After"], [60.5, 61.0, " a while."]]
    segment = {"start": 0.0, "end": 61.0, "text": "Hello there. After a while.", "words": words}
    result = {
        "language": "en",
        "language_probability": 1.0,
        "duration": 61.0,
        "duration_after_vad": 2.0,
        "dropped_segments": 0,
        "segments": [segment],
    }
    monkeypatch.setattr(transcribe, "transcribe", lambda *a, **k: result)
    c = client("anna", "anna-pass-1")
    job_id = upload(c).json()["id"]
    run_queue()
    got = c.get(f"/api/jobs/{job_id}").json()["result"]
    assert "words" not in got["segments"][0]
    assert got["text"] == "Hello there.\n\nAfter a while.\n"
    assert c.get(f"/api/jobs/{job_id}/download.txt").content.decode("utf-8-sig") == got["text"]
