import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs, quote

import av
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from . import auth, crypto, storage, transcribe, worker
from .config import listen_host, settings

log = logging.getLogger("localscribe.web")
STATIC = Path(__file__).parent / "static"
LANGS = {"ru", "en", "pl", "auto"}
CLIENT_COOKIE = "ls_client"  # only without sign-in: tells browsers apart
COOKIE_AGE = 365 * 86400


@asynccontextmanager
async def lifespan(app: FastAPI):
    transcribe.load_model()  # once at startup; fails loudly if the GPU/model is broken
    worker.start()
    log.info(
        "listening on http://%s:%s (sign-in %s)",
        listen_host(settings),
        settings.port,
        f"on, users: {', '.join(auth.users())}" if settings.auth_enabled else "OFF",
    )
    yield
    worker.stop()


app = FastAPI(title="LocalScribe", lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ApiError(HTTPException):
    """An error the page shows to the user: `code` + `params` pick the translated message
    (static/locales/*.json, key "err.<code>"); `detail` is the English fallback."""

    def __init__(self, status: int, code: str, message: str, **params):
        super().__init__(status, message)
        self.code, self.params = code, params


@app.exception_handler(ApiError)
async def api_error(request: Request, exc: ApiError):
    return JSONResponse({"detail": exc.detail, "code": exc.code, "params": exc.params}, status_code=exc.status_code)


def _client(request: Request) -> str:
    return request.client.host if request.client else "?"


@app.middleware("http")
async def auth_and_owner(request: Request, call_next):
    """Sets request.state.owner: 'user:NAME' when signed in, or a per-browser id when sign-in is off."""
    path = request.url.path
    new_client = None
    if settings.auth_enabled:
        user = auth.user_from_cookie(request.cookies.get(auth.COOKIE, ""))
        key = auth.key_from_cookie(user, request.cookies.get(auth.KEY_COOKIE, "")) if user else None
        if key is None:  # a session without the unlocked key (e.g. from before encryption) must sign in again
            user = None
        public = path in ("/login", "/favicon.ico") or path.startswith("/static/")  # page assets, no data
        if user is None and not public:
            if path.startswith("/api/"):
                return JSONResponse({"detail": "auth required"}, status_code=401)
            return RedirectResponse("/login", status_code=303)
        request.state.user = user
        request.state.key = key
        request.state.owner = f"user:{user}" if user else None
    else:
        request.state.user = None
        request.state.key = None
        client_id = request.cookies.get(CLIENT_COOKIE)
        if not client_id:
            client_id = new_client = uuid.uuid4().hex
        request.state.owner = client_id
    response = await call_next(request)
    if new_client:
        response.set_cookie(CLIENT_COOKIE, new_client, max_age=COOKIE_AGE, httponly=True, samesite="lax")
    return response


# ---------- pages ----------


@app.get("/login", response_class=HTMLResponse)
def login_page():
    if not settings.auth_enabled:
        return RedirectResponse("/", status_code=303)
    return FileResponse(STATIC / "login.html")


@app.post("/login")
async def login(request: Request):
    form = parse_qs((await request.body()).decode("utf-8", "replace"))
    name = form.get("name", [""])[0]
    password = form.get("password", [""])[0]
    ok = await run_in_threadpool(auth.login, name, password)  # scrypt is slow on purpose
    if ok:
        user, key = ok
        resp = RedirectResponse("/", status_code=303)
        for cname, value in auth.make_cookies(user, key).items():
            resp.set_cookie(cname, value, max_age=auth.SESSION_S, httponly=True, samesite="lax")
        log.info("login ok: %s from %s", user, _client(request))
        return resp
    log.warning("failed login for %r from %s", name[:40], _client(request))
    await asyncio.sleep(1)  # slow down guessing
    return RedirectResponse("/login?error=1", status_code=303)


@app.post("/logout")
def logout():
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie(auth.COOKIE)
    resp.delete_cookie(auth.KEY_COOKIE)
    return resp


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC / "index.html")


# ---------- API ----------


@app.get("/api/config")
def api_config(request: Request):
    return {
        "default_language": settings.default_language,
        "max_upload_mb": settings.max_upload_mb,
        "max_duration_minutes": settings.max_duration_minutes,
        "allowed_extensions": settings.allowed_extensions,
        "retention_days": settings.retention_days,
        "auth_enabled": settings.auth_enabled,
        "user": request.state.user,
    }


def _filename(request: Request, job: dict) -> str | None:
    """None when the name was sealed to a key this user no longer has (password reset)."""
    try:
        return crypto.open_text(request.state.key, job["filename"])
    except crypto.DecryptError:
        return None


def _public(request: Request, job: dict, queue: list[str]) -> dict:
    out = {"filename": _filename(request, job)}
    out |= {
        k: job[k]
        for k in (
            "id",
            "size_bytes",
            "language",
            "status",
            "progress",
            "audio_duration",
            "detected_language",
            "processing_seconds",
            "error",
            "created_at",
            "started_at",
            "finished_at",
        )
    }
    if job["status"] == "queued" and job["id"] in queue:
        # 1 = next in line; +1 if something is being processed right now
        out["queue_position"] = queue.index(job["id"]) + 1 + (1 if worker.current_job_id else 0)
    return out


@app.get("/api/jobs")
def api_jobs(request: Request, all: bool = False):
    queue = storage.queued_ids()
    # With sign-in everyone sees only their own jobs; "all" is only for the no-sign-in mode.
    show_all = all and not settings.auth_enabled
    jobs = storage.list_jobs(None if show_all else request.state.owner)
    return {
        "jobs": [_public(request, j, queue) for j in jobs],
        "queue_length": len(queue),
        "busy": worker.current_job_id is not None,
    }


@app.put("/api/jobs")
async def api_upload(request: Request, filename: str, language: str = ""):
    language = language or settings.default_language
    if language not in LANGS:
        raise ApiError(400, "bad_language", f"Unknown language: {language}", language=language)
    filename = Path(filename).name[:200] or "audio"
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise ApiError(
            400, "bad_format", f".{ext} files are not supported. Allowed: {allowed}", ext=ext, allowed=allowed
        )
    limit = settings.max_upload_mb * 1024 * 1024
    declared = int(request.headers.get("content-length") or 0)
    too_big = ApiError(
        413, "too_large", f"The file is larger than {settings.max_upload_mb} MB", mb=settings.max_upload_mb
    )
    if declared > limit:
        raise too_big

    job_id = storage.new_id()
    dest = storage.UPLOADS / f"{job_id}.{ext}"
    size = 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise too_big
                f.write(chunk)
        if size == 0:
            raise ApiError(400, "empty", "The file is empty")
        duration = _probe_duration(dest)
        if duration is not None and duration > settings.max_duration_minutes * 60:
            raise ApiError(
                400,
                "too_long",
                f"The recording is longer than {settings.max_duration_minutes:g} min ({duration / 60:.0f} min)",
                max=f"{settings.max_duration_minutes:g}",
                actual=f"{duration / 60:.0f}",
            )
    except BaseException:
        dest.unlink(missing_ok=True)
        raise

    stored_name = filename
    if request.state.user:  # the file name is private too: sealed to the owner's key like the text
        stored_name = crypto.seal_text(auth.public_key(request.state.user), filename)
    storage.create_job(job_id, request.state.owner, stored_name, dest, size, language, duration)
    worker.notify()
    log.info(
        "job %s queued: %s%.1f MB, %s, by %s from %s",
        job_id,
        "" if request.state.user else f"{filename!r}, ",
        size / 1e6,
        language,
        request.state.user or "-",
        _client(request),
    )
    return {"id": job_id}


def _probe_duration(path: Path) -> float | None:
    try:
        with av.open(str(path)) as c:
            if not any(s.type == "audio" for s in c.streams):
                raise ApiError(400, "no_audio", "The file has no audio track")
            if c.duration:
                return c.duration / 1_000_000
            a = next(s for s in c.streams if s.type == "audio")
            if a.duration and a.time_base:
                return float(a.duration * a.time_base)
    except ApiError:
        raise
    except Exception as e:  # noqa: BLE001
        log.info("probe failed for %s: %s", path.name, e)
        msg = "Cannot read the file as audio or video (damaged, or not a media file)"
        raise ApiError(400, "unreadable", msg) from None
    return None


def _job_or_404(request: Request, job_id: str) -> dict:
    job = storage.get(job_id)
    # other users' jobs look exactly like missing ones
    if not job or (settings.auth_enabled and job["client_id"] != request.state.owner):
        raise ApiError(404, "not_found", "Job not found")
    return job


@app.get("/api/jobs/{job_id}")
def api_job(request: Request, job_id: str):
    job = _job_or_404(request, job_id)
    out = _public(request, job, storage.queued_ids())
    if job["status"] == "done":
        result = _result(request, job_id)
        if result:
            # the page shows segments; word timestamps only serve the paragraphs, so they stay on the server
            segments = [{k: v for k, v in s.items() if k != "words"} for s in result["segments"]]
            result = {**result, "segments": segments, "text": transcribe.to_txt(result)}
        out["result"] = result
    return out


def _result(request: Request, job_id: str) -> dict | None:
    try:
        return storage.load_result(job_id, request.state.key)
    except crypto.DecryptError:
        msg = "This text is encrypted with an old key (the password was reset) and cannot be read"
        raise ApiError(409, "locked", msg) from None


@app.get("/api/jobs/{job_id}/download.{fmt}")
def api_download(request: Request, job_id: str, fmt: str):
    job = _job_or_404(request, job_id)
    result = _result(request, job_id) if job["status"] == "done" else None
    if result is None:
        raise ApiError(409, "not_ready", "The result is not ready yet")
    if fmt == "txt":
        body = transcribe.to_txt(result)
    elif fmt == "srt":
        body = transcribe.to_srt(result)
    else:
        raise HTTPException(404)
    name = f"{Path(_filename(request, job) or job_id).stem}.{fmt}"
    return Response(
        ("﻿" + body).encode("utf-8"),  # BOM so Windows Notepad opens Cyrillic correctly
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"},
    )


@app.delete("/api/jobs/{job_id}")
def api_delete(request: Request, job_id: str):
    job = _job_or_404(request, job_id)
    if job["status"] == "processing":
        worker.cancel(job_id)  # worker deletes it once it notices
        return {"ok": True, "cancelling": True}
    storage.delete_job(job_id)
    log.info("job %s deleted by %s", job_id, request.state.user or "-")
    return {"ok": True}


@app.get("/api/health")
def health():
    m = transcribe.load_model()
    return {
        "ok": True,
        "device": m.model.device,
        "compute_type": m.model.compute_type,
        "busy": worker.current_job_id is not None,
        "queue_length": len(storage.queued_ids()),
    }
