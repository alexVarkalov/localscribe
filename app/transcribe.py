"""faster-whisper wrapper: one model instance, VAD, hallucination filtering, TXT/SRT output."""

import logging
import re
import time
import zlib
from collections.abc import Callable

from . import cuda_dlls  # noqa: F401  (registers the CUDA DLLs: must run before faster_whisper is imported)

# isort: split
from faster_whisper import WhisperModel

from .config import settings

log = logging.getLogger("localscribe.transcribe")

_model: WhisperModel | None = None


class Cancelled(Exception):
    pass


def load_model() -> WhisperModel:
    global _model
    if _model is None:
        t0 = time.perf_counter()
        log.info("loading model %s on %s (%s)...", settings.model_name, settings.device, settings.compute_type)
        kwargs = dict(
            device=settings.device, compute_type=settings.compute_type, download_root=str(settings.download_dir)
        )
        try:  # use the local copy first so startup does not depend on Hugging Face being reachable
            _model = WhisperModel(settings.model_name, local_files_only=True, **kwargs)
        except Exception as e:  # noqa: BLE001  (not downloaded yet)
            log.info("model not in local cache (%s); downloading from Hugging Face...", type(e).__name__)
            _model = WhisperModel(settings.model_name, **kwargs)
        log.info(
            "model loaded in %.1fs: device=%s compute_type=%s",
            time.perf_counter() - t0,
            _model.model.device,
            _model.model.compute_type,
        )
    return _model


_norm_re = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize(text: str) -> str:
    text = text.lower().replace("\u0451", "\u0435")  # Cyrillic yo -> ye: the same word either way
    text = _norm_re.sub(" ", text)
    return " ".join(text.split())


_contains = [_normalize(p) for p in settings.hallucination_contains if p.strip()]
_exact = {_normalize(p) for p in settings.hallucination_exact if p.strip()}


def drop_reason(seg) -> str | None:
    """Why this segment should be dropped, or None to keep it."""
    norm = _normalize(seg.text)
    if not norm:
        return "empty"
    if norm in _exact:
        return "stop-list (exact)"
    for p in _contains:
        if p in norm:
            return f"stop-list ({p!r})"
    if seg.no_speech_prob > settings.drop_no_speech_prob and seg.avg_logprob < settings.drop_avg_logprob:
        return f"no_speech_prob={seg.no_speech_prob:.2f} avg_logprob={seg.avg_logprob:.2f}"
    # Whisper's own compression_ratio is per 30 s window and would take real speech down with a loop,
    # so measure repetitiveness of this segment's text only.
    ratio = _self_compression_ratio(seg.text)
    if ratio > settings.drop_compression_ratio:
        return f"repetitive text (compression_ratio={ratio:.2f})"
    return None


def _self_compression_ratio(text: str) -> float:
    data = text.strip().encode("utf-8")
    if len(data) < 60:  # too short to judge
        return 0.0
    return len(data) / len(zlib.compress(data))


def transcribe(
    path: str,
    language: str | None,
    on_progress: Callable[[float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict:
    model = load_model()
    segments_iter, info = model.transcribe(
        path,
        language=language,
        task="transcribe",
        beam_size=settings.beam_size,
        vad_filter=True,
        vad_parameters=settings.vad_parameters,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    )
    kept, dropped = [], 0
    for seg in segments_iter:
        if should_cancel and should_cancel():
            raise Cancelled()
        reason = drop_reason(seg)
        if reason:
            dropped += 1
            if settings.auth_enabled:  # texts are private: log where and why, not what
                log.info("dropped segment [%.1f-%.1f]: %s", seg.start, seg.end, reason)
            else:
                log.info("dropped segment [%.1f-%.1f] %r: %s", seg.start, seg.end, seg.text.strip(), reason)
        else:
            kept.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
        if on_progress and info.duration:
            on_progress(min(seg.end / info.duration, 0.999))
    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration": info.duration,
        "duration_after_vad": info.duration_after_vad,
        "dropped_segments": dropped,
        "segments": kept,
    }


def to_txt(result: dict) -> str:
    return "\n".join(s["text"] for s in result["segments"]) + "\n"


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(result: dict) -> str:
    blocks = [f"{i}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{s['text']}\n" for i, s in enumerate(result["segments"], 1)]
    return "\n".join(blocks)
