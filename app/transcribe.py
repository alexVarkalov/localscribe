"""faster-whisper wrapper: one model instance, VAD, hallucination filtering, TXT/SRT output."""

import logging
import re
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass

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
    # glossary, only when set: with both empty, recognition is exactly as before
    hints = {k: v for k, v in (("hotwords", settings.hotwords), ("initial_prompt", settings.initial_prompt)) if v}
    log.info(
        "glossary: hotwords %s, initial_prompt %s; word timestamps %s",
        f"{len(settings.hotwords)} chars" if settings.hotwords else "off",
        f"{len(settings.initial_prompt)} chars" if settings.initial_prompt else "off",
        "on" if settings.split_on_word_gaps else "off",
    )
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
        word_timestamps=settings.split_on_word_gaps,
        **hints,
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
            item = {"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()}
            if seg.words:  # [start, end, text]: the text keeps Whisper's leading space
                item["words"] = [[round(float(w.start), 2), round(float(w.end), 2), w.word] for w in seg.words]
            kept.append(item)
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


SENTENCE_END = (".", "?", "!", "\u2026")  # the last one is the ellipsis character
CLOSING = "\"')]\u00bb\u201d"  # quotes and brackets that may follow the end of a sentence


def _ends_sentence(text: str) -> bool:
    return text.rstrip().rstrip(CLOSING).endswith(SENTENCE_END)


@dataclass
class Piece:
    """A run of speech without a long pause inside: a whole segment, or part of one cut at a pause between words."""

    start: float
    end: float
    text: str
    words: list | None = None  # [start, end, text] when known


def _from_words(words: list) -> Piece:
    return Piece(words[0][0], words[-1][1], "".join(w[2] for w in words).strip(), words)


def _pieces(segments: list[dict], gap: float) -> list[Piece]:
    """Segments as pieces. A segment that has word timestamps is cut where a pause between two words is at least
    `gap`: Whisper's segment boundaries hide such pauses (a segment can span the cut-out silence, and its end
    is often moved onto the next speech), the words keep the real ones."""
    out = []
    for seg in segments:
        words = seg.get("words")
        if not words:
            if seg["text"].strip():
                out.append(Piece(seg["start"], seg["end"], seg["text"].strip()))
            continue
        run = [words[0]]
        for w in words[1:]:
            if w[0] - run[-1][1] >= gap:
                out.append(_from_words(run))
                run = []
            run.append(w)
        out.append(_from_words(run))
    return _fix_edge_words([p for p in out if p.text], gap)


def _starts_lower(text: str) -> bool:
    m = FIRST_WORD.match(text)
    return bool(m) and m.group(2)[0].islower()


def _fix_edge_words(pieces: list[Piece], gap: float) -> list[Piece]:
    """Move up to two words across a pause when punctuation says they are on the wrong side.

    faster-whisper puts a word that straddles two pieces of speech joined by VAD wholly on one side (by its
    midpoint), so a sentence can end up cut as "... that is all. Good" / "afternoon. This is ...". When the text
    before the pause does not end a sentence and the text after it starts in lower case, the few words between
    the nearest sentence end and the pause are moved to the side they belong to. Their own timestamps are the
    wrong ones, so the pause keeps its place: the moved words take the time of the side they join.
    """
    out: list[Piece] = []
    for piece in pieces:
        prev = out[-1] if out else None
        if (
            prev
            and prev.words
            and piece.words
            and piece.start - prev.end >= gap
            and not _ends_sentence(prev.text)
            and _starts_lower(piece.text)
        ):
            tail = 0  # words of prev after its last sentence end
            while tail < len(prev.words) and not _ends_sentence(prev.words[-tail - 1][2]):
                tail += 1
            head = 0  # words of piece up to and including its first sentence end
            while head < len(piece.words) and not _ends_sentence(piece.words[head][2]):
                head += 1
            head += 1
            if tail <= 2:
                moved, kept = prev.words[len(prev.words) - tail :], prev.words[: len(prev.words) - tail]
                start = piece.start
                piece = _from_words(moved + piece.words)
                piece.start = start
                if kept:
                    out[-1] = _from_words(kept)
                else:
                    out.pop()
            elif head <= 2 and head <= len(piece.words):
                out[-1] = _from_words(prev.words + piece.words[:head])
                out[-1].end = prev.end
                if head == len(piece.words):
                    continue
                piece = _from_words(piece.words[head:])
        out.append(piece)
    return out


def _size(pieces: list[Piece]) -> int:
    return sum(len(p.text) for p in pieces) + max(len(pieces) - 1, 0)


def _cut(pieces: list[Piece], next_start: float, max_chars: int) -> int:
    """How many pieces to put into the paragraph being closed. Only cuts that keep at least half the limit count,
    so no tiny paragraphs. Among them: the last sentence end; without one, the biggest pause after a piece."""
    cuts = [k for k in range(1, len(pieces) + 1) if _size(pieces[:k]) >= max_chars / 2] or [len(pieces)]
    sentence = [k for k in cuts if _ends_sentence(pieces[k - 1].text)]
    if sentence:
        return sentence[-1]

    def pause_after(k: int) -> float:
        return (pieces[k].start if k < len(pieces) else next_start) - pieces[k - 1].end

    return max(cuts, key=lambda k: (pause_after(k), k))


def _limit(group: list[Piece], max_chars: int) -> list[list[Piece]]:
    """Split a paragraph so that no part is longer than max_chars (unless a single piece already is)."""
    out: list[list[Piece]] = []
    current: list[Piece] = []
    for piece in group:
        while current and _size([*current, piece]) > max_chars:
            k = _cut(current, piece.start, max_chars)
            out.append(current[:k])
            current = current[k:]
        current.append(piece)
    if current:
        out.append(current)
    return out


FIRST_WORD = re.compile(r"(\W*)(\w+)(.*)", re.S)


NAME_INSIDE = re.compile(r"[\w,;:\-\u2014] +([A-Z\u0410-\u042f\u0401]\w*)")  # a capitalized word after a word


def known_names(segments: list[dict], hotwords: str = "") -> set[str]:
    """Words that stay capitalized: those Whisper capitalized in the middle of a phrase somewhere in the
    recording (Warsaw, Kafka), and the capitalized terms of the glossary."""
    names = {m.group(1) for seg in segments for m in NAME_INSIDE.finditer(seg["text"])}
    names |= {w for w in re.findall(r"\w+", hotwords) if w[0].isupper()}
    return names


def _continue_sentence(text: str, names: set[str] = frozenset()) -> str:
    """Lower-case the first letter of a piece that continues the previous one's sentence (Whisper capitalizes
    each segment). Kept: all-caps words (REST, API), words with capitals inside (PostgreSQL), English "I",
    and known names (see known_names)."""
    m = FIRST_WORD.match(text)
    if not m:
        return text
    lead, word, rest = m.groups()
    if not word[0].isupper() or word == "I" or any(c.isupper() for c in word[1:]) or word in names:
        return text  # already lower-case, English "I", an acronym, a name like PostgreSQL, or a known name
    return lead + word[0].lower() + word[1:] + rest


def _join(pieces: list[Piece], names: set[str] = frozenset()) -> str:
    text = pieces[0].text
    for prev, piece in zip(pieces, pieces[1:], strict=False):
        text += " " + (piece.text if _ends_sentence(prev.text) else _continue_sentence(piece.text, names))
    return text


def breaks_paragraph(prev: Piece, piece: Piece, gap: float, mid_gap: float) -> bool:
    """Whether the pause between two pieces starts a new paragraph.

    After a sentence end a pause of `gap` is enough. When the previous piece did not end a sentence, the speaker
    is in the middle of a phrase, and a pause there is most often thinking ("and then we ... moved on"): it takes
    the longer `mid_gap` (the other person's whole answer, inaudible in the recording, is far longer than that).
    """
    pause = piece.start - prev.end
    return pause >= (gap if _ends_sentence(prev.text) else max(gap, mid_gap))


def paragraphs(
    segments: list[dict], gap: float, max_chars: int, mid_gap: float | None = None, hotwords: str = ""
) -> list[str]:
    """Join Whisper segments into paragraphs.

    A pause of at least `gap` seconds after a sentence end, or of `mid_gap` seconds in the middle of a phrase,
    starts a new paragraph: between segments, and inside a segment when it has word timestamps. Without `mid_gap`
    every pause of `gap` breaks. A paragraph that would grow past `max_chars` is cut earlier (see _cut).
    """
    mid_gap = gap if mid_gap is None else mid_gap
    groups: list[list[Piece]] = []
    for piece in _pieces(segments, gap):
        if groups and not breaks_paragraph(groups[-1][-1], piece, gap, mid_gap):
            groups[-1].append(piece)
        else:
            groups.append([piece])
    names = known_names(segments, hotwords)
    return [_join(part, names) for group in groups for part in _limit(group, max_chars)]


def to_txt(result: dict) -> str:
    paras = paragraphs(
        result["segments"],
        settings.paragraph_gap_seconds,
        settings.max_paragraph_chars,
        settings.mid_sentence_gap_seconds,
        settings.hotwords,
    )
    return "\n\n".join(paras) + "\n"


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(result: dict) -> str:
    blocks = [f"{i}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{s['text']}\n" for i, s in enumerate(result["segments"], 1)]
    return "\n".join(blocks)
