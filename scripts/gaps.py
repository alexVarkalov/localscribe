"""Show the pauses between segments and the longest segments of a recording, to check its timestamps.

Usage:  .venv\\Scripts\\python.exe scripts\\gaps.py AUDIO_FILE [LANGUAGE] [--no-words] [--min-gap SECONDS] [--no-text]

Transcribes the file exactly like the service does (model, VAD, hallucination filter and config.toml settings)
and prints:
  1. every pair of neighbouring segments with the pause between them (start of the next minus end of the
     previous); with --min-gap only pauses at least that long;
  2. the 20 longest segments, with the longest pause between two words inside each.
A segment that is long and has a big pause between its words spans a silence: that is where the .txt needs
a paragraph break that segment timestamps alone do not give.

Next to each line go the first and last words of the segment, to find the place in the text (--no-text hides them).
Run it on this computer only: it needs the GPU and loads the model a second time (~3 GB of video memory).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import transcribe  # noqa: E402
from app.config import settings  # noqa: E402


def clock(t: float) -> str:
    m, s = divmod(t, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:05.2f}"


def snippet(text: str, show: bool, words: int = 4) -> str:
    if not show:
        return ""
    w = text.split()
    return " ".join(w) if len(w) <= 2 * words else " ".join(w[:words]) + " ... " + " ".join(w[-words:])


def max_word_gap(seg: dict) -> tuple[float, float]:
    """(pause, where) of the longest pause between two words of the segment; (0, 0) without word timestamps."""
    words = seg.get("words") or []
    gaps = [(b[0] - a[1], a[1]) for a, b in zip(words, words[1:], strict=False)]
    return max(gaps, default=(0.0, 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("audio")
    ap.add_argument("language", nargs="?", default=settings.default_language, help="ru, en, pl or auto")
    ap.add_argument("--no-words", action="store_true", help="without word timestamps (split_on_word_gaps=false)")
    ap.add_argument("--min-gap", type=float, default=0.0, help="list only pauses at least this long, in seconds")
    ap.add_argument("--no-text", action="store_true", help="do not print the start and end of each segment's text")
    args = ap.parse_args()
    args.text = not args.no_text

    settings.split_on_word_gaps = not args.no_words
    language = None if args.language == "auto" else args.language
    print(f"transcribing {args.audio} (language {args.language}, word timestamps {not args.no_words})...", flush=True)
    result = transcribe.transcribe(args.audio, language)
    segs = result["segments"]
    print(
        f"{len(segs)} segments, {result['dropped_segments']} dropped by the filter; "
        f"audio {result['duration']:.0f} s, speech after VAD {result['duration_after_vad']:.0f} s\n"
    )

    print(f"== pauses between neighbouring segments (paragraph break at >= {settings.paragraph_gap_seconds} s)")
    print(f"{'#':>4}  {'prev end':>11}  {'next start':>11}  {'pause':>8}")
    for i, (a, b) in enumerate(zip(segs, segs[1:], strict=False), 1):
        gap = b["start"] - a["end"]
        if gap >= args.min_gap:
            mark = "  <- new paragraph" if gap >= settings.paragraph_gap_seconds else ""
            text = f"  | {snippet(a['text'], args.text, 3)} || {snippet(b['text'], args.text, 3)}" if args.text else ""
            print(f"{i:>4}  {clock(a['end']):>11}  {clock(b['start']):>11}  {gap:>7.2f}s{mark}{text}")

    print("\n== 20 longest segments")
    print(f"{'#':>4}  {'start':>11}  {'end':>11}  {'length':>8}  {'longest pause between words':>28}")
    ranked = sorted(enumerate(segs, 1), key=lambda x: x[1]["end"] - x[1]["start"], reverse=True)[:20]
    for i, s in ranked:
        pause, where = max_word_gap(s)
        inner = f"{pause:6.2f}s at {clock(where)}" if s.get("words") else "(no word timestamps)"
        print(
            f"{i:>4}  {clock(s['start']):>11}  {clock(s['end']):>11}  {s['end'] - s['start']:>7.1f}s  {inner:>28}"
            + (f"  | {snippet(s['text'], True)}" if args.text else "")
        )

    if any(s.get("words") for s in segs):
        hidden = sum(1 for s in segs for p, _ in [max_word_gap(s)] if p >= settings.paragraph_gap_seconds)
        print(f"\n{hidden} segments contain a pause >= {settings.paragraph_gap_seconds} s between words.")

    gap, mid = settings.paragraph_gap_seconds, settings.mid_sentence_gap_seconds
    print(f"\n== pauses the paragraphs are built from (segments cut at pauses between words >= {gap} s)")
    print(f"   after a sentence end a pause >= {gap} s breaks; in the middle of a phrase it takes >= {mid} s")
    print(f"{'#':>4}  {'pause at':>11}  {'pause':>8}  {'after':<16}  decision")
    pieces = transcribe._pieces(segs, gap)
    mid_pauses = []
    for i, (a, b) in enumerate(zip(pieces, pieces[1:], strict=False), 1):
        pause = b.start - a.end
        if pause < max(gap, args.min_gap):
            continue
        ended = transcribe._ends_sentence(a.text)
        if not ended:
            mid_pauses.append(pause)
        decision = "new paragraph" if transcribe.breaks_paragraph(a, b, gap, mid) else "joined (phrase continues)"
        where = "sentence end" if ended else "middle of phrase"
        text = f"  | {snippet(a.text, args.text, 3)} || {snippet(b.text, args.text, 3)}" if args.text else ""
        print(f"{i:>4}  {clock(a.end):>11}  {pause:>7.2f}s  {where:<16}  {decision}{text}")
    if mid_pauses:
        bounds = [gap, 3, 6, 10, 30, 60, float("inf")]
        hist = ", ".join(
            f"{lo:g}-{hi:g} s: {sum(lo <= x < hi for x in mid_pauses)}"
            for lo, hi in zip(bounds, bounds[1:], strict=False)
        )
        print(f"\npauses in the middle of a phrase: {hist}  (mid_sentence_gap_seconds = {mid})")

    paras = transcribe.paragraphs(segs, gap, settings.max_paragraph_chars, mid)
    print(f"The .txt would have {len(paras)} paragraphs, longest {max(map(len, paras), default=0)} characters.")


if __name__ == "__main__":
    main()
