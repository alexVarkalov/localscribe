# LocalScribe: notes for Claude

LAN web service that transcribes audio on the GPU (faster-whisper large-v3-turbo, CTranslate2, float16).
Stack: Python 3.12, FastAPI + uvicorn, one vanilla-JS page, SQLite. How it works and how to run it: README.md
(README.ru.md is the Russian copy: keep both in sync when you change one).

## Checks (the same as CI)

```
uv lock --check
uv run --locked python -m ruff check .
uv run --locked python -m ruff format --check .
uv run --locked python -m pytest -q
```

Tests need no GPU, model or network: Whisper is stubbed, and each run gets a throwaway config and data folder
(tests/conftest.py). CI also runs `node --check` on the JS of the pages; Node may not be installed locally.

## Windows gotchas on the dev/server machine

- Smart App Control is on. It blocks unsigned executables: the Python that `uv venv` downloads, and the
  `pytest.exe` / `ruff.exe` launchers in `.venv\Scripts`. So `.venv` is created from the system Python 3.12
  (`python -m venv .venv`, then `uv sync --locked --extra cuda`), and tools always run as `python -m ...`.
- Run `uv` from bash: PowerShell treats uv's progress output on stderr as a failure.
- The service is normally already running (started from the Windows Startup folder, port 8770). A second copy
  refuses to start ("port 8770 is already in use"). Code changes take effect only after the user restarts it.
- GPU checks: `scripts/gpu_check.py` (model loads, CUDA works), `scripts/gaps.py AUDIO` (segment and word pauses,
  how paragraphs are built). Both load a second copy of the model next to the running service (~3 GB VRAM).

## Rules

- **No Russian (Cyrillic) in code.** Interface texts live in `app/static/locales/{en,ru}.json`; API errors return
  an English `detail` plus a `code` the page translates (`err.<code>`). A test enforces this. Cyrillic is fine in
  the stop-lists in the config, in README.ru.md and in tests.
- **Privacy.** Transcripts and file names are encrypted per user (app/crypto.py); nobody else, the admin
  included, can read them. Never log texts or file names when sign-in is on, never store them unencrypted,
  delete uploads after transcription. Tests check the disk and the log for leaks: keep them passing.
- **The repository is public.** Never commit `config.toml` (password hashes and keys), `data/`, `logs/`,
  `models/`, `samples/`, or transcripts the user drops into the project folder (`*.txt` at the top level are
  usually real interviews). Stage files by name or with `git add -u`, not `git add -A`. No personal paths,
  names or IP addresses in committed files.
- **Recognition is pinned on purpose.** faster-whisper 1.2.1 and ctranslate2 4.9.2 are tested on an RTX 5070
  (Blackwell); PyAV must stay < 16 (16+ breaks faster-whisper 1.2.1); nvidia-cublas-cu12 12.9.3+ has no Windows
  wheel. Dependabot ignores these. Do not change model or transcription parameters, VAD or the hallucination
  filter unless asked, and then compare on a real recording on the GPU before and after.
- New settings go into `config.example.toml` with a comment, into `app/config.py` with a default, and into the
  settings table of both READMEs. The user's `config.toml` is not in git: add new keys to it too.
- Code, comments, commit messages and docs in English. Show a short plan before a larger change.

## Things learned the hard way

- With `condition_on_previous_text=False` (set against repetition loops) faster-whisper applies `initial_prompt`
  to the first 30 s window only. `hotwords` reach every window, but make Whisper produce much longer segments.
- After VAD, segment timestamps hide pauses: a segment can span the cut-out silence, and its end is often moved
  onto the next speech. Word timestamps (`split_on_word_gaps`) keep the real pauses, except that a word right at
  a VAD join can land on the wrong side of the pause (see `_fix_edge_words` in app/transcribe.py).
- In interviews where only one side is recorded, Whisper often leaves out punctuation for long stretches; the
  paragraph rules (pause after a sentence end vs. in the middle of a phrase, length cap) are tuned for that.
  The .txt is built at download time from the stored segments, so layout changes apply to old jobs too.
- `samples/test_long.*` and `test_xl.mp3` repeat one English phrase: fine for speed, useless for judging text
  quality. Judge recognition changes on a real recording the user provides.
