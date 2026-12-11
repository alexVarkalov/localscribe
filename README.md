# LocalScribe — local audio-to-text transcription

**English** · [Русский](README.ru.md)

A web service for your local network: upload audio or video in the browser and get a transcript (.txt) and subtitles (.srt).
Recognition runs on this computer's GPU: [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
model `large-v3-turbo`, CTranslate2, `float16`. Jobs run strictly one at a time; the rest wait in a queue.

- Formats: m4a, mp3, wav, mp4, webm, ogg, opus, flac, aac, mkv, mov. Default limits: up to 500 MB and 150 minutes.
- Languages: Russian (default), English, Polish, auto-detect.
- Transcripts and file names are stored **encrypted with the user's key**: they cannot be read without that user's
  password, not even by the administrator of this computer. Audio is deleted right after transcription, texts after 7 days.
- Personal sign-in with a name and password: everyone sees only their own jobs. Sign-in can be turned off.
- Interface in English and Russian: an EN / RU switch in the header; the browser language is the default.
- Speed on an RTX 5070 (12 GB): about 35–65× faster than real time, so an hour of audio takes 1–2 minutes.
  The model uses about 2.3 GB of video memory.

## Layout

```
config.example.toml    settings template (in git)
config.toml            your settings and users; created from the template on first run, never committed
start.bat              start the server (start.bat --service: for Task Scheduler)
adduser.bat NAME       add a user or change their password
deluser.bat NAME       remove a user
pyproject.toml         dependencies and tool settings; uv.lock pins exact versions
app/
  __main__.py          entry point: logging + uvicorn, user commands
  main.py              FastAPI: sign-in, upload, jobs API, txt/srt downloads
  worker.py            single background worker for the queue, plus hourly cleanup of old jobs
  transcribe.py        faster-whisper, VAD, hallucination filter, TXT/SRT output
  storage.py           SQLite (data/jobs.db) and files in data/uploads, data/results
  auth.py              users, password hashes (scrypt), session and key cookies
  crypto.py            per-user encryption of transcripts (X25519 + AES-256-GCM)
  cuda_dlls.py         makes the CUDA DLLs from the venv (cuBLAS, cuDNN) loadable
  config.py            reads config.toml
  static/              index.html, login.html, i18n.js (vanilla JS, no build step)
    locales/           en.json, ru.json: all interface texts and error messages
scripts/gpu_check.py   quick check that recognition runs on the GPU
scripts/gaps.py        pauses between segments and the longest segments of a recording (paragraph diagnostics)
tests/                 pytest suite (no GPU or model needed)
.github/               CI (lint + tests on Linux and Windows) and Dependabot
data/                  jobs, uploads, results (created automatically)
logs/localscribe.log   log (rotated at 10 MB, 5 files)
models/hub/            Hugging Face model cache (~1.6 GB)
```

## Installation

You need:
- an NVIDIA driver with CUDA 12.8 or newer (required for RTX 50xx / Blackwell); check with `nvidia-smi`;
- Python 3.12 from python.org, installed for the current user;
- [uv](https://docs.astral.sh/uv/): `winget install astral-sh.uv`.

You do **not** need to install the CUDA Toolkit or cuDNN system-wide: cuBLAS and cuDNN come as pip packages inside `.venv`.

```powershell
git clone https://github.com/alexVarkalov/localscribe.git
cd localscribe
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
uv sync --locked --extra cuda
.venv\Scripts\python.exe scripts\gpu_check.py
```

`uv sync` installs exactly the versions from `uv.lock` into the existing `.venv`; `--extra cuda` adds cuBLAS and cuDNN.
The last command downloads the model (once, about 1.6 GB, into `models/hub`) and transcribes a few seconds of silence:
```
CUDA devices: 1
model loaded in 2.2s; device=cuda, compute_type=float16
(no speech found)
audio 5.0s transcribed in 0.38s on cuda
```
Pass a real recording to see text: `.venv\Scripts\python.exe scripts\gpu_check.py meeting.m4a ru`.

On the first start `config.toml` is created from `config.example.toml`. Then add a user
(see [Users](#users)) and run `start.bat`.

> **Why the venv is created with the system Python and not `uv venv`.** If Windows Smart App Control is on,
> it blocks the unsigned `python.exe` that uv downloads ("An Application Control policy has blocked this file").
> A venv made from the python.org Python runs fine, and uv is only used to install packages.

## Users

Sign-in uses a name and a password. Every user sees, downloads and deletes only their own jobs;
other users' jobs do not exist for them (404). A session lasts 30 days.

```powershell
.\adduser.bat anna
```

The command asks for the password twice (at least 6 characters, not shown while typing) and appends an
`[users.anna]` section to `config.toml`: the password hash and the encryption keys (the private key is encrypted
with the password; the password itself is not stored anywhere). Names: lowercase Latin letters, digits, `-` and `_`;
case does not matter at sign-in. **Let each person type their own password**: then nobody else knows it,
including the administrator.

- **Change a password**: run `adduser.bat anna` again. It asks for the current password; texts are kept,
  and the user is signed out on all devices.
- **Forgotten password**: run `adduser.bat anna`, leave the current password empty and type `RESET`. New keys are
  created and **all of that user's stored texts become unreadable for good** (the list shows "(name encrypted)").
  There is no way to recover them, by design.
- **Remove**: `deluser.bat anna`. Nobody can open their texts any more; the files go at `retention_days`.
- **List**: `.venv\Scripts\python.exe -m app users`.
- A user created before encryption existed gets keys automatically at their next sign-in.

No restart is needed: `config.toml` is re-read when it changes.
If sign-in is on (`[auth] enabled = true`) and there are no users, the server **refuses to start** and writes to the log
that you need to run `adduser.bat`. This way recordings are never accidentally open to the whole network.

With `enabled = false` there is no sign-in: each browser sees its own jobs (by cookie), and the
"show jobs from all devices" checkbox shows everyone's. Texts are then stored unencrypted, and the server listens
**on this computer only** (`127.0.0.1`), so nobody else on the network can see them. To open it to the network
without sign-in anyway, set `lan_without_sign_in = true` in `[server]`.

### Encryption: what is protected and what is not

Goal: one user's texts cannot be read by anyone else, **including the administrator of this computer**.

How it works:
- every user has an X25519 key pair; the private key is kept in `config.toml`, encrypted with the user's
  password (scrypt + AES-256-GCM);
- the finished transcript (`data\results\<id>.enc`) and the file name (in `data\jobs.db`) are encrypted by the
  server with the user's **public** key: that needs no password, but decrypting does;
- at sign-in the password unlocks the private key; from then on it lives only in that user's cookie
  (`ls_key`, wrapped with the server key) and is never written to disk in the clear;
- audio is deleted right after transcription (and on errors); neither texts nor file names are written to the log.

What this does **not** cover — this is how any server-side processing works:
- while a file waits in the queue and is being transcribed (usually minutes), the audio is on disk unencrypted,
  and the text exists in the program's memory;
- an administrator can change the program's code and capture **future** recordings. Encryption protects texts
  already stored and rules out casual access, but not a deliberately modified program;
- the `ls_key` cookie lives in the user's browser: whoever has access to that browser has access to the texts.

## Configuration (`config.toml`)

| Section | Key | What it does |
|---|---|---|
| `[server]` | `host`, `port` | listen address and port (default `0.0.0.0:8770`) |
| | `lan_without_sign_in` | with sign-in off the server listens on `127.0.0.1` only; `true` opens it to the network anyway |
| `[auth]` | `enabled` | sign-in with a name and password (see [Users](#users)); `false` turns it off |
| `[users.NAME]` | `password`, `public_key`, `private_key` | password hash and keys; written by `adduser.bat`, do not edit by hand |
| `[storage]` | `retention_days` | after how many days jobs and texts are deleted |
| | `max_upload_mb`, `max_duration_minutes` | per-file limits |
| | `allowed_extensions` | accepted file extensions |
| `[model]` | `name`, `device`, `compute_type` | model and device (`cuda` + `float16`; without a GPU: `cpu` + `int8`) |
| | `beam_size` | 5 is more accurate, 1 is faster |
| `[transcription]` | `default_language` | `ru`, `en`, `pl` or `auto` |
| | `vad_*` | Silero VAD parameters |
| | `drop_*` | thresholds for dropping segments |
| | `hallucination_contains`, `hallucination_exact` | hallucination stop-list |
| | `hotwords`, `initial_prompt` | glossary of terms for recognition, empty by default (see [Glossary](#glossary-of-terms)) |
| `[output]` | `paragraph_gap_seconds` | in .txt, a pause at least this long after a sentence end (default 1.5 s) starts a new paragraph |
| | `mid_sentence_gap_seconds` | the same in the middle of a phrase (default 6 s): shorter pauses there are thinking |
| | `max_paragraph_chars` | paragraphs are kept within this length (default 1000), cut at a sentence end or the biggest pause |
| | `split_on_word_gaps` | record word timestamps and break paragraphs at pauses between words too (default `true`) |
| `[logging]` | `file`, `level` | log file and level (`INFO`/`DEBUG`) |

After changing settings (other than users), restart the server.

### How Whisper hallucinations are suppressed

On silence and pauses Whisper tends to "add" phrases that were never said, such as "Thanks for watching!",
or the Russian «Продолжение следует…» ("To be continued…") and «Субтитры сделал DimaTorzok» ("Subtitles by DimaTorzok"),
which it learned from subtitled videos. Four measures work against this:

1. **VAD (Silero)**, `vad_filter=True`. Silence is cut out before recognition, so the model has nothing to "hear" in pauses.
   If quiet words get cut, lower `vad_threshold` (e.g. to 0.35) or raise `vad_speech_pad_ms`.
2. **`condition_on_previous_text=False`**. A mistake in one window does not carry over into the next ones (which otherwise leads to repetition loops).
3. **Stop-list**. A segment is dropped if it *contains* a phrase from `hallucination_contains`, or *is exactly* a phrase
   from `hallucination_exact`. Case, punctuation and Russian ё/е are ignored. Short phrases like "thank you" are only
   in `exact`, so "Thank you all for coming…" is kept. The list ships with Russian, Polish and English phrases.
4. **Confidence thresholds**. A segment is dropped if `no_speech_prob > drop_no_speech_prob` **and**
   `avg_logprob < drop_avg_logprob`, and also if its own text is an obvious repetition loop
   (compression ratio above `drop_compression_ratio`; normal speech is around 2.0, "yes yes yes…" is over 4).

Every dropped segment is logged with its timecode and the reason:
`dropped segment [12.0-14.5]: stop-list ('thanks for watching')`. The segment text itself only goes to the log when
sign-in is off (`[auth] enabled = false`); otherwise users' texts would end up in the log unencrypted.
Add new hallucinations to the stop-list. If real speech disappears, check the log to see which rule fired.

### Paragraphs in .txt

Whisper cuts speech into segments of anything from two words to half a minute. The .txt (and the "Copy" button)
joins them into paragraphs:

- **Pauses.** After a sentence end, a pause of at least `paragraph_gap_seconds` starts a new paragraph after an empty
  line. In the middle of a phrase (the text before the pause does not end with `.` `?` `!` `…`) a pause is most often
  the speaker thinking, so there it takes `mid_sentence_gap_seconds` (6 s); the other person's answer, inaudible in
  the recording, is usually far longer. Shorter pauses join segments with a space. Segment timestamps alone miss many pauses: VAD cuts the silence out before
  recognition, and a segment can then span it (say, minutes of the other person talking, inaudible in the
  recording), or its end is put onto the next speech. So with `split_on_word_gaps = true` recognition also records
  the time of each word, and pauses between words count too, even inside one segment. When a word right at such
  a pause lands on the wrong side ("…that is all. Good" / "afternoon. This…"), punctuation puts it back.
- **Length.** A paragraph is kept within `max_paragraph_chars`: it is cut at the last sentence end (`.` `?` `!` `…`)
  in its second half or, when Whisper wrote none, at the biggest pause there. Only a single segment that is itself
  longer than the limit can exceed it.
- **Capital letters.** Whisper starts every segment with a capital. When the previous segment did not end a
  sentence, the next one continues it in lower case ("…more and more so maybe…"). Kept as they are: all-caps words
  (REST, API), words with capitals inside (PostgreSQL, RabbitMQ), English "I", words Whisper capitalized in the
  middle of a phrase anywhere else in the recording (names: Warsaw, Kafka) and capitalized terms from `hotwords`.
  A name that only ever appears at the start of a segment is lowered: nothing tells it from an ordinary word.

The .txt is built when it is downloaded, so these settings also apply to texts transcribed earlier (after a restart
of the server); pauses between words exist only in texts transcribed with `split_on_word_gaps = true`.
The .srt keeps the original segments and timestamps.

Word timestamps did not slow recognition down in tests (it was even faster), but the recognized text can differ
slightly: faster-whisper then moves on to the next 30 s window from the end of the last word. Set
`split_on_word_gaps = false` to recognize exactly as before.

To see the timestamps of a recording, run `scripts\gaps.py` (it needs the GPU and loads a second copy of the
model, about 3 GB of video memory):

```powershell
.venv\Scripts\python.exe scripts\gaps.py interview.m4a ru --min-gap 1.5
```

It lists the pauses between neighbouring segments, the 20 longest segments with the longest pause between
words inside each, and every pause the paragraphs are built from: whether it comes after a sentence end or in the
middle of a phrase, and whether it breaks the paragraph. At the end it counts the pauses in the middle of a phrase
by length, which helps to pick `mid_sentence_gap_seconds`. `--no-words` shows the timestamps without word timestamps; `--no-text` hides the words of
the text.

### Glossary of terms

`hotwords` in `[transcription]` lists terms the model should spell right, for example
`"Kafka, Redis, PostgreSQL, Saga, event-driven"`. They are given to the model with every 30-second window.
`initial_prompt` is also supported but, because of `condition_on_previous_text=False`, faster-whisper applies it to
the **first window only** (the first 30 s of speech), so it is no use as a glossary: a term said later in the
recording comes out exactly as without it. At the start of each job the log shows what is set (lengths only):
`glossary: hotwords 96 chars, initial_prompt off; word timestamps on`.

With `hotwords` set, Whisper made much longer segments on the test recordings (up to ~55 s, across pauses), which
means fewer paragraph breaks in the .txt and longer subtitles in the .srt. Compare a real recording with and
without before keeping it on. Keep the list short: the model may "hear" listed words that were not said.

## Running

Double-click `start.bat`, or run:

```powershell
.\start.bat
```

The log shows:
```
model loaded in 2.5s: device=cuda compute_type=float16
listening on http://0.0.0.0:8770 (sign-in on, users: anna, boris)
```
and for each job:
```
job 1af5d65ec76a started (lang=ru, 3600 s of audio)
job 1af5d65ec76a done: 3600.0 s of audio in 85.3 s (42.2x realtime), 512 segments kept, 3 dropped
```

The page: `http://<this-PC-IP>:8770`. Find the IP with `ipconfig`. To keep the address stable, reserve the IP
for this computer in your router (DHCP reservation).

After signing in, the page shows only your jobs; your name and the "Sign out" button are in the top right corner.
"Cancel" on a job that is being processed stops it.

### Network access: firewall

Open port 8770 for private networks only. Run in PowerShell **as administrator**:

```powershell
New-NetFirewallRule -DisplayName "LocalScribe (TCP 8770)" -Direction Inbound -Protocol TCP -LocalPort 8770 -Action Allow -Profile Private
```

The rule allows incoming TCP connections to port 8770 only while the network is marked "Private".
On public networks (cafés, hotels) the port stays closed. Check the network profile with `Get-NetConnectionProfile`
(it should say `NetworkCategory : Private`). Remove the rule with
`Remove-NetFirewallRule -DisplayName "LocalScribe (TCP 8770)"`.

### Start automatically with Windows

There are two ways. Pick one, not both.

| | Startup folder | Task Scheduler |
|---|---|---|
| starts | after **you sign in** to Windows | when Windows boots, nobody needs to sign in |
| after a reboot (Windows update, power cut) | down until someone signs in | up by itself |
| window | minimized console window on the taskbar | none, runs in the background |
| if the server crashes | stays down | restarted up to 3 times |
| administrator rights to set up | not needed | needed once |

#### Option 1: Startup folder

Good enough when the computer is normally on and signed in. In PowerShell (no administrator needed):

```powershell
$dir = "C:\path\to\localscribe"   # the project folder
$s = (New-Object -ComObject WScript.Shell).CreateShortcut("$([Environment]::GetFolderPath('Startup'))\LocalScribe.lnk")
$s.TargetPath = "$dir\start.bat"; $s.WorkingDirectory = $dir; $s.WindowStyle = 7   # 7 = minimized
$s.IconLocation = "C:\Windows\System32\imageres.dll,103"; $s.Save()
```

The shortcut lands in `shell:startup` (Win+R → `shell:startup` opens the folder). To stop autostart, delete it there.
To stop the server, close its window. If the window stays open with an error, the reason is in `logs\localscribe.log`.

#### Option 2: Task Scheduler

This uses **Task Scheduler** rather than NSSM because:
- it is built into Windows, nothing to download;
- `nssm.exe` is unsigned, so Smart App Control will most likely block it; NSSM has also not been updated since 2017;
- the task is easy to inspect, stop and restart in `taskschd.msc`.

Create the task in PowerShell **as administrator**:

```powershell
$dir = "C:\path\to\localscribe"   # the project folder
$action  = New-ScheduledTaskAction -Execute "$dir\start.bat" -Argument "--service" -WorkingDirectory $dir
$trigger = New-ScheduledTaskTrigger -AtStartup
$trigger.Delay = "PT30S"
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "LocalScribe" -Action $action -Trigger $trigger -Principal $principal -Settings $settings
```

What this does:
- `-AtStartup` with a 30 s delay: starts when Windows boots, **before anyone signs in**;
- `S4U`: runs as your account without storing your password; no sign-in needed;
- `Limited`: no administrator rights;
- no run-time limit; if it crashes, up to 3 restarts one minute apart.

Managing it:

```powershell
Start-ScheduledTask -TaskName "LocalScribe"
```
```powershell
Stop-ScheduledTask -TaskName "LocalScribe"
```
```powershell
Unregister-ScheduledTask -TaskName "LocalScribe" -Confirm:$false
```

After a reboot, open `http://localhost:8770/api/health` (after signing in on the page):
it should show `"device":"cuda"`. If the task starts but the server does not answer, check `logs\localscribe.log`.

Only one copy can run at a time. A second start (say, from a desktop shortcut while the autostarted one runs) stops at once
with `port 8770 is already in use: LocalScribe is probably running already`; the running one keeps working.

### Keep the computer awake

In PowerShell (on mains power):

```powershell
powercfg /change standby-timeout-ac 0
```
```powershell
powercfg /change hibernate-timeout-ac 0
```

Or in Settings → System → Power → "Put my device to sleep after" → "Never".
Turning the screen off is fine: it does not affect the service.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `An Application Control policy has blocked this file` | Smart App Control blocks an unsigned Python. Create the venv with the system Python (see [Installation](#installation)) |
| `Could not load library cudnn_ops64_9.dll` / `cublas64_12.dll` | `nvidia-cudnn-cu12` / `nvidia-cublas-cu12` are not installed in the venv, or the script was not run with `.venv\Scripts\python.exe` |
| `CUDA failed with error no kernel image is available` | This CTranslate2 version does not support Blackwell. `ctranslate2==4.9.2` (pinned in pyproject.toml) is tested on an RTX 5070 |
| `open() got an unexpected keyword argument 'metadata_errors'` | PyAV 16+ is incompatible with faster-whisper 1.2.1. Reinstall the locked versions: `uv sync --locked --extra cuda` |
| `CUDA out of memory` | Video memory is taken by another program (a game, another neural network). Check `nvidia-smi`. The service uses ~2.3 GB and runs exactly one job at a time |
| The model does not download | No access to huggingface.co. Download `mobiuslabsgmbh/faster-whisper-large-v3-turbo` on another computer, put the folder next to the project and set its path in `[model] name` |
| `[Errno 10048] ... only one usage of each socket address` | Port 8770 is taken: another instance or another program is running (then change `[server] port`). Find the process: `netstat -ano \| findstr :8770` |
| The page does not open from another device | 1) Is the server running? 2) Is the firewall rule created? 3) Is the network "Private"? 4) Are the devices on the same network (not guest Wi-Fi)? Check from this computer: `http://<this-PC-IP>:8770` |
| "Copy" does not work | Browsers allow the Clipboard API only over https; a fallback is used, and if that fails too, use "Download .txt" |
| Real speech is missing from the text | Find the `dropped segment` line with that timecode in the log and relax the rule that fired |
| A made-up phrase stays in the text | Add it to `hallucination_contains` (or to `exact` if it is a short, normal phrase) |
| The server exits at once, the log says `there are no users yet` | Sign-in is on but there are no users: `adduser.bat NAME` |
| "Wrong name or password" although everything is right | Check `python -m app users`; if needed, set the password again with `adduser.bat` |
| Everyone was signed out at once | `data\secret.key` (the session signing key) was deleted. Just sign in again; texts are not affected |
| The list shows "(name encrypted)" and the text does not open | The user's password was reset with `RESET`: these texts are encrypted with the old key and cannot be read |
| A job got "stuck" in processing after a crash | On start the server puts such jobs back in the queue and processes them again |
| Slow / `device=cpu` in the log | The GPU is not used: run `scripts\gpu_check.py` and check `[model] device = "cuda"` |

## Development

```powershell
uv sync --locked --extra cuda
uv run --locked python -m pytest -q        # ~45 tests, no GPU, model or network
uv run --locked python -m ruff check .
uv run --locked python -m ruff format .
```

Tests replace Whisper with a stub and run against a throwaway config and data folder. They check sign-in, that users
cannot see each other's jobs, that nothing readable (text, file name) ends up on disk or in the log, password change
and reset, upload errors, the hallucination filter and that both interface languages have the same keys.

Commands go through `python -m` because Smart App Control also blocks the unsigned `pytest.exe` / `ruff.exe` launchers
that installers put into `.venv\Scripts`.

CI (`.github/workflows/ci.yml`) runs on every push to `main` and on every pull request: `uv.lock` in sync with
`pyproject.toml`, ruff, the JS syntax of the pages, and the tests on Linux (Python 3.11–3.13) and Windows.
Dependabot proposes dependency updates weekly. faster-whisper and CTranslate2 are left out of it on purpose:
a new version of either needs a run on a real GPU (`scripts\gpu_check.py`), which CI cannot do.

## API

With sign-in on, every request needs the session cookie (`POST /login` with the `name` and `password` fields)
and sees only that user's jobs. Errors come as
`{"detail": "<English text>", "code": "<code>", "params": {...}}`; the page translates them by `code`.

- `PUT /api/jobs?filename=<name>&language=ru|en|pl|auto` — request body: the whole file. Response: `{"id": "..."}`
- `GET /api/jobs[?all=true]` — job list
- `GET /api/jobs/<id>` — status and result (segments with timecodes)
- `GET /api/jobs/<id>/download.txt`, `.../download.srt`
- `DELETE /api/jobs/<id>` — delete a job or cancel processing
- `GET /api/health` — model device and queue length

## Translating the interface

All page texts live in `app/static/locales/<language>.json`. To add a language, copy `en.json`,
translate the values, add the language code to `I18N.langs` in `app/static/i18n.js`, and add a button to the page headers.
