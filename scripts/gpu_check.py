"""Quick check that faster-whisper runs on the GPU, with the model and settings from config.toml.

Usage:  .venv\\Scripts\\python.exe scripts\\gpu_check.py [audio_file] [language]

Without an audio file it transcribes a few seconds of generated silence: that shows the GPU works
(and that silence produces no made-up text). Pass a real recording to see actual text.
"""

import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import cuda_dlls  # noqa: E402,F401  (registers the CUDA DLLs: must run before ctranslate2 is imported)

# isort: split
import ctranslate2  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from app.config import settings  # noqa: E402


def silent_wav(seconds: float = 5.0) -> str:
    path = Path(tempfile.gettempdir()) / "localscribe-gpu-check.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return str(path)


print("ctranslate2", ctranslate2.__version__)
print("CUDA devices:", ctranslate2.get_cuda_device_count())
print("float16 supported on cuda:", "float16" in ctranslate2.get_supported_compute_types("cuda"))

t0 = time.perf_counter()
model = WhisperModel(
    settings.model_name,
    device=settings.device,
    compute_type=settings.compute_type,
    download_root=str(settings.download_dir),  # the same model files the service uses
)
loaded_in = time.perf_counter() - t0
print(f"model loaded in {loaded_in:.1f}s; device={model.model.device}, compute_type={model.model.compute_type}")

audio = sys.argv[1] if len(sys.argv) > 1 else silent_wav()
language = sys.argv[2] if len(sys.argv) > 2 else None  # None = auto-detect
t0 = time.perf_counter()
segments, info = model.transcribe(audio, language=language, vad_filter=True, condition_on_previous_text=False)
segments = list(segments)
elapsed = time.perf_counter() - t0
for s in segments:
    scores = f"no_speech={s.no_speech_prob:.2f}, logprob={s.avg_logprob:.2f}"
    print(f"[{s.start:6.2f} -> {s.end:6.2f}] {s.text.strip()}  ({scores})")
if not segments:
    print("(no speech found)")
print(f"audio {info.duration:.1f}s transcribed in {elapsed:.2f}s on {model.model.device}")
