import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("LOCALSCRIBE_CONFIG", ROOT / "config.toml"))
EXAMPLE_PATH = ROOT / "config.example.toml"

# config.toml holds users' password hashes and keys, so it is not in git: start from the example.
if not CONFIG_PATH.exists() and EXAMPLE_PATH.exists():
    shutil.copyfile(EXAMPLE_PATH, CONFIG_PATH)


def _path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


@dataclass
class Config:
    host: str = "0.0.0.0"
    port: int = 8770
    lan_without_sign_in: bool = False
    auth_enabled: bool = True
    data_dir: Path = ROOT / "data"
    retention_days: float = 7
    max_upload_mb: int = 500
    max_duration_minutes: float = 150
    allowed_extensions: list[str] = field(default_factory=list)
    model_name: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "float16"
    download_dir: Path = ROOT / "models" / "hub"
    beam_size: int = 5
    default_language: str = "ru"
    vad_parameters: dict = field(default_factory=dict)
    drop_no_speech_prob: float = 0.5
    drop_avg_logprob: float = -0.8
    drop_compression_ratio: float = 2.8
    hallucination_contains: list[str] = field(default_factory=list)
    hallucination_exact: list[str] = field(default_factory=list)
    initial_prompt: str = ""
    hotwords: str = ""
    paragraph_gap_seconds: float = 1.5
    mid_sentence_gap_seconds: float = 6.0
    max_paragraph_chars: int = 1000
    split_on_word_gaps: bool = True
    log_file: Path = ROOT / "logs" / "localscribe.log"
    log_level: str = "INFO"


def load() -> Config:
    with open(CONFIG_PATH, "rb") as f:
        raw = tomllib.load(f)
    sections = ("server", "auth", "storage", "model", "transcription", "output", "logging")
    s, a, st, m, t, out, lg = (raw.get(k, {}) for k in sections)
    return Config(
        host=s.get("host", "0.0.0.0"),
        port=int(s.get("port", 8770)),
        lan_without_sign_in=bool(s.get("lan_without_sign_in", False)),
        auth_enabled=bool(a.get("enabled", True)),
        data_dir=_path(st.get("data_dir", "data")),
        retention_days=float(st.get("retention_days", 7)),
        max_upload_mb=int(st.get("max_upload_mb", 500)),
        max_duration_minutes=float(st.get("max_duration_minutes", 150)),
        allowed_extensions=[e.lower().lstrip(".") for e in st.get("allowed_extensions", [])],
        model_name=m.get("name", "large-v3-turbo"),
        device=m.get("device", "cuda"),
        compute_type=m.get("compute_type", "float16"),
        download_dir=_path(m.get("download_dir", "models/hub")),
        beam_size=int(m.get("beam_size", 5)),
        default_language=t.get("default_language", "ru"),
        vad_parameters={
            "threshold": float(t.get("vad_threshold", 0.5)),
            "min_speech_duration_ms": int(t.get("vad_min_speech_duration_ms", 250)),
            "min_silence_duration_ms": int(t.get("vad_min_silence_duration_ms", 700)),
            "speech_pad_ms": int(t.get("vad_speech_pad_ms", 400)),
        },
        drop_no_speech_prob=float(t.get("drop_no_speech_prob", 0.5)),
        drop_avg_logprob=float(t.get("drop_avg_logprob", -0.8)),
        drop_compression_ratio=float(t.get("drop_compression_ratio", 2.8)),
        hallucination_contains=list(t.get("hallucination_contains", [])),
        hallucination_exact=list(t.get("hallucination_exact", [])),
        initial_prompt=str(t.get("initial_prompt", "")).strip(),
        hotwords=str(t.get("hotwords", "")).strip(),
        paragraph_gap_seconds=float(out.get("paragraph_gap_seconds", 1.5)),
        mid_sentence_gap_seconds=float(out.get("mid_sentence_gap_seconds", 6.0)),
        max_paragraph_chars=int(out.get("max_paragraph_chars", 1000)),
        split_on_word_gaps=bool(out.get("split_on_word_gaps", True)),
        log_file=_path(lg.get("file", "logs/localscribe.log")),
        log_level=str(lg.get("level", "INFO")).upper(),
    )


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def listen_host(cfg: Config) -> str:
    """Without sign-in the service would show everyone's recordings to the whole network, so it then
    listens on this computer only, unless lan_without_sign_in = true says that is really wanted."""
    if cfg.auth_enabled or cfg.lan_without_sign_in or cfg.host in LOOPBACK:
        return cfg.host
    return "127.0.0.1"


settings = load()
