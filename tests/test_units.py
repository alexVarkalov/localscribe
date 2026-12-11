"""Pure functions: encryption primitives, hallucination filter, SRT, interface texts, repo hygiene."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import crypto, transcribe

ROOT = Path(__file__).resolve().parent.parent

# ---------- crypto ----------


def test_seal_and_open():
    pub, protected = crypto.new_keypair("pw-123456")
    priv = crypto.unlock_private_key(protected, "pw-123456")
    blob = crypto.seal(pub, "привет, world".encode())
    assert crypto.open_sealed(priv, blob).decode() == "привет, world"
    assert crypto.open_text(priv, crypto.seal_text(pub, "name.wav")) == "name.wav"
    assert crypto.open_text(None, "plain.wav") == "plain.wav"  # stored without encryption


def test_wrong_key_or_password_fails():
    pub, protected = crypto.new_keypair("pw-123456")
    _, other = crypto.new_keypair("pw-654321")
    other_priv = crypto.unlock_private_key(other, "pw-654321")
    with pytest.raises(crypto.DecryptError):
        crypto.unlock_private_key(protected, "wrong")
    with pytest.raises(crypto.DecryptError):
        crypto.open_sealed(other_priv, crypto.seal(pub, b"data"))
    with pytest.raises(crypto.DecryptError):
        crypto.open_text(None, crypto.seal_text(pub, "x"))


def test_cookie_wrap_is_bound_to_user_and_password():
    secret, key = b"s" * 32, b"k" * 32
    wrapped = crypto.wrap_for_cookie(key, secret, "anna|hash1")
    assert crypto.unwrap_from_cookie(wrapped, secret, "anna|hash1") == key
    assert crypto.unwrap_from_cookie(wrapped, secret, "boris|hash1") is None
    assert crypto.unwrap_from_cookie(wrapped, secret, "anna|hash2") is None
    assert crypto.unwrap_from_cookie(wrapped, b"x" * 32, "anna|hash1") is None


# ---------- hallucination filter ----------


def seg(text, no_speech=0.1, logprob=-0.3):
    return SimpleNamespace(text=text, no_speech_prob=no_speech, avg_logprob=logprob)


@pytest.mark.parametrize(
    "text",
    [
        "Продолжение следует...",
        "Субтитры сделал DimaTorzok",
        "Смотрите продолжение в следующей серии!",
        "Спасибо за просмотр!",
        "Редактор субтитров А.Синецкая Корректор А.Егорова",
        "Спасибо.",
        "Napisy stworzone przez społeczność Amara.org",
        "Dzięki za obejrzenie!",
        "Thanks for watching!",
        "да да да да да да да да да да да да да да да да да да да да да",
    ],
)
def test_hallucinations_are_dropped(text):
    assert transcribe.drop_reason(seg(text)) is not None


@pytest.mark.parametrize(
    "text",
    [
        "Спасибо, что пришли, начнём с отчёта по продажам.",
        "Да.",
        "Dziękuję wszystkim za przybycie, zaczynamy spotkanie.",
        "Добрый день, коллеги, сегодня обсуждаем бюджет на следующий квартал и сроки по проекту.",
    ],
)
def test_real_speech_is_kept(text):
    assert transcribe.drop_reason(seg(text)) is None


def test_silence_like_segment_is_dropped():
    assert transcribe.drop_reason(seg("Какой-то текст", no_speech=0.8, logprob=-1.2)) is not None
    assert transcribe.drop_reason(seg("Какой-то текст", no_speech=0.8, logprob=-0.2)) is None


def test_matching_ignores_case_punctuation_and_yo():
    assert transcribe._normalize("Ёлка, ЁЖ!") == "елка еж"
    assert transcribe.drop_reason(seg("ПРОДОЛЖЕНИЕ  СЛЕДУЕТ!!!")) is not None


def test_srt_and_txt():
    result = {"segments": [{"start": 0, "end": 1.5, "text": "One"}, {"start": 3661.25, "end": 3662, "text": "Two"}]}
    assert transcribe.to_txt(result) == "One\nTwo\n"
    assert transcribe.to_srt(result) == (
        "1\n00:00:00,000 --> 00:00:01,500\nOne\n\n2\n01:01:01,250 --> 01:01:02,000\nTwo\n"
    )


# ---------- interface texts and repo hygiene ----------


def test_locales_have_the_same_keys():
    locales = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "app/static/locales").glob("*.json")}
    assert set(locales) >= {"en", "ru"}
    for lang, d in locales.items():
        assert d.keys() == locales["en"].keys(), lang


def test_every_used_key_exists():
    en = json.loads((ROOT / "app/static/locales/en.json").read_text(encoding="utf-8"))
    used = set()
    for page in (ROOT / "app/static").glob("*.html"):
        html = page.read_text(encoding="utf-8")
        used |= set(re.findall(r'data-i18n(?:-ph)?="([\w.]+)"', html))
        used |= set(re.findall(r'\bt\("([\w.]+)"[,)]', html))  # literal keys; "lang." + code is dynamic
        used |= set(re.findall(r'data-title-key="([\w.]+)"', html))
    codes = set(re.findall(r'ApiError\(\s*\d+,\s*"(\w+)"', (ROOT / "app/main.py").read_text(encoding="utf-8")))
    used |= {f"err.{c}" for c in codes}
    assert used and not (used - en.keys()), sorted(used - en.keys())


def test_no_russian_in_code():
    """Russian lives in locales/ru.json, README.ru.md and the stop-list data only."""
    cyrillic = re.compile("[Ѐ-ӿ]")
    code = [*(ROOT / "app").rglob("*.py"), *(ROOT / "app/static").glob("*.html"), *(ROOT / "app/static").glob("*.js")]
    code += [*(ROOT / "scripts").glob("*.py"), *ROOT.glob("*.bat")]
    offenders = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in code
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if cyrillic.search(line)
    ]
    assert not offenders, offenders
