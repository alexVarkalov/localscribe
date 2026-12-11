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


def s(start, end, text):
    return {"start": start, "end": end, "text": text}


SRT_BEFORE = "1\n00:00:00,000 --> 00:00:01,500\nOne\n\n2\n01:01:01,250 --> 01:01:02,000\nTwo\n"


def test_srt_keeps_every_segment_with_its_timestamps():
    # the exact output from before paragraphs were introduced: subtitles must not change
    result = {"segments": [s(0, 1.5, "One"), s(3661.25, 3662, "Two")]}
    assert transcribe.to_srt(result) == SRT_BEFORE


def test_short_pauses_join_segments_long_pauses_start_paragraphs():
    segments = [
        s(0.0, 2.0, "Hello,"),
        s(2.5, 4.0, "this is"),  # 0.5 s pause: same paragraph
        s(4.0, 6.0, "one paragraph."),  # no pause at all
        s(7.5, 9.0, "Exactly at the threshold"),  # 1.5 s pause = threshold: new paragraph
        s(10.4, 12.0, "still the second."),  # 1.4 s: joined
        s(20.0, 21.0, "Third."),
    ]
    assert transcribe.paragraphs(segments, gap=1.5, max_chars=1000) == [
        "Hello, this is one paragraph.",
        "Exactly at the threshold still the second.",
        "Third.",
    ]


def test_txt_separates_paragraphs_with_an_empty_line(monkeypatch):
    monkeypatch.setattr(transcribe.settings, "paragraph_gap_seconds", 1.5)
    result = {"segments": [s(0, 1, "One"), s(1.2, 2, "two."), s(10, 11, "Three.")]}
    assert transcribe.to_txt(result) == "One two.\n\nThree.\n"
    assert transcribe.to_txt({"segments": []}) == "\n"


def words_of(start, text, step=0.4, pauses=None):
    """Word timestamps for `text`, one word every `step` s; pauses = {word index: extra pause before it}."""
    out, t = [], start
    for i, w in enumerate(text.split()):
        t += (pauses or {}).get(i, 0)
        out.append([round(t, 2), round(t + step - 0.1, 2), " " + w])
        t += step
    return out


def ws(start, text, **kw):
    """A segment with word timestamps, like Whisper returns it with word_timestamps=True."""
    words = words_of(start, text, **kw)
    return {"start": words[0][0], "end": words[-1][1], "text": text, "words": words}


# ---------- paragraph length ----------


def test_long_speech_without_punctuation_stays_within_the_limit():
    # 70 segments of ~60 characters, no sentence ends, no pauses: the old rule produced one 4000+ character block
    segments = [s(i * 4, i * 4 + 3.9, f"segment {i:02d} " + "words without any punctuation " * 2) for i in range(70)]
    longest_segment = max(len(x["text"].strip()) for x in segments)
    paras = transcribe.paragraphs(segments, gap=1.5, max_chars=1000)
    assert len(paras) >= 5
    assert all(len(p) <= 1000 + longest_segment for p in paras), [len(p) for p in paras]
    assert all(len(p) <= 1000 for p in paras)  # in fact the cut always comes before the limit
    assert " ".join(paras) == " ".join(x["text"].strip() for x in segments)  # nothing lost or reordered


def test_cut_prefers_the_last_sentence_end():
    a, b = "a" * 29, "b" * 28 + "."
    segments = [s(0, 1, a), s(1, 2, b), s(2, 3, a), s(3, 4, b), s(4, 5, a), s(5, 6, a)]
    paras = transcribe.paragraphs(segments, gap=1.5, max_chars=130)
    assert paras[0].endswith(b) and len(paras[0]) == 4 * 30 - 1  # cut after the second sentence end, not the first


def test_without_sentence_ends_the_cut_goes_where_the_pause_is_biggest():
    t = "x" * 29
    starts = [0, 0.5, 1.9, 3.0, 4.5, 5.0]  # 0.5 s each; pauses after them: 0, 0.9, 0.6, 1.0 (the biggest), 0
    segments = [s(st, st + 0.5, t) for st in starts]
    paras = transcribe.paragraphs(segments, gap=1.5, max_chars=130)  # 4 segments fit (119 chars), 5 do not
    # the cut may go after segment 3 or 4 (both keep half the limit); after 4 comes the bigger pause
    assert [(len(p) + 1) // 30 for p in paras] == [4, 2]


def test_a_single_segment_longer_than_the_limit_is_kept_whole():
    huge = "y" * 300
    assert transcribe.paragraphs([s(0, 1, "Short."), s(1, 2, huge)], gap=1.5, max_chars=100) == ["Short.", huge]


def test_without_sentence_ends_only_pauses_and_the_limit_split():
    segments = [s(i, i + 1, "x" * 30) for i in range(10)]  # no pauses, no punctuation
    assert transcribe.paragraphs(segments, gap=1.5, max_chars=10_000) == [" ".join(["x" * 30] * 10)]


def test_empty_segments_are_skipped():
    segments = [s(0, 1, "One"), s(1, 2, "  "), s(2, 3, "two")]
    assert transcribe.paragraphs(segments, gap=1.5, max_chars=1000) == ["One two"]


# ---------- pauses between words ----------


def test_pause_between_words_inside_a_segment_starts_a_paragraph():
    # one Whisper segment that spans the minutes the other person was talking (inaudible in the recording)
    seg = ws(10, "everything in detail project Sure, with you the description", pauses={4: 180})
    assert transcribe.paragraphs([seg], gap=1.5, max_chars=1000) == [
        "everything in detail project",
        "Sure, with you the description",
    ]


def test_short_pause_between_words_does_not_split():
    seg = ws(0, "one two three four", pauses={2: 1.0})  # 1.1 s between "two" and "three"
    assert transcribe.paragraphs([seg], gap=1.5, max_chars=1000) == ["one two three four"]


def test_segment_end_moved_onto_the_next_speech_is_corrected_by_words():
    # Whisper's segment end says 30.0 (no pause), the last word really ends at 12.3: the pause is 17.7 s
    first = ws(10, "how many years you stayed there")
    first["end"] = 30.0
    second = ws(30, "No, cool")
    assert transcribe.paragraphs([first, second], gap=1.5, max_chars=1000) == [
        "how many years you stayed there",
        "No, cool",
    ]


def test_words_on_the_wrong_side_of_a_pause_are_moved_back():
    # faster-whisper put "Good" before the 2 s pause although it was said after it
    prev = ws(0, "Thank you, that is all.")
    stray = [[2.0, 2.9, " Good"]]
    rest = words_of(5.0, "afternoon. This is a test.")
    seg = {"start": 2.0, "end": rest[-1][1], "text": "Good afternoon. This is a test.", "words": stray + rest}
    assert transcribe.paragraphs([prev, seg], gap=1.5, max_chars=1000) == [
        "Thank you, that is all.",
        "Good afternoon. This is a test.",
    ]
    # and the other way round: the end of a sentence landed after the pause
    before = ws(0, "We talked about the")
    after = ws(5, "project. Then we moved on.")
    assert transcribe.paragraphs([before, after], gap=1.5, max_chars=1000) == [
        "We talked about the project.",
        "Then we moved on.",
    ]


def test_thinking_pause_in_the_middle_of_a_phrase_does_not_break():
    seg = ws(0, "and then we moved to the next topic.", pauses={4: 3.0})  # "moved ... to": 3.1 s
    assert transcribe.paragraphs([seg], gap=1.5, max_chars=1000, mid_gap=6) == ["and then we moved to the next topic."]
    long = ws(0, "and then we moved to the next topic.", pauses={4: 8.0})  # the other person spoke meanwhile
    assert transcribe.paragraphs([long], gap=1.5, max_chars=1000, mid_gap=6) == [
        "and then we moved",
        "to the next topic.",
    ]


def test_after_a_sentence_end_the_short_gap_is_enough():
    seg = ws(0, "We are done. Next question.", pauses={3: 2.0})
    assert transcribe.paragraphs([seg], gap=1.5, max_chars=1000, mid_gap=6) == ["We are done.", "Next question."]


def test_unpunctuated_segments_join_across_a_thinking_pause_in_lower_case():
    segments = [s(0, 2, "давай немножко"), s(5, 7, "Усложним себе задачу"), s(30, 32, "Хорошо, понял.")]
    assert transcribe.paragraphs(segments, gap=1.5, max_chars=1000, mid_gap=6) == [
        "давай немножко усложним себе задачу",
        "Хорошо, понял.",
    ]


def test_mid_gap_defaults_to_the_plain_gap():
    segments = [s(0, 2, "давай немножко"), s(5, 7, "усложним")]
    assert transcribe.paragraphs(segments, gap=1.5, max_chars=1000) == ["давай немножко", "усложним"]


def test_txt_uses_the_mid_sentence_setting(monkeypatch):
    monkeypatch.setattr(transcribe.settings, "paragraph_gap_seconds", 1.5)
    monkeypatch.setattr(transcribe.settings, "mid_sentence_gap_seconds", 6.0)
    monkeypatch.setattr(transcribe.settings, "hotwords", "")
    result = {"segments": [s(0, 1, "we use"), s(4, 5, "Queues here."), s(7, 8, "Next.")]}
    assert transcribe.to_txt(result) == "we use queues here.\n\nNext.\n"


def test_names_keep_their_capital_letter():
    # "Kafka" and "Варшаве" are capitalized in the middle of a phrase elsewhere in the recording: names
    segments = [
        s(0, 1, "мы взяли"),
        s(1, 2, "Kafka и потом"),
        s(2, 3, "Варшаве офис."),
        s(9, 10, "Сначала была Kafka, а офис в Варшаве."),
    ]
    assert (
        transcribe.paragraphs(segments, gap=1.5, max_chars=1000, mid_gap=6)[0] == "мы взяли Kafka и потом Варшаве офис."
    )
    # a term from the glossary keeps its capital even if it is never written mid-phrase
    two = [s(0, 1, "мы используем"), s(1, 2, "Redis для кэша.")]
    assert transcribe.paragraphs(two, gap=1.5, max_chars=1000) == ["мы используем redis для кэша."]
    assert transcribe.paragraphs(two, gap=1.5, max_chars=1000, hotwords="Redis, Kafka") == [
        "мы используем Redis для кэша."
    ]


def test_old_results_without_words_still_work():
    assert transcribe.paragraphs([s(0, 1, "One."), s(5, 6, "Two.")], gap=1.5, max_chars=1000) == ["One.", "Two."]


# ---------- capital letters after joining ----------


def test_capital_letter_is_lowered_when_the_sentence_continues():
    segments = [s(0, 1, "\u2026больше и больше"), s(1, 2, "Вот"), s(2, 3, "Может есть какие-то варианты.")]
    assert transcribe.paragraphs(segments, gap=1.5, max_chars=1000) == [
        "\u2026больше и больше вот может есть какие-то варианты."
    ]


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        ("REST API тоже", "REST API тоже"),  # all-caps word
        ("PostgreSQL и Redis", "PostgreSQL и Redis"),  # capitals inside the word
        ("RabbitMQ", "RabbitMQ"),
        ("I think so", "I think so"),  # English "I"
        ("Я думаю", "я думаю"),  # one-letter Russian word is not an acronym
        ("\u00abКонечно\u00bb, сказал", "\u00abконечно\u00bb, сказал"),  # a quote before the word
        ("2024 год", "2024 год"),
    ],
)
def test_exceptions_keep_their_capitals(second, expected):
    assert transcribe.paragraphs([s(0, 1, "мы используем"), s(1, 2, second)], gap=1.5, max_chars=1000) == [
        "мы используем " + expected
    ]


def test_capital_is_kept_after_a_sentence_end():
    for end in (".", "?", "!", "\u2026", "?\u00bb"):
        assert transcribe.paragraphs([s(0, 1, "Да" + end), s(1, 2, "Вот так")], gap=1.5, max_chars=1000) == [
            f"Да{end} Вот так"
        ]


# ---------- glossary passed to the model ----------


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def transcribe(self, path, **kwargs):
        self.kwargs = kwargs
        info = SimpleNamespace(language="ru", language_probability=1.0, duration=1.0, duration_after_vad=1.0)
        return iter([]), info


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(transcribe, "load_model", lambda: model)
    return model


def test_empty_glossary_leaves_recognition_as_it_was(fake_model, monkeypatch):
    monkeypatch.setattr(transcribe.settings, "hotwords", "")
    monkeypatch.setattr(transcribe.settings, "initial_prompt", "")
    monkeypatch.setattr(transcribe.settings, "split_on_word_gaps", False)
    transcribe.transcribe("x.wav", "ru")
    assert "hotwords" not in fake_model.kwargs and "initial_prompt" not in fake_model.kwargs
    assert fake_model.kwargs["condition_on_previous_text"] is False
    assert fake_model.kwargs["word_timestamps"] is False


def test_word_timestamps_follow_the_setting(fake_model, monkeypatch):
    monkeypatch.setattr(transcribe.settings, "split_on_word_gaps", True)
    transcribe.transcribe("x.wav", "ru")
    assert fake_model.kwargs["word_timestamps"] is True


def test_glossary_is_logged_by_length_only(fake_model, monkeypatch, caplog):
    monkeypatch.setattr(transcribe.settings, "hotwords", "Kafka, Redis")
    monkeypatch.setattr(transcribe.settings, "initial_prompt", "")
    with caplog.at_level("INFO", logger="localscribe.transcribe"):
        transcribe.transcribe("x.wav", "ru")
    assert "hotwords 12 chars, initial_prompt off" in caplog.text
    assert "Kafka" not in caplog.text


def test_glossary_is_passed_when_set(fake_model, monkeypatch):
    monkeypatch.setattr(transcribe.settings, "hotwords", "Kafka, Redis")
    monkeypatch.setattr(transcribe.settings, "initial_prompt", "Interview")
    transcribe.transcribe("x.wav", "ru")
    assert fake_model.kwargs["hotwords"] == "Kafka, Redis"
    assert fake_model.kwargs["initial_prompt"] == "Interview"


def test_config_reads_the_new_settings(tmp_path, monkeypatch):
    from app import config

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[transcription]\nhotwords = " Kafka "\n'
        "[output]\nparagraph_gap_seconds = 2\nmax_paragraph_chars = 500\nsplit_on_word_gaps = false\n"
        "mid_sentence_gap_seconds = 10\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CONFIG_PATH", cfg_file)
    cfg = config.load()
    assert (cfg.hotwords, cfg.initial_prompt, cfg.paragraph_gap_seconds, cfg.max_paragraph_chars) == (
        "Kafka",
        "",
        2.0,
        500,
    )
    assert cfg.split_on_word_gaps is False
    assert cfg.mid_sentence_gap_seconds == 10.0
    assert config.Config().mid_sentence_gap_seconds == 6.0
    defaults = config.Config()
    assert (defaults.paragraph_gap_seconds, defaults.max_paragraph_chars, defaults.split_on_word_gaps) == (
        1.5,
        1000,
        True,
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
