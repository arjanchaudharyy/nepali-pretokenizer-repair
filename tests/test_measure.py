"""Token premium, tokens-per-word inputs and akshara-integrity diagnostics in measure.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import measure


def char_tok(name: str = "chars") -> dict[str, Any]:
    """One token per code point, with HF-style character offsets."""
    return dict(name=name, family="test", vocab=0x110000, kind="no-regex", regexes=[],
                encode=lambda t: [ord(c) for c in t],
                decode=lambda ids: "".join(chr(i) for i in ids),
                decode_bytes=None,
                _offsets=lambda t: [(i, i + 1) for i in range(len(t))])


def byte_tok() -> dict[str, Any]:
    """One token per UTF-8 byte, tiktoken-style (decode_bytes)."""
    return dict(decode_bytes=lambda i: bytes([i]))


def measure_ids(text: str) -> list[int]:
    return [ord(c) for c in text]


# ------------------------------------------------------------------ boundaries
def test_boundaries_byte_mode_counts_intra_codepoint_cuts() -> None:
    text = "aé"  # 61 | C3 A9
    ids = list(text.encode("utf-8"))
    starts, intra = measure.boundaries(byte_tok(), text, ids)
    assert starts == [1]  # the token at byte 1 starts code point 1
    assert intra == 1  # the token at byte 2 starts inside "é"


def test_boundaries_byte_mode_devanagari() -> None:
    text = "नेपाली"  # 6 code points, 3 bytes each
    starts, intra = measure.boundaries(byte_tok(), text, list(text.encode("utf-8")))
    assert starts == [1, 2, 3, 4, 5]
    assert intra == 12


def test_boundaries_offset_mode() -> None:
    tok = dict(_offsets=lambda t: [(0, 1), (0, 1), (1, 2), (2, 4)])
    starts, intra = measure.boundaries(tok, "abcd", [0, 1, 2, 3])
    assert starts == [1, 2]
    assert intra == 1  # second token shares its start with the first


# ------------------------------------------------------------------- integrity
def test_integrity_counts_mark_initial_tokens() -> None:
    text = "नेपाली"  # न े प ा ल ी : three vowel signs
    r = measure.integrity(char_tok(), [text], [measure_ids(text)])
    assert r == pytest.approx(dict(mark_initial=3 / 6, break_rate=3 / 5, intra_cp=0.0))


def test_integrity_counts_cut_after_virama() -> None:
    text = "क्ष"  # क ् ष : cut before the virama (a mark) and after it (conjunct)
    r = measure.integrity(char_tok(), [text], [measure_ids(text)])
    assert r == pytest.approx(dict(mark_initial=1 / 3, break_rate=2 / 2, intra_cp=0.0))


def test_integrity_whole_word_tokens_have_no_breaks() -> None:
    text = "नेपाली भाषा"
    tok = dict(_offsets=lambda t: [(0, 6), (6, 11)])
    r = measure.integrity(tok, [text], [[0, 1]])
    assert r == dict(mark_initial=0.0, break_rate=0.0, intra_cp=0.0)


def test_integrity_returns_none_when_offsets_fail() -> None:
    def boom(_: str) -> list[tuple[int, int]]:
        raise RuntimeError("no offsets")
    assert measure.integrity(dict(_offsets=boom), ["x"], [[1]]) is None


# ------------------------------------------------------------------- bootstrap
def test_boot_ratio_constant_ratio_has_zero_width_ci() -> None:
    b = np.array([3, 5, 7, 11, 13], dtype=np.int64)
    lo, hi = measure.boot_ratio(2 * b, b, B=200)
    assert lo == pytest.approx(2.0) and hi == pytest.approx(2.0)


def test_boot_ratio_is_deterministic_and_brackets_point_estimate() -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(10, 100, size=50)
    b = rng.integers(10, 100, size=50)
    r1 = measure.boot_ratio(a, b)
    assert r1 == measure.boot_ratio(a, b)
    assert r1 != measure.boot_ratio(a, b, seed=1)
    assert r1[0] < a.sum() / b.sum() < r1[1]


# --------------------------------------------------------------- data loading
@pytest.fixture
def flores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "devtest"
    d.mkdir()
    (d / "eng_Latn.devtest").write_text("the café is open\nhello world\n", encoding="utf-8")
    (d / "npi_Deva.devtest").write_text("नेपाली भाषा राम्रो छ\nनमस्ते संसार\n", encoding="utf-8")
    monkeypatch.setattr(measure, "FL", tmp_path)
    return tmp_path


def test_load_split_normalizes_to_nfc(flores: Path) -> None:
    en = measure.load_split("devtest", "eng_Latn")
    assert en == ["the café is open", "hello world"]
    assert "́" not in en[0]


def test_run_premium_and_words(flores: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = measure.run([char_tok()], langs=["npi_Deva", "eng_Latn"])
    assert len(rows) == 1
    row = rows[0]
    ne, en = row["premium"]["npi_Deva"], row["premium"]["eng_Latn"]
    ne_text = ["नेपाली भाषा राम्रो छ", "नमस्ते संसार"]
    en_text = ["the café is open", "hello world"]
    assert ne["tokens"] == sum(map(len, ne_text)) and en["tokens"] == sum(map(len, en_text))
    assert ne["words"] == 6 and en["words"] == 6
    assert ne["chars"] == ne["tokens"]
    assert ne["bytes"] == sum(len(s.encode("utf-8")) for s in ne_text)
    assert ne["premium"] == pytest.approx(ne["tokens"] / en["tokens"])
    assert en["premium"] == 1.0 and en["lo"] == en["hi"] == 1.0
    assert ne["lo"] <= ne["premium"] <= ne["hi"]
    # tokens-per-word (fertility) follows from the same fields
    assert ne["tokens"] / ne["words"] == pytest.approx(sum(map(len, ne_text)) / 6)
    assert row["lossless"] == {"npi_Deva": True, "eng_Latn": True}
    # integrity is computed only for abugida scripts
    assert set(row["integrity"]) == {"npi_Deva"}
    assert row["integrity"]["npi_Deva"]["mark_initial"] > 0
    assert "ne/en=" in capsys.readouterr().out


def test_attach_offsets_uses_backend_tokenizer(tiny_tokenizer: Any) -> None:
    tok = measure.attach_offsets({"_tk": tiny_tokenizer, "decode_bytes": None})
    assert tok["_offsets"]("ab") == [(0, 1), (1, 2)]
    passthrough = {"decode_bytes": lambda i: b""}
    assert "_offsets" not in measure.attach_offsets(passthrough)
