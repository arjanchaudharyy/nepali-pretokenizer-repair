"""FLORES decontamination (box/prep.py) and the byte-budget document reader (box/pretok.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import prep
import pretok

SENT = "one two three four five six seven eight nine ten eleven"  # 11 words -> two 10-grams


@pytest.fixture
def grams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[set[int], int]:
    for split in ("dev", "devtest"):
        (tmp_path / split).mkdir()
    (tmp_path / "dev" / "eng_Latn.dev").write_text(SENT + "\nshort line\n", encoding="utf-8")
    (tmp_path / "devtest" / "eng_Latn.devtest").write_text("too few words here\n", encoding="utf-8")
    # decomposed in FLORES; flores_grams NFC-normalizes it
    (tmp_path / "dev" / "npi_Deva.dev").write_text("", encoding="utf-8")
    (tmp_path / "devtest" / "npi_Deva.devtest").write_text(
        "a b c d e f g h i café\n", encoding="utf-8")
    monkeypatch.setattr(prep, "FL", tmp_path)
    return prep.flores_grams(["eng_Latn", "npi_Deva"])


def test_flores_grams_counts_sentences_and_ngrams(grams: tuple[set[int], int]) -> None:
    g, n = grams
    assert n == 4  # non-empty lines across dev and devtest of both languages
    assert len(g) == 3  # 2 from the 11-word sentence, 1 from the 10-word one


def test_contaminated_detects_a_shared_10gram(grams: tuple[set[int], int]) -> None:
    g, _ = grams
    assert prep.contaminated("prefix words " + SENT + " suffix", g)
    assert prep.contaminated("two three four five six seven eight nine ten eleven", g)
    # whitespace differences do not matter: the check is over whitespace-split words
    assert prep.contaminated("one  two\tthree four five\nsix seven eight nine ten", g)


def test_contaminated_ignores_partial_overlap(grams: tuple[set[int], int]) -> None:
    g, _ = grams
    assert not prep.contaminated("one two three four five six seven eight nine", g)  # 9-gram
    assert not prep.contaminated("one two three four five six seven eight nine TEN", g)
    assert not prep.contaminated("", g)


def test_contaminated_matches_after_nfc(grams: tuple[set[int], int]) -> None:
    g, _ = grams
    assert prep.contaminated("a b c d e f g h i café", g)


def test_pretok_docs_stops_at_byte_budget(tmp_path: Path) -> None:
    p = tmp_path / "c.jsonl"
    texts = ["नेपाली", "abc", "defg", "hij"]
    p.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts), encoding="utf-8")
    out, got = pretok.docs(p, 20)  # 18 bytes, then 21 >= 20
    assert out == ["नेपाली", "abc"] and got == 21
    out, got = pretok.docs(p, 10**9)
    assert out == texts and got == sum(len(t.encode("utf-8")) for t in texts)
