"""Byte-level helpers and the target-script merge filter in box/retrofit_tok_xl.py."""
from __future__ import annotations

from typing import Callable

import pytest
from tokenizers import pre_tokenizers

import retrofit_tok_xl as xl

BYTE_TO_UNI = {b: c for c, b in xl.byte_decoder().items()}


def bl(b: bytes) -> str:
    """Bytes -> GPT-2 byte-level token string (what vocab/merges store)."""
    return "".join(BYTE_TO_UNI[x] for x in b)


def test_byte_decoder_is_a_bijection_on_bytes() -> None:
    dec = xl.byte_decoder()
    assert len(dec) == 256
    assert sorted(dec.values()) == list(range(256))
    assert set(dec) == set(pre_tokenizers.ByteLevel.alphabet())


def test_byte_decoder_matches_tokenizers_byte_level() -> None:
    pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    for s in ["é", " नेपाली", "a\tb\n", "ক্ষ"]:
        (piece, _), = pre.pre_tokenize_str(s)
        assert xl.byte_decoded(piece) == s
        assert bl(s.encode("utf-8")) == piece


@pytest.fixture(scope="module")
def deva_frag() -> Callable[[str], bool]:
    return xl.make_filter("Deva", True)[1]


@pytest.fixture(scope="module")
def deva_strict() -> Callable[[str], bool]:
    return xl.make_filter("Deva", False)[1]


NA = "न".encode("utf-8")  # E0 A4 A8


def test_filter_keeps_complete_target_characters(deva_frag: Callable[[str], bool],
                                                deva_strict: Callable[[str], bool]) -> None:
    for s in ["न", " नेपाली", "ेप"]:
        assert deva_frag(bl(s.encode("utf-8")))
        assert deva_strict(bl(s.encode("utf-8")))


def test_filter_rejects_ascii_and_other_scripts(deva_frag: Callable[[str], bool]) -> None:
    for s in ["hello", " the", "ক", "é", " Привет"]:
        assert not deva_frag(bl(s.encode("utf-8")))


def test_filter_fragment_rule(deva_frag: Callable[[str], bool], deva_strict: Callable[[str], bool]) -> None:
    lead = bl(b" " + NA[:1])  # " " + lead byte: the typical space-initial word fragment
    tail = bl(NA[1:])  # proper suffix at token start
    assert deva_frag(lead) and not deva_strict(lead)
    assert deva_frag(tail) and not deva_strict(tail)
    assert deva_frag(bl(NA + NA[:2]))  # complete char then proper prefix at the end


def test_filter_rejects_misplaced_fragments(deva_frag: Callable[[str], bool]) -> None:
    assert not deva_frag(bl(NA[:2] + b"a"))  # prefix not at token end
    assert not deva_frag(bl(b"a" + NA[1:]))  # suffix not at token start
    assert not deva_frag(bl("ক".encode("utf-8")[:2]))  # prefix of a Bengali char


def test_filter_regex_matches_script_block() -> None:
    rx, _ = xl.make_filter("Deva", True)
    assert rx.search("नेपाली") and not rx.search("abc")
