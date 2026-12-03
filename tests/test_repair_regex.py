"""The mark-aware repair of the letters-only pre-tokenizer regex."""
from __future__ import annotations

import pytest
import regex

import floorcheck
import retrofit_tok
from conftest import PAT_A, PAT_B_CEILING, PAT_QWEN

A = regex.compile(PAT_A)
B = regex.compile(retrofit_tok.PAT_B)
MARK = regex.compile(r"\p{M}")

NEPALI_WORDS = ["नेपाली", "भाषा", "विद्यालय", "क्षेत्र", "सरकार", "प्रधानमन्त्री", "हुनुहुन्छ"]
NEPALI_SENTENCES = [
    "मेरो नाम राम हो।",
    "नेपाली भाषा देवनागरी लिपिमा लेखिन्छ।",
    "काठमाडौं नेपालको राजधानी हो, जहाँ २०२४ मा १५ लाख मानिस थिए।",
]
ENGLISH = [
    "The quick brown fox jumps over the lazy dog.",
    "It's what they'd've done: we're sure you'll see I'm right.",
    "Prices rose 12.5% in 2024 -- from $1,234 to $1,388!",
    "def f(x):\n    return x**2  # square\n\n\tdone",
    "URL: https://example.com/a?b=c&d=e#frag",
    "Ünïcödé café naïve façade, Straße, ñandú",  # precomposed (NFC) Latin letters
    "Привет, мир! Γειά σου κόσμε. 你好，世界。",
    "   leading and trailing spaces   ",
    "line1\r\nline2\n\n\nline3",
]


def test_repaired_llama_pattern_equals_pat_b() -> None:
    # retrofit_tok.repaired's docstring states this equality; the code does not assert it.
    assert retrofit_tok.repaired(PAT_A) == retrofit_tok.PAT_B


def test_pat_b_copies_agree() -> None:
    assert PAT_B_CEILING == retrofit_tok.PAT_B


def test_floorcheck_repair_matches_retrofit_repair() -> None:
    assert floorcheck.repaired(PAT_A) == retrofit_tok.repaired(PAT_A)
    assert floorcheck.repaired(PAT_QWEN) == retrofit_tok.repaired(PAT_QWEN)


def test_repair_touches_only_the_two_classes() -> None:
    rep = retrofit_tok.repaired(PAT_QWEN)
    assert r"[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+" in rep
    assert r" ?[^\s\p{L}\p{M}\p{N}]+" in rep
    # every other alternative is byte-identical
    old, new = PAT_QWEN.split("|"), rep.split("|")
    assert len(old) == len(new)
    changed = [i for i, (x, y) in enumerate(zip(old, new)) if x != y]
    assert len(changed) == 2
    assert r"|\p{N}|" in rep


def test_floorcheck_repairs_possessive_variant() -> None:
    pat = r"[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+"
    assert floorcheck.repaired(pat) == r"[^\r\n\p{L}\p{M}\p{N}]?+[\p{L}\p{M}]++|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+"


def test_floorcheck_repairs_gpt2_pattern() -> None:
    gpt2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    rep = floorcheck.repaired(gpt2)
    assert r" ?[\p{L}\p{M}]+" in rep
    assert regex.compile(rep).findall("नेपाली भाषा") == ["नेपाली", " भाषा"]


def test_retrofit_repair_rejects_pattern_without_letter_class() -> None:
    with pytest.raises(AssertionError, match="pattern did not change"):
        retrofit_tok.repaired(r"\w+|\s+")


@pytest.mark.parametrize("word", NEPALI_WORDS)
def test_original_regex_cuts_nepali_words(word: str) -> None:
    pieces = A.findall(word)
    assert len(pieces) > 1
    assert "".join(pieces) == word
    # at least one piece starts with a vowel sign / virama (a cut syllable)
    assert any(MARK.match(p) for p in pieces[1:]) or any(MARK.match(p[-1:]) for p in pieces)


@pytest.mark.parametrize("word", NEPALI_WORDS)
def test_repaired_regex_keeps_matras_and_virama_inside_word(word: str) -> None:
    assert B.findall(word) == [word]
    assert B.findall(" " + word) == [" " + word]


@pytest.mark.parametrize("s", NEPALI_SENTENCES)
def test_repaired_regex_one_pretoken_per_nepali_word(s: str) -> None:
    pieces = B.findall(s)
    assert "".join(pieces) == s
    words = [p.strip() for p in pieces if regex.search(r"[ऀ-ॿ]", p) and not regex.fullmatch(r"\s*[०-९।]+", p)]
    letters = [w for w in s.replace("।", " ").replace(",", " ").split() if regex.search(r"[\p{L}]", w)]
    assert words == letters
    assert len(A.findall(s)) > len(pieces)
    # no repaired pre-token starts with a combining mark
    assert not any(MARK.match(p) for p in pieces)


def test_danda_and_devanagari_digits_split_off() -> None:
    assert B.findall("हो। २०२४") == ["हो", "।", " ", "२०२", "४"]


@pytest.mark.parametrize("s", ENGLISH)
def test_english_pretokens_unchanged(s: str) -> None:
    assert not MARK.search(s)  # precondition: identity holds only for text without combining marks
    assert A.findall(s) == B.findall(s)
    assert regex.compile(PAT_QWEN).findall(s) == regex.compile(retrofit_tok.repaired(PAT_QWEN)).findall(s)


def test_decomposed_accent_is_where_the_two_regexes_differ() -> None:
    s = "café au lait"
    assert MARK.search(s)
    assert A.findall(s) != B.findall(s)
    assert B.findall(s)[0] == "café"
