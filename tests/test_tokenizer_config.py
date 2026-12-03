"""Regex extraction / replacement in tokenizer.json configs, classification, and pre-token floors.

Uses an in-memory byte-level BPE with no merges (one token per UTF-8 byte); nothing is downloaded.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer

import floorcheck
import released_extensions as rel
import retrofit_tok
import tok_registry
from conftest import PAT_A, build_tokenizer

NE = "नेपाली भाषा"
EN = "The quick brown fox."


# ------------------------------------------------------------ regex extraction
def test_split_regexes_finds_the_split_pattern(tiny_tokenizer: Tokenizer, tiny_cfg: dict[str, Any]) -> None:
    assert floorcheck.split_regexes(tiny_tokenizer) == [PAT_A]
    assert rel.split_regexes(tiny_cfg) == [PAT_A]
    assert retrofit_tok.base_regex(tiny_cfg) == PAT_A


def test_base_regex_requires_exactly_one_split(tiny_cfg: dict[str, Any]) -> None:
    cfg = copy.deepcopy(tiny_cfg)
    cfg["pre_tokenizer"]["pretokenizers"].append(copy.deepcopy(cfg["pre_tokenizer"]["pretokenizers"][0]))
    with pytest.raises(AssertionError):
        retrofit_tok.base_regex(cfg)
    assert rel.split_regexes(cfg) == [PAT_A, PAT_A]


def test_set_regex_rewrites_the_pattern_and_the_tokenizer_loads(tiny_cfg: dict[str, Any]) -> None:
    cfg = copy.deepcopy(tiny_cfg)
    retrofit_tok.set_regex(cfg, retrofit_tok.repaired(PAT_A))
    assert retrofit_tok.base_regex(cfg) == retrofit_tok.PAT_B
    tk = Tokenizer.from_str(json.dumps(cfg))
    pieces = [p for p, _ in tk.pre_tokenizer.pre_tokenize_str(NE)]
    assert len(pieces) == 2  # one pre-token per Nepali word after the repair


# -------------------------------------------------------------- classification
@pytest.mark.parametrize(("regexes", "kind"), [
    ([], "no-regex"),
    ([PAT_A], "letter-regex"),
    ([retrofit_tok.PAT_B], "mark-regex"),
    ([r"\w+|\s+"], "mark-regex"),
    ([r"[^\w\s]+| ?\p{L}+"], "letter-regex"),  # [^\w is a negated class, not a word class
    ([r"\p{N}+|\s+"], "other-regex"),
])
def test_tok_registry_classify(regexes: list[str], kind: str) -> None:
    assert tok_registry.classify(regexes) == kind


def test_floorcheck_regex_class() -> None:
    assert floorcheck.regex_class([]).startswith("none")
    assert floorcheck.regex_class([PAT_A]) == "letters-only (\\p{L}+)"
    assert floorcheck.regex_class([retrofit_tok.PAT_B]) == "mark-aware"
    assert floorcheck.regex_class([r"\w+"]) == "mark-aware"
    assert floorcheck.regex_class([r"\p{N}+"]) == "other"


def test_released_extensions_letters_only() -> None:
    assert rel.letters_only(PAT_A)
    assert not rel.letters_only(retrofit_tok.PAT_B)
    assert not rel.letters_only(r"\w+| ?\p{L}+")
    assert not rel.letters_only(r"\p{N}+")


# --------------------------------------------------------- loader + fertility
def test_tok_registry_load_file(tiny_tokenizer_json: Path) -> None:
    t = tok_registry.load_file(str(tiny_tokenizer_json), "tiny")
    assert t["name"] == "tiny" and t["family"] == "this work"
    assert t["regexes"] == [PAT_A] and t["kind"] == "letter-regex"
    assert t["vocab"] == 256
    ids = t["encode"](NE + " " + EN)
    assert len(ids) == len((NE + " " + EN).encode("utf-8"))  # byte-level, no merges
    assert t["decode"](ids) == NE + " " + EN


def test_n_tokens_and_n_pretokens(tiny_tokenizer: Tokenizer) -> None:
    sents = [NE, EN]
    assert rel.n_tokens(tiny_tokenizer, sents) == sum(len(s.encode("utf-8")) for s in sents)
    # PAT_A: "न" "ेप" "ाल" "ी" " भ" "ाष" "ा" = 7; English: The, quick, brown, fox, "." = 5
    assert rel.n_pretokens(tiny_tokenizer, [NE]) == 7
    assert rel.n_pretokens(tiny_tokenizer, [EN]) == 5
    repaired = build_tokenizer(retrofit_tok.PAT_B)
    assert rel.n_pretokens(repaired, [NE]) == 2
    assert rel.n_pretokens(repaired, [EN]) == 5
    # the floor: tokens can never be fewer than pre-tokens
    for tk in (tiny_tokenizer, repaired):
        assert rel.n_tokens(tk, sents) >= rel.n_pretokens(tk, sents)


def test_describe_counts_vocab_and_merge_changes(tiny_cfg: dict[str, Any]) -> None:
    base = copy.deepcopy(tiny_cfg)
    ext = copy.deepcopy(tiny_cfg)
    ext["model"]["vocab"]["ab"] = 256
    ext["model"]["merges"] = [["a", "b"]]
    ext["added_tokens"] = [
        {"id": 257, "content": "<x>", "special": True},
        {"id": 258, "content": "नेपाली", "special": False},
    ]
    info = rel.describe(base, ext)
    assert info["base_model_vocab"] == 256 and info["ext_model_vocab"] == 257
    assert info["base_merges"] == 0 and info["ext_merges"] == 1
    assert info["base_strings_kept"] == 256 and info["base_ids_kept"] == 256
    assert info["new_vocab_entries"] == 1
    assert info["new_added_tokens"] == 2 and info["new_added_nonspecial"] == 1


def test_describe_accepts_string_and_list_merges(tiny_cfg: dict[str, Any]) -> None:
    base = copy.deepcopy(tiny_cfg)
    base["model"]["merges"] = ["a b"]
    ext = copy.deepcopy(tiny_cfg)
    ext["model"]["merges"] = [["a", "b"], ["c", "d"]]
    info = rel.describe(base, ext)
    assert info["base_merges_kept"] == 1 and info["ext_merges"] == 2


# ------------------------------------------------------------------ floorcheck
def test_floorcheck_main_on_text_file(tmp_path: Path, tiny_tokenizer_json: Path,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    txt = tmp_path / "ne.txt"
    txt.write_text(NE + "\n\n" + NE + "\n", encoding="utf-8")
    floorcheck.main(str(tiny_tokenizer_json), str(txt))
    out = capsys.readouterr().out
    fields = {line[:17].strip(): line[17:].split()[0] for line in out.splitlines()}
    assert fields["regex class"] == "letters-only"
    assert fields["lines"] == "2"  # the blank line is dropped
    assert fields["tokens"] == f"{2 * len(NE.encode('utf-8')):,}"  # one token per byte
    assert fields["floor"] == "14"  # 7 pre-tokens per line under the letters-only regex
    assert fields["tokens / floor"] == f"{62 / 14:.3f}"
    assert fields["repaired floor"] == "4"  # one pre-token per word after the repair
    assert "(extra room from the repair: 3.50x)" in out
    assert "premium" not in fields  # no parallel English for a plain text file
