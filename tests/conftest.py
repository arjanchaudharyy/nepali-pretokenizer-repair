"""Shared fixtures. No network: the tokenizer is built in memory from a byte alphabet."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

ROOT = Path(__file__).resolve().parent.parent


def _ceiling_patterns() -> dict[str, str]:
    """Read PAT_A / PAT_B from ceiling.py without running it (it reads FLORES at import)."""
    tree = ast.parse((ROOT / "ceiling.py").read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("PAT_A", "PAT_B") and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                out[name] = node.value.value
    return out


_PATS = _ceiling_patterns()
# The Llama-3 family letters-only pattern (paper: "PAT_A") and its repair ("PAT_B").
PAT_A: str = _PATS["PAT_A"]
PAT_B_CEILING: str = _PATS["PAT_B"]
# Qwen2/3 variant: single-digit \p{N} instead of \p{N}{1,3}.
PAT_QWEN = PAT_A.replace(r"\p{N}{1,3}", r"\p{N}")


def build_tokenizer(pattern: str) -> Tokenizer:
    """Byte-level BPE with no merges: one token per UTF-8 byte, Split(pattern) pre-tokenizer."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    return tk


@pytest.fixture
def tiny_tokenizer() -> Tokenizer:
    return build_tokenizer(PAT_A)


@pytest.fixture
def tiny_tokenizer_json(tmp_path: Path, tiny_tokenizer: Tokenizer) -> Path:
    p = tmp_path / "tokenizer.json"
    tiny_tokenizer.save(str(p))
    return p


@pytest.fixture
def tiny_cfg(tiny_tokenizer: Tokenizer) -> dict[str, Any]:
    return json.loads(tiny_tokenizer.to_str())
