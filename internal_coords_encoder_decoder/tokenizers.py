"""Tokenization of SMILES / SELFIES strings.

The token list produced here is the single source of truth for "token position"
throughout the project: the preprocessing stores, for every atom, the index of the
token that introduces it, and the decoder gathers encoder states at those indices.
Both `tokenize()` and the `SequenceTokenizer` therefore share one implementation.

Vocabulary JSON layout (as in mol3d_data/{smiles,selfies}_vocab.json):
    {"tokens": [...], "token_to_id": {...}, "id_to_token": {...}}
Reserved tokens: <pad>, <unk>, <bos>, <eos>.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, List, Sequence

import selfies as sf

PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
RESERVED_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
MODES = ("smiles", "selfies")

# Outside brackets SMILES allows only the organic subset (B C N O P S F Cl Br I, aromatic b c n o p s),
# so Cl and Br are the only two-letter tokens there; every other element is a bracket atom, matched whole.
# Listing more symbols (as before 2026-10-07: Sn, Sb, Pb, ...) split "S" + aromatic "n" ("CSn1cccc1") into
# tin, and "P" + aromatic "b" into lead.
_TWO_LETTER_ELEMENTS = "Cl|Br"
SMILES_TOKEN_REGEX = re.compile(
    rf"(\[[^\]]+\]|{_TWO_LETTER_ELEMENTS}|[A-Z]|[bcnops]|%\d{{2}}|\d|[=#:\-+/\\().*~$@])"
)
_SMILES_ATOM_TOKEN_REGEX = re.compile(r"^(\[.*\]|[A-Za-z]{1,2})$")


def tokenize_smiles(smiles: str) -> List[str]:
    """Split a SMILES string into tokens (bracket atoms, elements, bonds, digits, ...).

    Raises:
        ValueError: if some characters are not covered by the token grammar.
    """
    tokens = SMILES_TOKEN_REGEX.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"SMILES contains untokenizable characters: {smiles!r}")
    return tokens


def tokenize_selfies(selfies: str) -> List[str]:
    """Split a SELFIES string into its bracketed symbols."""
    return list(sf.split_selfies(selfies))


def tokenize(string: str, mode: str) -> List[str]:
    """Tokenize `string` according to `mode` in {"smiles", "selfies"}."""
    if mode == "smiles":
        return tokenize_smiles(string)
    if mode == "selfies":
        return tokenize_selfies(string)
    raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")


def extend_vocabulary(base_tokens: Sequence[str], token_counts: Dict[str, int]) -> dict:
    """Append every token of `token_counts` missing from `base_tokens` (most frequent first, ties by name).

    Appending keeps all existing ids, so checkpoints trained with the base vocabulary stay valid: only
    new embedding rows have to be added.

    Returns:
        vocabulary dict in the JSON layout of this module ({"tokens", "token_to_id", "id_to_token"}).
    Raises:
        ValueError: `base_tokens` lacks a reserved token or contains duplicates.
    """
    if len(set(base_tokens)) != len(base_tokens) or any(t not in base_tokens for t in RESERVED_TOKENS):
        raise ValueError("base vocabulary must hold every reserved token exactly once")
    known = set(base_tokens)
    new = sorted((t for t in token_counts if t not in known), key=lambda t: (-token_counts[t], t))
    tokens = list(base_tokens) + new
    return {"tokens": tokens, "token_to_id": {t: i for i, t in enumerate(tokens)}, "id_to_token": {str(i): t for i, t in enumerate(tokens)}}


def is_smiles_atom_token(token: str) -> bool:
    """True for tokens that introduce an atom in SMILES ("C", "Cl", "[C@@H]", "[H]", "c")."""
    return bool(_SMILES_ATOM_TOKEN_REGEX.match(token))


class SequenceTokenizer:
    """Maps SMILES/SELFIES strings to integer id sequences using a fixed vocabulary.

    Encoded sequences are `[<bos>] + tokens + [<eos>]`, so the token at list index `k`
    of `tokenize(string)` sits at position `k + 1` of the encoded sequence.
    """

    BOS_OFFSET = 1  # position shift introduced by the leading <bos>

    def __init__(self, vocab_file: str, mode: str):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
        with open(vocab_file, "r") as f:
            vocab = json.load(f)
        self.mode = mode
        self.tokens: List[str] = vocab["tokens"]
        self.token_to_id: Dict[str, int] = vocab["token_to_id"]
        self.id_to_token: Dict[int, str] = {int(k): v for k, v in vocab["id_to_token"].items()}
        for reserved in RESERVED_TOKENS:
            if reserved not in self.token_to_id:
                raise ValueError(f"Vocabulary {vocab_file} lacks reserved token {reserved}")
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]
        self.bos_id = self.token_to_id[BOS_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def tokenize(self, string: str) -> List[str]:
        return tokenize(string, self.mode)

    def encode(self, string: str, max_len: int | None = None) -> List[int]:
        """Encode a string to ids with <bos>/<eos>.

        Args:
            string: SMILES or SELFIES string (must match `self.mode`).
            max_len: if given, raise if the encoded length exceeds it (silent truncation
                would desynchronize atom token positions).
        """
        ids = [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(string)]
        ids = [self.bos_id] + ids + [self.eos_id]
        if max_len is not None and len(ids) > max_len:
            raise ValueError(f"Encoded length {len(ids)} exceeds max_len={max_len}: {string!r}")
        return ids

    def coverage(self, strings: Sequence[str]) -> dict:
        """How many strings contain tokens outside the vocabulary (encoded as <unk>).

        `encode` maps unknown tokens to <unk> silently; this makes the loss visible. It caught
        the original SMILES vocabulary missing '#', '/' and '\\' (22 % of mol3d molecules).

        Returns:
            {"n_strings", "n_with_unknown", "fraction_with_unknown", "unknown_tokens" (top 10 counts)}.
        """
        unknown: Counter = Counter()
        n_with_unknown = 0
        for string in strings:
            missing = [t for t in self.tokenize(string) if t not in self.token_to_id]
            n_with_unknown += bool(missing)
            unknown.update(missing)
        return {
            "n_strings": len(strings),
            "n_with_unknown": n_with_unknown,
            "fraction_with_unknown": n_with_unknown / max(len(strings), 1),
            "unknown_tokens": dict(unknown.most_common(10)),
        }

    def decode(self, ids: Sequence[int]) -> str:
        """Inverse of `encode`, dropping reserved tokens."""
        toks = [self.id_to_token.get(int(i), UNK_TOKEN) for i in ids]
        return "".join(t for t in toks if t not in RESERVED_TOKENS)
