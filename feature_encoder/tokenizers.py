#!/usr/bin/env python
# coding: utf-8

"""
Tokenizers and vocabulary utilities for molecular sequence encoding.

This module provides tokenization for SMILES and SELFIES molecular representations,
along with label encoding for classification tasks.
"""

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import selfies as sf

RESERVED_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

# Vocabularies, by mode. The first entry is the default for training new models.
#   smiles_vocab.json      333 tokens: smiles_vocab_v2.json + ring closures %10..%99
#   smiles_vocab_v2.json   243 tokens: every token of the mol3d / external strings (encoder-decoder)
#   selfies_vocab_v2.json  SELFIES default;  selfies_vocab.json: 109 tokens, released 8-block SELFIES weights
# Every vocabulary only appends to the earlier one, so a checkpoint with N tokens can use the first N tokens of any
# longer vocabulary (the released 8-block SMILES weights: the first 166 tokens of smiles_vocab.json).
VOCAB_FILES = {
    "smiles": ["smiles_vocab.json", "smiles_vocab_v2.json"],
    "selfies": ["selfies_vocab_v2.json", "selfies_vocab.json"],
}
DATA_DIRS = ("mol3d_data", os.path.join("..", "mol3d_data"),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mol3d_data"))


def find_data_file(name: str) -> str:
    """Path of `name` in mol3d_data/ (from the repository root, from feature_encoder/, or next to this file)."""
    if os.path.exists(name):
        return name
    for d in DATA_DIRS:
        path = os.path.join(d, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{name} not found in any of {DATA_DIRS}")


def default_vocab_file(mode: str) -> str:
    """Vocabulary for training a new model in `mode` ("smiles" / "selfies")."""
    return find_data_file(VOCAB_FILES[mode][0])


def vocab_for_size(mode: str, vocab_size: int) -> Tuple[str, Union[str, dict]]:
    """Vocabulary of `mode` with `vocab_size` tokens, for checkpoints that do not store their vocabulary.

    Returns (description, vocab): the path of the file with exactly `vocab_size` tokens, or else the first
    `vocab_size` tokens of the shortest longer file as a vocabulary dict. Vocabularies only append, so token ids
    keep their meaning.
    """
    found = []
    for name in VOCAB_FILES[mode]:
        try:
            path = find_data_file(name)
        except FileNotFoundError:
            continue
        with open(path) as f:
            tokens = json.load(f)["tokens"]
        if len(tokens) == vocab_size:
            return path, path
        if len(tokens) > vocab_size:
            found.append((len(tokens), path, tokens))
    if found:
        _, path, tokens = min(found, key=lambda item: item[0])
        return f"first {vocab_size} tokens of {path}", vocab_from_tokens(tokens[:vocab_size])
    raise FileNotFoundError(f"no {mode} vocabulary with at least {vocab_size} tokens in mol3d_data/ "
                            f"({VOCAB_FILES[mode]})")


def vocab_file_for_size(mode: str, vocab_size: int) -> Union[str, dict]:
    """Vocabulary of `mode` with `vocab_size` tokens: a file path, or a vocabulary dict (see `vocab_for_size`)."""
    return vocab_for_size(mode, vocab_size)[1]


# --- Vocab Loader ---
def vocab_from_tokens(tokens: Sequence[str]) -> dict:
    """Vocabulary dict in the JSON layout ({"tokens", "token_to_id", "id_to_token"}) from an ordered token list."""
    tokens = list(tokens)
    return {"tokens": tokens, "token_to_id": {t: i for i, t in enumerate(tokens)},
            "id_to_token": {str(i): t for i, t in enumerate(tokens)}}


def load_vocab(vocab: Union[str, dict, Sequence[str]]) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Load vocabulary from a JSON file, a vocabulary dict or an ordered token list.

    Args:
        vocab: Path to vocab JSON file, dict with a "tokens" list, or the token list itself

    Returns:
        tokens: List of all tokens
        token_to_id: Token string to ID mapping
        id_to_token: ID to token string mapping
    """
    if isinstance(vocab, (str, os.PathLike)):
        with open(vocab, "r") as f:
            vocab = json.load(f)
    elif not isinstance(vocab, dict):
        vocab = vocab_from_tokens(vocab)
    if "token_to_id" not in vocab:
        vocab = vocab_from_tokens(vocab["tokens"])
    tokens = list(vocab["tokens"])
    for reserved in RESERVED_TOKENS:
        if reserved not in vocab["token_to_id"]:
            raise ValueError(f"vocabulary lacks the reserved token {reserved}")
    return tokens, dict(vocab["token_to_id"]), {int(k): v for k, v in vocab["id_to_token"].items()}


# --- Label Encoder ---
class LabelEncoder:
    """Encodes string labels to integer indices for classification tasks."""

    def __init__(self):
        self.label_to_idx: Dict[str, Dict[str, int]] = {}
        self.idx_to_label: Dict[str, Dict[int, str]] = {}

    def fit(self, property_name: str, labels: List[str]):
        """Create encoding for a property's labels.

        Args:
            property_name: Name of the property (e.g., 'dimension')
            labels: List of unique string labels
        """
        unique_labels = sorted(set(labels))
        self.label_to_idx[property_name] = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label[property_name] = {idx: label for idx, label in enumerate(unique_labels)}

    def transform(self, property_name: str, label: str) -> int:
        """Convert label to index."""
        return self.label_to_idx[property_name].get(label, 0)  # Default to 0 if unknown

    def inverse_transform(self, property_name: str, idx: int) -> str:
        """Convert index back to label."""
        if property_name not in self.idx_to_label:
            return "unknown"
        return self.idx_to_label[property_name].get(idx, "unknown")

    def get_num_classes(self, property_name: str) -> int:
        """Get number of classes for a property."""
        return len(self.label_to_idx.get(property_name, {}))


class _VocabTokenizer:
    """Shared vocabulary handling of the SMILES and SELFIES tokenizers."""

    mode = None

    def __init__(self, vocab_file: Union[str, dict, Sequence[str]]):
        """Initialize tokenizer from a vocabulary.

        Args:
            vocab_file: Path to the vocabulary JSON, or a vocabulary dict / token list (as stored in checkpoints)
        """
        self.vocab_file = vocab_file if isinstance(vocab_file, (str, os.PathLike)) else None
        self.tokens, self.token_to_id, self.id_to_token = load_vocab(vocab_file)
        self.reserved_tokens = list(RESERVED_TOKENS)
        self.unk_id = self.token_to_id["<unk>"]

    def tokenize(self, s: str) -> List[str]:
        raise NotImplementedError

    def encode(self, s: str, add_special: bool = True) -> List[int]:
        """Encode a string to token IDs; tokens outside the vocabulary become <unk>.

        Args:
            s: SMILES / SELFIES string
            add_special: Whether to add BOS/EOS tokens

        Returns:
            List of token IDs
        """
        ids = [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(s)]
        if add_special:
            return [self.token_to_id["<bos>"]] + ids + [self.token_to_id["<eos>"]]
        return ids

    def unknown_tokens(self, s: str) -> List[str]:
        """Tokens of `s` that encode() maps to <unk>."""
        return [t for t in self.tokenize(s) if t not in self.token_to_id or t == "<unk>"]

    def coverage(self, strings: Sequence[str], top: int = 10) -> dict:
        """How many strings contain tokens outside the vocabulary (encoded as <unk>), and which tokens."""
        from collections import Counter
        missing: Counter = Counter()
        n_with = 0
        for s in strings:
            unk = self.unknown_tokens(s)
            n_with += bool(unk)
            missing.update(unk)
        return {"n_strings": len(strings), "n_with_unknown": n_with,
                "fraction_with_unknown": n_with / max(len(strings), 1),
                "unknown_tokens": dict(missing.most_common(top))}

    def vocab_dict(self) -> dict:
        """The vocabulary in the JSON layout, for storing in a checkpoint."""
        return vocab_from_tokens(self.tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)


# --- SELFIES Tokenizer ---
class SelfiesTokenizer(_VocabTokenizer):
    """Tokenizer for SELFIES molecular representations."""

    mode = "selfies"

    def tokenize(self, s: str) -> List[str]:
        """Split a SELFIES string into its bracketed symbols."""
        return list(sf.split_selfies(s))

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to SELFIES string.

        Args:
            ids: List of token IDs

        Returns:
            SELFIES string
        """
        toks = [self.id_to_token.get(int(i), "<unk>") for i in ids]
        toks = [t for t in toks if t not in self.reserved_tokens]
        return sf.decoder("".join(toks))


# --- SMILES Tokenizer ---
# Outside brackets SMILES allows only the organic subset (B C N O P S F Cl Br I; aromatic b c n o p s), so Cl and Br
# are the only two-letter symbols there; every other element is a bracket atom, matched whole. The former pattern
# `[A-Z][a-z]?` read "Sc" in aromatic "CSc1ccccc1" as scandium, and re.findall() silently skipped every character no
# alternative matched (aromatic atoms, ':', '~', ...). Two-digit ring closures are '%nn'. Any character outside the
# grammar is now its own token, which encodes as <unk> and is counted, instead of vanishing.
SMILES_REGEX = re.compile(
    r"""(\[[^\]]+\]              # bracket atoms, kept whole: [C@@H], [N+], [nH], [Sc]
        | Cl | Br                  # the two-letter organic-subset elements
        | [A-Z]                    # B C N O P S F I (and any other upper-case letter -> <unk>)
        | [bcnops]                 # aromatic atoms (not in the vocabularies: give kekulized SMILES)
        | %\d{2}                   # ring closures 10-99
        | \d                       # ring closures 0-9
        | [=\#$:~/\\\-+]            # bonds: double, triple, quadruple, aromatic, any, E/Z up/down, single
        | [().*@]                  # branches, disconnection, wildcard, chirality
        | .                        # anything else: one token, encoded as <unk>
    )""",
    re.X | re.S,
)


class SmilesTokenizer(_VocabTokenizer):
    """Tokenizer for SMILES molecular representations."""

    mode = "smiles"

    def tokenize(self, s: str) -> List[str]:
        """Split a SMILES string into tokens; the tokens always join back to the input string."""
        return SMILES_REGEX.findall(s)

    # backward-compatible name
    _tokenize_smiles = tokenize

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to SMILES string.

        Args:
            ids: List of token IDs

        Returns:
            SMILES string
        """
        toks = [self.id_to_token.get(int(i), "<unk>") for i in ids]
        toks = [t for t in toks if t not in self.reserved_tokens]
        return "".join(toks)


def tokenizer_for(mode: str, vocab: Union[str, dict, Sequence[str]]) -> _VocabTokenizer:
    """SmilesTokenizer or SelfiesTokenizer for `mode` with the given vocabulary."""
    if mode not in VOCAB_FILES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {list(VOCAB_FILES)}")
    return (SmilesTokenizer if mode == "smiles" else SelfiesTokenizer)(vocab)
