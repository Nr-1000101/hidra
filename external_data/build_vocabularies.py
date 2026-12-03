#!/usr/bin/env python
"""Extend a token vocabulary so that it covers every string of the given mol3d-format files.

Tokens missing from the base vocabulary are appended (most frequent first), so every existing id is
kept and checkpoints trained with the base vocabulary remain loadable. Reports per-file coverage of
the base and of the extended vocabulary, and the appended tokens with their counts.

Usage (v1 -> v2, the vocabularies of the encoder-decoder):
    python build_vocabularies.py --mode smiles --base ../mol3d_data/smiles_vocab.json \
        --output ../mol3d_data/smiles_vocab_v2.json ../mol3d_data/mol3d_mil?.h5 $HIDRA_EXTERNAL/*.h5
    python build_vocabularies.py --mode selfies --base ../mol3d_data/selfies_vocab.json \
        --output ../mol3d_data/selfies_vocab_v2.json ../mol3d_data/mol3d_mil?.h5 $HIDRA_EXTERNAL/*.h5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import h5py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "internal_coords_encoder_decoder"))
from tokenizers import MODES, extend_vocabulary, tokenize  # noqa: E402


def count_tokens(path: str, mode: str) -> tuple[Counter, list[set]]:
    """Token counts over the unique strings of one file, and each unique string's token set."""
    with h5py.File(path, "r") as h:
        strings = {s.decode() if isinstance(s, bytes) else str(s) for s in h[mode][:]}
    strings.discard("")  # rows without a faithful SELFIES (reencode_selfies.py)
    counts, token_sets = Counter(), []
    for string in strings:
        tokens = tokenize(string, mode)
        counts.update(tokens)
        token_sets.append(set(tokens))
    return counts, token_sets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--base", required=True, help="Vocabulary JSON to extend")
    p.add_argument("--output", required=True, help="Extended vocabulary JSON (must not exist)")
    args = p.parse_args(argv)
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} exists; refusing to overwrite a vocabulary")
    with open(args.base) as f:
        base_tokens = json.load(f)["tokens"]
    base = set(base_tokens)
    total, per_file = Counter(), {}
    for path in args.files:
        counts, token_sets = count_tokens(path, args.mode)
        total.update(counts)
        per_file[path] = {"unique_strings": len(token_sets), "not_covered_by_base": sum(bool(t - base) for t in token_sets)}
    vocab = extend_vocabulary(base_tokens, total)
    with open(args.output, "w") as f:
        json.dump(vocab, f, indent=1)
    appended = vocab["tokens"][len(base_tokens):]
    print(json.dumps({"base_size": len(base_tokens), "new_size": len(vocab["tokens"]), "per_file": per_file,
                      "appended": {t: total[t] for t in appended}}, indent=1))


if __name__ == "__main__":
    main()
