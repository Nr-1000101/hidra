#!/usr/bin/env python
"""Predict the feature encoder's properties for molecules (all property kinds, SMILES and SELFIES models).

Works around two limitations of feature_encoder/inference.py: it stops on the per-ring sequence-regression
properties (planar_fit_error, ring_plane_angles), and it does not normalise the input (the vocabularies have no
aromatic tokens). Run from the folder that
holds mol3d_data/ (vocabularies and label_specs.json), i.e. the repository root:

    python feature_encoder/predict_properties.py --model hidragen_all7props_smiles_8blocks.pt --smiles "c1ccccc1O" "CC(=O)O"
    python feature_encoder/predict_properties.py --model hidragen_all7props_selfies_8blocks.pt --smiles "c1ccccc1O"
    python feature_encoder/predict_properties.py --model hidragen_all7props_selfies_8blocks.pt --selfies "[C][C][O]"

The model's mode and vocabulary are read from the checkpoint; for the released checkpoints, which do not store them,
from the vocabulary size (166: SMILES, 109: SELFIES); `--mode` overrides the mode. SMILES input is rewritten in the
training form of the model: canonical, kekulized, isomeric SMILES for a SMILES model; for a SELFIES model, SELFIES
encoded from the canonical, kekulized SMILES (without stereochemistry for the released v1-vocabulary model, as in
dataset/scripts/data_mine.ipynb), under the project's SELFIES constraints.

Python use:
    from predict_properties import load_predictor, predict
    predictor = load_predictor("hidragen_all7props_smiles_8blocks.pt")
    rows = predict(predictor, ["c1ccccc1O"])                 # SMILES input
    rows = predict(predictor, ["[C][C][O]"], input_mode="selfies")
"""
import argparse
import json
import os
import sys

import selfies as sf
import torch
from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from inference import MolecularPropertyPredictor  # noqa: E402
from tokenizers import tokenizer_for, vocab_file_for_size  # noqa: E402


def apply_selfies_constraints() -> bool:
    """Apply the project's SELFIES semantic constraints on top of selfies' defaults, read from the encoder-decoder's
    molecule_graph.SELFIES_CONSTRAINTS without importing it (it would import that folder's own tokenizers module).
    Returns False (selfies' defaults stay; they differ only for metals and charged atoms) if the file is missing."""
    path = os.path.join(HERE, "..", "internal_coords_encoder_decoder", "molecule_graph.py")
    if not os.path.exists(path):
        return False
    import ast
    source = open(path, encoding="utf-8").read()
    start = source.index("SELFIES_CONSTRAINTS = {")
    table = ast.literal_eval(source[source.index("{", start): source.index("\n}", start) + 2])
    constraints = sf.get_semantic_constraints()
    constraints.update(table)
    sf.set_semantic_constraints(constraints)
    return True


apply_selfies_constraints()

VOCAB_SIZE_TO_MODE = {166: "smiles", 109: "selfies"}  # v1 vocabularies


def training_smiles(smiles: str, isomeric: bool = True) -> str:
    """RDKit canonical, kekulized SMILES (isomeric: the SMILES training form; non-isomeric: the source of the SELFIES)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles!r}")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True, isomericSmiles=isomeric)


def training_selfies(smiles: str, isomeric: bool = False) -> str:
    """SELFIES as in the feature encoder's training data: encoded from the canonical kekulized SMILES, without
    stereochemistry for the v1 vocabulary (released model), with it for later vocabularies."""
    return sf.encoder(training_smiles(smiles, isomeric=isomeric))


def load_predictor(model_path: str, device: str = "cpu", mode: str = None) -> MolecularPropertyPredictor:
    """Load a checkpoint written by feature_encoder/transformer.py.

    `mode`: "smiles" or "selfies"; default: from the checkpoint, else from its vocabulary size (166 / 109).
    The vocabulary is the one stored in the checkpoint; older checkpoints get the mol3d_data/ file of their size.
    """
    predictor = MolecularPropertyPredictor(model_path, device=device)   # builds the network from the checkpoint
    mode = mode or predictor.checkpoint.get("mode") or VOCAB_SIZE_TO_MODE.get(predictor.vocab_size)
    if mode is None:
        raise ValueError(f"cannot tell the input mode of {model_path} (vocabulary size {predictor.vocab_size}); "
                         "pass mode='smiles' or 'selfies'")
    predictor.mode = mode
    # the vocabulary stored in the checkpoint (models trained since 2026-12), else the mol3d_data/ file of its size
    vocab = predictor.checkpoint.get("vocab") or vocab_file_for_size(mode, predictor.vocab_size)
    predictor.tokenizer = tokenizer_for(mode, vocab)
    if predictor.tokenizer.vocab_size != predictor.vocab_size:
        raise ValueError(f"the vocabulary has {predictor.tokenizer.vocab_size} tokens, the model {predictor.vocab_size}")
    return predictor


def ring_count(string: str, mode: str):
    """Number of rings (RDKit's smallest set of rings) of a SMILES or SELFIES string; None if it cannot be parsed."""
    try:
        mol = Chem.MolFromSmiles(sf.decoder(string) if mode == "selfies" else string)
    except Exception:  # noqa: BLE001 - an unparsable string leaves the per-ring outputs uncut
        mol = None
    return None if mol is None else mol.GetRingInfo().NumRings()


@torch.no_grad()
def predict(predictor: MolecularPropertyPredictor, strings, input_mode: str = "smiles", normalise: bool = True):
    """One dict per molecule: class label and probabilities per classification property; per-ring values for the
    sequence properties (first n_rings / n_ring_pairs entries, n from RDKit's ring perception of the molecule).

    `input_mode`: "smiles" (rewritten into the model's training form when `normalise`) or "selfies" (SELFIES model
    only, used as given).
    """
    if strings and input_mode == "selfies" and predictor.mode != "selfies":
        raise ValueError("SELFIES input needs a SELFIES model")
    rows = []
    pad_id = predictor.tokenizer.token_to_id["<pad>"]
    unk_id = predictor.tokenizer.token_to_id["<unk>"]
    for s in strings:
        if input_mode == "selfies" or not normalise:
            string = s
        else:
            string = (training_smiles(s) if predictor.mode == "smiles"
                      else training_selfies(s, isomeric=predictor.vocab_size != 109))
        ids = predictor.tokenizer.encode(string, add_special=True)[: predictor.max_len]
        n_unknown = sum(i == unk_id for i in ids)
        ids = ids + [pad_id] * (predictor.max_len - len(ids))
        x = torch.tensor([ids], device=predictor.device)
        out = predictor.model(x, (x != pad_id).long())
        n_rings = ring_count(string, predictor.mode)
        row = {"input": s, "model_string": string, "unknown_tokens": n_unknown}
        for cfg in predictor.property_configs:
            name, logits = cfg["name"], out[cfg["name"]]
            if cfg["task"] == "classification":
                probs = torch.softmax(logits, dim=-1)[0]
                k = int(probs.argmax())
                labels = predictor.label_encoder.idx_to_label.get(name, {})
                row[name] = {"label": labels.get(k, str(k)),
                             "probabilities": {labels.get(i, str(i)): round(float(p), 4) for i, p in enumerate(probs)}}
            elif cfg["task"] == "sequence_regression":
                values = logits[0].tolist()
                if n_rings is not None:
                    n = n_rings if name == "planar_fit_error" else n_rings * (n_rings - 1) // 2
                    values = values[:n]
                row[name] = values   # planar_fit_error: Å per ring; ring_plane_angles: degrees per ring pair (i < j)
            else:
                row[name] = float(logits.squeeze())
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--smiles", nargs="*", default=[], help="SMILES input (any model)")
    p.add_argument("--selfies", nargs="*", default=[], help="SELFIES input, used as given (SELFIES model only)")
    p.add_argument("--input_file", default=None, help="one SMILES per line")
    p.add_argument("--mode", choices=["smiles", "selfies"], default=None,
                   help="the model's input mode (default: from its vocabulary size)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", default=None, help="write the predictions here")
    args = p.parse_args()
    smiles = list(args.smiles)
    if args.input_file:
        smiles += [line.strip() for line in open(args.input_file) if line.strip()]
    predictor = load_predictor(args.model, args.device, args.mode)
    rows = predict(predictor, smiles)
    if args.selfies:
        rows += predict(predictor, args.selfies, input_mode="selfies")
    text = json.dumps(rows, indent=1)
    if args.json:
        open(args.json, "w").write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
