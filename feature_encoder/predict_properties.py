#!/usr/bin/env python
"""Predict the feature encoder's properties for SMILES strings (all property kinds, batched).

Works around two limitations of feature_encoder/inference.py: it stops on the per-ring sequence-regression properties
(planar_fit_error, ring_plane_angles), and it does not normalise the input SMILES (the vocabulary has no aromatic
tokens). Run from the folder that holds mol3d_data/ (vocabulary and label_specs.json), i.e. the repository root:

    python feature_encoder/predict_properties.py --model best_model.pt --smiles "c1ccccc1O" "CC(=O)O" [--mode smiles] [--json out.json]

Python use:
    from predict_properties import load_predictor, predict
    predictor = load_predictor("best_model.pt")
    rows = predict(predictor, ["c1ccccc1O"])
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import MolecularPropertyPredictor  # noqa: E402

from rdkit import Chem  # noqa: E402


def training_form(smiles: str) -> str:
    """RDKit canonical, kekulized, isomeric SMILES: the form of the mol3d training strings."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles!r}")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True)


def load_predictor(model_path: str, device: str = "cpu", mode: str = None) -> MolecularPropertyPredictor:
    """Load a checkpoint written by feature_encoder/transformer.py.

    `mode`: "smiles" or "selfies". The training script does not store the mode, so a SELFIES model needs mode="selfies".
    """
    if mode is not None:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        if ckpt.get("mode") != mode:
            ckpt["mode"] = mode
            model_path = model_path + f".{mode}.pt"
            torch.save(ckpt, model_path)
    return MolecularPropertyPredictor(model_path, device=device)


@torch.no_grad()
def predict(predictor: MolecularPropertyPredictor, smiles_list, normalise: bool = True):
    """One dict per molecule: class label and probabilities per classification property; per-ring values for the
    sequence properties (first n_rings / n_ring_pairs entries, n from RDKit's ring perception of the input)."""
    rows = []
    pad_id = predictor.tokenizer.token_to_id["<pad>"]
    unk_id = predictor.tokenizer.token_to_id["<unk>"]
    for s in smiles_list:
        string = training_form(s) if (normalise and predictor.mode == "smiles") else s
        ids = predictor.tokenizer.encode(string, add_special=True)[: predictor.max_len]
        n_unknown = sum(i == unk_id for i in ids)
        ids = ids + [pad_id] * (predictor.max_len - len(ids))
        x = torch.tensor([ids], device=predictor.device)
        out = predictor.model(x, (x != pad_id).long())
        mol = Chem.MolFromSmiles(s) if predictor.mode == "smiles" else None
        n_rings = mol.GetRingInfo().NumRings() if mol is not None else None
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
    p.add_argument("--smiles", nargs="*", default=[])
    p.add_argument("--input_file", default=None, help="one SMILES per line")
    p.add_argument("--mode", choices=["smiles", "selfies"], default=None, help="set for SELFIES models")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", default=None, help="write the predictions here")
    args = p.parse_args()
    strings = list(args.smiles)
    if args.input_file:
        strings += [line.strip() for line in open(args.input_file) if line.strip()]
    rows = predict(load_predictor(args.model, args.device, args.mode), strings)
    text = json.dumps(rows, indent=1)
    if args.json:
        open(args.json, "w").write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
