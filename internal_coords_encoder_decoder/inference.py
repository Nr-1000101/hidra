#!/usr/bin/env python
# coding: utf-8

"""
Inference script for encoder-decoder Z-matrix prediction.

Generates 3D molecular geometry (Z-matrix or Cartesian) from SMILES/SELFIES
and optionally writes Gaussian .gjf or ORCA .inp input files ready for DFT
geometry optimization.

Usage:
    # Display predicted geometry
    python inference.py --checkpoint results/best_model.pt \\
                        --smiles "CCO" \\
                        --vocab_file ../mol3d_data/smiles_vocab.json

    # Write Gaussian input file
    python inference.py --checkpoint results/best_model.pt \\
                        --smiles "c1ccccc1" \\
                        --vocab_file ../mol3d_data/smiles_vocab.json \\
                        --output_format gaussian \\
                        --output_file benzene.gjf \\
                        --method B3LYP --basis 6-31G(d)

    # Write ORCA input file
    python inference.py --checkpoint results/best_model.pt \\
                        --smiles "c1ccccc1" \\
                        --vocab_file ../mol3d_data/smiles_vocab.json \\
                        --output_format orca \\
                        --output_file benzene.inp
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from decoder_model import EncoderDecoderTransformer
from tokenizers import SmilesTokenizer, SelfiesTokenizer, load_vocab
from qc_writers import (
    MoleculeInfo,
    get_molecule_info,
    format_gaussian_gjf,
    format_orca_inp,
    write_gaussian_gjf,
    write_orca_inp,
    zmatrix_to_cartesian,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate 3D molecular geometry and DFT input files from SMILES/SELFIES"
    )

    # Input
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--smiles', type=str, default=None,
                        help='SMILES string to predict')
    parser.add_argument('--selfies', type=str, default=None,
                        help='SELFIES string to predict')
    parser.add_argument('--mode', type=str, choices=['smiles', 'selfies'], default='smiles',
                        help='Input mode')
    parser.add_argument('--vocab_file', type=str, required=True,
                        help='Vocabulary file (smiles_vocab.json or selfies_vocab.json)')

    # Output format
    parser.add_argument('--output_format', type=str,
                        choices=['zmatrix', 'cartesian', 'both', 'gaussian', 'orca'],
                        default='both',
                        help='Output format: zmatrix/cartesian/both for display, '
                             'gaussian or orca to write QC input files')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Output file path for gaussian/orca formats '
                             '(default: molecule.<gjf|inp>)')
    parser.add_argument('--output_json', type=str, default=None,
                        help='Save geometry results to JSON file')

    # DFT settings (for gaussian/orca output)
    parser.add_argument('--method', type=str, default='B3LYP',
                        help='DFT functional (default: B3LYP)')
    parser.add_argument('--basis', type=str, default='6-31G(d)',
                        help='Basis set (default: 6-31G(d))')
    parser.add_argument('--job_type', type=str, default='Opt',
                        help='Job type keyword: Opt, SP, Freq (default: Opt)')
    parser.add_argument('--extra_keywords', type=str, default='',
                        help='Extra route keywords (e.g. "EmpiricalDispersion=GD3BJ")')
    parser.add_argument('--charge', type=int, default=None,
                        help='Molecular charge (default: inferred from SMILES)')
    parser.add_argument('--multiplicity', type=int, default=None,
                        help='Spin multiplicity (default: inferred from SMILES)')
    parser.add_argument('--n_procs', type=int, default=8,
                        help='Number of CPU cores for QC job (default: 8)')
    parser.add_argument('--mem_gb', type=int, default=8,
                        help='Memory in GB for Gaussian (default: 8)')
    parser.add_argument('--mem_per_core_mb', type=int, default=1000,
                        help='Memory per core in MB for ORCA (default: 1000)')

    return parser.parse_args()


def load_model_from_checkpoint(
    checkpoint_path: str,
    vocab_size: int,
    device: torch.device
) -> EncoderDecoderTransformer:
    """Load model from checkpoint, using saved config if available."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint.get('model_config', {})

    model = EncoderDecoderTransformer(
        vocab_size=vocab_size,
        pad_idx=cfg.get('pad_idx', 0),
        bos_idx=cfg.get('bos_idx', 2),
        eos_idx=cfg.get('eos_idx', 3),
        d_model=cfg.get('d_model', 512),
        nhead=cfg.get('nhead', 8),
        num_encoder_layers=cfg.get('num_encoder_layers', 6),
        num_decoder_layers=cfg.get('num_decoder_layers', 6),
        dim_feedforward=cfg.get('dim_feedforward', 2048),
        dropout=cfg.get('dropout', 0.0),  # no dropout at inference
        max_len=cfg.get('max_len', 512),
        r_min=cfg.get('r_min', 0.5),
        r_max=cfg.get('r_max', 3.0),
        theta_min=cfg.get('theta_min', 0.0),
        theta_max=cfg.get('theta_max', 180.0),
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def predict_zmatrix(
    model: EncoderDecoderTransformer,
    input_string: str,
    tokenizer,
    mol_info: MoleculeInfo,
    device: torch.device,
) -> np.ndarray:
    """Generate Z-matrix coordinates from SMILES/SELFIES.

    Generates exactly mol_info.n_atoms coordinate steps — no padding, no
    excess. Since the SMILES is known, n_atoms is always available from RDKit.

    Args:
        model: Trained EncoderDecoderTransformer
        input_string: SMILES or SELFIES string
        tokenizer: Tokenizer instance
        mol_info: MoleculeInfo from get_molecule_info() (provides n_atoms)
        device: Computation device

    Returns:
        zmatrix: (n_atoms, 3) array of [r, theta, phi]
    """
    tokens = tokenizer.encode(input_string, max_len=512)
    src_tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        zmatrix, _ = model.generate(
            src_tokens=src_tokens,
            max_atoms=mol_info.n_atoms,
        )

    return zmatrix[0, :mol_info.n_atoms].cpu().numpy()  # (n_atoms, 3)


def print_zmatrix(zmatrix: np.ndarray, atom_symbols: List[str]) -> None:
    """Print Z-matrix in human-readable format."""
    n = len(atom_symbols)
    print("Z-Matrix Internal Coordinates:")
    print(f"  {'#':<4} {'Atom':<6} {'r (Å)':<12} {'θ (deg)':<12} {'φ (deg)':<12}")
    print("  " + "-" * 52)
    for i in range(n):
        r, theta, phi = zmatrix[i]
        sym = atom_symbols[i] if i < len(atom_symbols) else '?'
        print(f"  {i:<4} {sym:<6} {r:<12.4f} {theta:<12.4f} {phi:<12.4f}")


def print_cartesian(cart: np.ndarray, atom_symbols: List[str]) -> None:
    """Print Cartesian coordinates in human-readable format."""
    n = len(atom_symbols)
    print("Cartesian Coordinates (Å):")
    print(f"  {'#':<4} {'Atom':<6} {'X':<14} {'Y':<14} {'Z':<14}")
    print("  " + "-" * 56)
    for i in range(n):
        x, y, z = cart[i]
        sym = atom_symbols[i] if i < len(atom_symbols) else '?'
        print(f"  {i:<4} {sym:<6} {x:<14.6f} {y:<14.6f} {z:<14.6f}")


def main():
    args = parse_args()

    if args.mode == 'smiles' and not args.smiles:
        raise ValueError("--smiles is required when --mode smiles")
    if args.mode == 'selfies' and not args.selfies:
        raise ValueError("--selfies is required when --mode selfies")

    input_string = args.smiles if args.mode == 'smiles' else args.selfies

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # --- Load vocabulary and tokenizer ---
    tokens, token_to_id, id_to_token = load_vocab(args.vocab_file)
    if args.mode == 'smiles':
        tokenizer = SmilesTokenizer(args.vocab_file)
    else:
        tokenizer = SelfiesTokenizer(args.vocab_file)
    print(f"Vocabulary: {len(token_to_id)} tokens")

    # --- Parse molecule from SMILES to get n_atoms and references ---
    # This uses the same RDKit-based atom ordering and reference atom selection
    # as the training data preprocessing (generate_internal_coords.py).
    # Critical: using sequential references (i-1, i-2, i-3) would give wrong
    # Cartesian coordinates since the model was trained on bond-graph references.
    smiles_for_mol = args.smiles if args.smiles else input_string
    try:
        mol_info = get_molecule_info(smiles_for_mol)
    except (ValueError, ImportError) as e:
        print(f"Warning: Could not parse molecule info ({e}). "
              f"Cartesian and QC output unavailable.")
        mol_info = None

    # Override charge/multiplicity if explicitly provided
    if mol_info and args.charge is not None:
        mol_info = mol_info._replace(charge=args.charge)
    if mol_info and args.multiplicity is not None:
        mol_info = mol_info._replace(multiplicity=args.multiplicity)

    # --- Load model ---
    print(f"\nLoading model from {args.checkpoint}")
    model = load_model_from_checkpoint(args.checkpoint, len(token_to_id), device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # --- Generate Z-matrix ---
    print(f"\nInput ({args.mode}): {input_string}")
    if mol_info:
        print(f"Atoms: {mol_info.n_atoms}  |  Charge: {mol_info.charge}  |  "
              f"Multiplicity: {mol_info.multiplicity}")

    max_atoms = mol_info.n_atoms if mol_info else 100
    tokens_enc = tokenizer.encode(input_string, max_len=512)
    src_tokens = torch.tensor(tokens_enc, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        zmatrix_tensor, _ = model.generate(src_tokens=src_tokens, max_atoms=max_atoms)

    zmatrix = zmatrix_tensor[0, :max_atoms].cpu().numpy()  # (n_atoms, 3)
    print(f"\nGenerated {max_atoms} atom coordinates.")

    results = {
        'input': input_string,
        'mode': args.mode,
        'n_atoms': max_atoms,
    }

    # --- Display / convert ---
    if args.output_format in ('zmatrix', 'both'):
        print()
        atom_syms = mol_info.atom_symbols if mol_info else [str(i) for i in range(max_atoms)]
        print_zmatrix(zmatrix, atom_syms)
        results['zmatrix'] = zmatrix.tolist()

    if args.output_format in ('cartesian', 'both') and mol_info:
        print()
        try:
            cart = zmatrix_to_cartesian(zmatrix, mol_info.references, mol_info.n_atoms)
            print_cartesian(cart, mol_info.atom_symbols)
            results['cartesian'] = cart.tolist()
        except Exception as e:
            print(f"Cartesian conversion failed: {e}")

    # --- Write Gaussian input file ---
    if args.output_format == 'gaussian':
        if mol_info is None:
            print("Error: Cannot write Gaussian input without RDKit (molecule parsing failed).")
        else:
            out_path = args.output_file or 'molecule.gjf'
            gjf = format_gaussian_gjf(
                mol_info=mol_info,
                zmatrix=zmatrix,
                method=args.method,
                basis=args.basis,
                job_type=args.job_type,
                extra_keywords=args.extra_keywords,
                title=f'HIDRA geometry: {input_string}',
                n_procs=args.n_procs,
                mem_gb=args.mem_gb,
            )
            with open(out_path, 'w') as f:
                f.write(gjf)
            print(f"\nGaussian input written to: {out_path}")
            print(f"  Method: {args.method}/{args.basis}  |  Job: {args.job_type}")
            print(f"  Charge: {mol_info.charge}  |  Multiplicity: {mol_info.multiplicity}")
            print(f"  Procs: {args.n_procs}  |  Mem: {args.mem_gb} GB")

    # --- Write ORCA input file ---
    if args.output_format == 'orca':
        if mol_info is None:
            print("Error: Cannot write ORCA input without RDKit (molecule parsing failed).")
        else:
            out_path = args.output_file or 'molecule.inp'
            inp = format_orca_inp(
                mol_info=mol_info,
                zmatrix=zmatrix,
                method=args.method,
                basis=args.basis,
                job_type=args.job_type,
                extra_keywords=args.extra_keywords,
                n_procs=args.n_procs,
                mem_per_core_mb=args.mem_per_core_mb,
            )
            with open(out_path, 'w') as f:
                f.write(inp)
            print(f"\nORCA input written to: {out_path}")
            print(f"  Method: {args.method}/{args.basis}  |  Job: {args.job_type}")
            print(f"  Charge: {mol_info.charge}  |  Multiplicity: {mol_info.multiplicity}")
            print(f"  Procs: {args.n_procs}  |  Mem per core: {args.mem_per_core_mb} MB")

    # --- Save JSON results ---
    if args.output_json:
        with open(args.output_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output_json}")


if __name__ == '__main__':
    main()
