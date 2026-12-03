#!/usr/bin/env python
"""Generate 3D geometries from SMILES/SELFIES strings with a trained checkpoint.

    string --parse_molecule/build_atom_sequence--> atom sequence + references (graph only)
           --model.generate--> Z-matrix --internal_to_cartesian--> Cartesian coordinates

Outputs per molecule: the Z-matrix (r, theta, phi with references), Cartesian
coordinates in sequence order, and optionally an .xyz / .sdf / .json file (bonds from RDKit).

Atoms are in placement order and each atom is placed from earlier atoms only (`zmatrix.internal_to_cartesian`,
no final alignment), so frame k of an atom-by-atom animation is the first k + 1 atoms of any output: heavy atoms
first, then hydrogens grouped by parent. `--format json` (`geometry_record`, version GEOMETRY_JSON_VERSION) holds
what a viewer needs: the string's tokens and each atom's token, parent, Z-matrix references (the bond to `ref1`
forms when the atom is placed), the bond list, and per sample the Z-matrix and Cartesian coordinates.

With a distributional head (output_heads.py) the model can also be sampled: each sample is
one conformer drawn from the predicted distributions (phi; r and theta too with
--sample_bond_geometry). Regression heads return their point estimate for every sample.

`--temperature_k T` (kelvin, default 0) adds classical harmonic thermal motion at T around every decoded structure
(`thermal.py`: OpenFF Sage stiffness, calibrated on DFT Hessians): with point decoding `--n_samples` thermal copies
of the point estimate, with sampling one thermal draw per sampled conformer. It needs a model with hydrogens.
`--temperature` is unrelated: it sharpens (< 1) or flattens (> 1) the model's own distributions.

A model fine-tuned with a medium / source condition (train.py --condition) takes `--medium` and `--source`
(default vacuum and mol3d_b3lyp: B3LYP geometry in vacuum, the pretraining data; a solvent without `--source` takes the
null source, `condition_ids`; "null" for the unknown condition).

Input SMILES are rewritten in the training form first (`model_strings`: RDKit canonical, kekulized, isomeric;
converted to SELFIES for a SELFIES model): the vocabularies have no aromatic tokens, and a token outside the
vocabulary would be encoded as <unk> and give a wrong geometry. Strings that still contain one are refused.

Usage:
    python inference.py --checkpoint results/run/best_generation.pt --strings "CCO" "c1ccccc1"
    python inference.py --checkpoint ... --input_file molecules.txt --output_dir predictions --format sdf
    python inference.py --checkpoint ... --strings "CCCCO" --decoding sample --n_samples 10 --temperature 0.8 \
        --seed 0 --output_dir conformers --format sdf      # one file per molecule, one record per sample
    python inference.py --checkpoint ... --strings "CCCCO" --temperature_k 300 --n_samples 20 --output_dir thermal
    python inference.py --checkpoint ... --input_file molecules.txt --start --output_dir starts --format xyz --kv_cache

`--start` writes one all-atom starting geometry per molecule for a DFT or other quantum-chemistry optimisation
(`predict_starts`): the point decoding and `--start_samples` samples (default 32) are ranked by `selection.py`'s
gate_consensus rule (no clash, rings closed, then the geometry closest to the others; E23), and the first that is the
string's molecule (bonds perceived from distances and the specified stereo, `structure_checks.py`), as is or after an
MMFF94 repair, is written, else ETKDG+MMFF. `--start_rule point_first` restores the round-22 rule (the point decoding
if it passes, samples only when it fails). The xyz comment line
holds the charge, multiplicity, source and checks (ORCA `* xyzfile <charge> <mult> file.xyz`, the coordinate lines of
a Gaussian input); SDF records carry them as properties. Inputs the model cannot place (several fragments, tokens
outside the vocabulary, too many atoms) are skipped with a message on stderr; a net charge is warned about (the
training molecules are neutral). Reported metrics come from `evaluate.py generate`, which runs under bf16 autocast;
this CLI runs in float32 unless `--bf16` (the two agree on T1 within 0.003 Å, EXPERIMENTS.md E25).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cached_generation import cached_generate  # noqa: E402
from dataset import MOL3D_SOURCE, VACUUM, collate_batch, hydrogen_ranks  # noqa: E402
from graph_distances import molecule_hop_matrices  # noqa: E402
from molecule_graph import AtomSequence, ParsedMolecule, build_atom_sequence, parse_molecule, ring_closure_targets, smiles_to_selfies  # noqa: E402
from structure_checks import START_FALLBACK_SEED, StartGeometry, first_valid_start, select_start, write_start  # noqa: E402
from thermal import BondedTerms, assign_terms, thermal_zmatrix_samples, typing_warning  # noqa: E402
from tokenizers import SequenceTokenizer  # noqa: E402
from training import load_model_from_checkpoint  # noqa: E402
from zmatrix import internal_to_cartesian  # noqa: E402


GEOMETRY_JSON_VERSION = 1  # `geometry_record` layout; bump on any change
START_RULES = ("gate_consensus", "point_first")  # predict_starts: rank all candidates (E23) / the point first (round 22)
# Default rule (PENDING 16a, user 2026-11-09): point_first; study B DFT steps vs ETKDG+MMFF 0.724 vs 0.791 for gate_consensus
# (paired 0.915, 0.875-0.955) at +0.0135 A T10k start RMSD (EXPERIMENTS study B "Failing categories" (4))
DEFAULT_START_RULE = "point_first"
# Upper limit of --start_samples: the consensus needs C^2 Kabsch fits per molecule and the gain beyond the measured sizes
# (8, 32 samples) is unknown; the limit catches typos such as 8000.
MAX_START_SAMPLES = 256


@dataclass
class PredictedGeometry:
    string: str
    parsed: ParsedMolecule
    sequence: AtomSequence
    internal_coords: np.ndarray  # (n, 3) [r, theta, phi]
    cartesian: np.ndarray  # (n, 3)

    def zmatrix_table(self) -> str:
        lines = ["idx sym   r(A)  theta(deg) phi(deg)  ref1 ref2 ref3"]
        for i, (sym, ic, refs) in enumerate(zip(self.sequence.symbols, self.internal_coords, self.sequence.references)):
            lines.append(f"{i:3d} {sym:>2s} {ic[0]:7.3f} {ic[1]:9.2f} {ic[2]:9.2f}  {refs[0]:4d} {refs[1]:4d} {refs[2]:4d}")
        return "\n".join(lines)

    def to_xyz(self) -> str:
        lines = [str(len(self.cartesian)), self.string]
        lines += [f"{s} {x:.5f} {y:.5f} {z:.5f}" for s, (x, y, z) in zip(self.sequence.symbols, self.cartesian)]
        return "\n".join(lines) + "\n"

    def to_rdkit_mol(self) -> Chem.Mol:
        """RDKit molecule (explicit hydrogens, sequence atom order) with the predicted conformer.

        Formal charges come from the parsed string and no implicit hydrogens are added (a radical stays a radical).
        """
        editable = Chem.RWMol()
        heavy_mol = self.parsed.mol
        for z, m in zip(self.sequence.atomic_numbers, self.sequence.mol_atom_index):
            atom = Chem.Atom(int(z))
            if m >= 0:
                atom.SetFormalCharge(heavy_mol.GetAtomWithIdx(int(m)).GetFormalCharge())
            atom.SetNoImplicit(True)  # every hydrogen of the sequence is an atom of its own
            editable.AddAtom(atom)
        seq_of_mol = {int(m): i for i, m in enumerate(self.sequence.mol_atom_index) if m >= 0}
        for bond in heavy_mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a in seq_of_mol and b in seq_of_mol:
                editable.AddBond(seq_of_mol[a], seq_of_mol[b], bond.GetBondType())
        for i, parent in enumerate(self.sequence.parent):
            if parent >= 0 and self.sequence.mol_atom_index[i] < 0:
                editable.AddBond(i, int(parent), Chem.BondType.SINGLE)
        mol = editable.GetMol()
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for i, xyz in enumerate(self.cartesian):
            conformer.SetAtomPosition(i, [float(v) for v in xyz])
        mol.AddConformer(conformer, assignId=True)
        try:
            Chem.SanitizeMol(mol)
        except Exception:  # noqa: BLE001 - keep the unsanitized geometry rather than failing
            pass
        return mol


def sequence_to_item(
    sequence: AtomSequence, token_ids: np.ndarray, exclude_hydrogens: bool,
    parsed: Optional[ParsedMolecule] = None, graph_max_hop: Optional[int] = None, ring_targets: bool = False,
) -> Dict[str, np.ndarray]:
    """Build a dataset-style item from a graph-only atom sequence (no coordinates).

    With `graph_max_hop` (models with a graph attention bias) the item also carries the hop matrices
    of `parsed`, the molecule the sequence was built from; with `ring_targets` (decoder_inputs = 3) its
    `ring_closure_targets`.
    """
    n = sequence.n_heavy if exclude_hydrogens else sequence.n_atoms
    references = sequence.references[:n]
    item = {
        "index": 0,
        "token_ids": token_ids,
        "atomic_numbers": sequence.atomic_numbers[:n],
        "token_positions": sequence.token_positions[:n] + SequenceTokenizer.BOS_OFFSET,
        "hydrogen_rank": hydrogen_ranks(sequence.parent[:n]),
        "hydrogen_count": sequence.hydrogen_count[:n],
        "references": np.where(references >= 0, references, 0),
        "reference_mask": references >= 0,
        "internal_coords": np.zeros((n, 3), dtype=np.float32),
        "coord_mask": np.zeros((n, 3), dtype=bool),
    }
    if graph_max_hop is not None:
        if parsed is None:
            raise ValueError("graph_max_hop needs the parsed molecule")
        item["token_hops"], item["atom_hops"] = molecule_hop_matrices(parsed, sequence, graph_max_hop, n_atoms=n)
    if ring_targets:
        if parsed is None:
            raise ValueError("ring_targets needs the parsed molecule")
        anchor, bonds_left = ring_closure_targets(parsed, sequence)
        item["ring_anchor"], item["ring_bonds_left"] = anchor[:n], bonds_left[:n]
    return item


DEFAULT_MEDIUM, DEFAULT_SOURCE = VACUUM, MOL3D_SOURCE  # the pretraining data: B3LYP geometry, one structure, vacuum
NULL_CONDITION = "null"


def condition_ids(model, medium: Optional[str] = None, source: Optional[str] = None) -> Optional[Tuple[int, int]]:
    """(medium id, source id) of a conditioned model for the given names ("null": id 0).

    Defaults: no names → vacuum / mol3d_b3lyp (the pretraining data); a medium other than vacuum without a source →
    the null source, because no source of the pretraining data has a solvent (mol3d_b3lyp and geom_xtb are vacuum
    only, round 28): a medium's id alone, with the source dropped out as in training (`--condition_dropout`), is the
    cell every trained medium has seen. A source without a medium → vacuum.

    Returns:
        None for an unconditioned model given no names.
    Raises:
        ValueError: names for an unconditioned model, or names the model was not trained with.
    """
    if not model.cfg.conditioned:
        if medium is not None or source is not None:
            raise ValueError("this checkpoint has no medium / source conditioning")
        return None
    medium = DEFAULT_MEDIUM if medium is None else medium
    if source is None:
        source = DEFAULT_SOURCE if medium == DEFAULT_MEDIUM else NULL_CONDITION
    ids = []
    for name, known in ((medium, model.cfg.condition_media), (source, model.cfg.condition_sources)):
        if name == NULL_CONDITION:
            ids.append(0)
        elif name in known:
            ids.append(known.index(name) + 1)
        else:
            raise ValueError(f"unknown condition {name!r}; the model knows {list(known)} (or {NULL_CONDITION!r})")
    return ids[0], ids[1]


def condition_labels(model, condition: Tuple[int, int]) -> Tuple[str, str]:
    """(medium, source) names of `condition_ids` output ("null" for id 0), e.g. for output files."""
    medium, source = condition
    return ((NULL_CONDITION, *model.cfg.condition_media)[medium], (NULL_CONDITION, *model.cfg.condition_sources)[source])


@torch.no_grad()
def _generate_geometries(
    model, tokenizer: SequenceTokenizer, strings: Sequence[str], exclude_hydrogens: bool, device: torch.device,
    batch_size: int, n_copies: int = 1, bf16: bool = False, condition: Optional[Tuple[int, int]] = None,
    kv_cache: bool = False, **generate_kwargs,
) -> list[list[PredictedGeometry]]:
    """Run `model.generate` on every string `n_copies` times; returns one list of copies per string.

    Strings are parsed once; copies of the same molecule are consecutive rows of the batch. `bf16` runs generation
    under bf16 autocast, as training-time evaluation does; the default is float32. Autoregressive decoding amplifies
    rounding, so the two settings give different geometries for the same weights. `condition`: (medium, source) ids
    (`condition_ids`) for a conditioned model; None: the null condition. `kv_cache`: `cached_generation.cached_generate`
    (same output up to rounding, O(N) instead of O(N^2) decoder row-passes).
    """
    coverage = tokenizer.coverage(strings)
    if coverage["n_with_unknown"]:  # encode() would map them to <unk> and the geometry would be silently wrong
        raise ValueError(f"{coverage['n_with_unknown']} string(s) with tokens outside the vocabulary "
                         f"{coverage['unknown_tokens']}; rewrite SMILES with model_strings()")
    model.eval()
    parsed = [parse_molecule(s, tokenizer.mode) for s in strings]
    sequences = [build_atom_sequence(p, order=model.cfg.atom_order) for p in parsed]
    rows = [i for i in range(len(strings)) for _ in range(n_copies)]
    results: list[list[PredictedGeometry]] = [[] for _ in strings]
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        graph_max_hop = model.cfg.graph_max_hop if model.cfg.graph_bias else None
        items = [
            sequence_to_item(sequences[i], np.asarray(tokenizer.encode(strings[i])), exclude_hydrogens, parsed[i], graph_max_hop,
                             model.cfg.decoder_inputs >= 3)
            for i in chunk
        ]
        if condition is not None:
            for item in items:
                item["medium"], item["source"] = condition
        batch = {k: v.to(device) for k, v in collate_batch(items, tokenizer.pad_id).items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            generated = (cached_generate(model, batch, **generate_kwargs) if kv_cache else model.generate(batch, **generate_kwargs))
            generated = generated.float().cpu().numpy()
        for local, i in enumerate(chunk):
            n = len(items[local]["atomic_numbers"])
            internal = generated[local, :n].astype(np.float64)
            references = sequences[i].references[:n]
            cartesian = internal_to_cartesian(internal, references)
            results[i].append(PredictedGeometry(strings[i], parsed[i], sequences[i], internal, cartesian))
    return results


def predict_geometries(
    model, tokenizer: SequenceTokenizer, strings: Sequence[str], exclude_hydrogens: bool, device: torch.device,
    batch_size: int = 32, bf16: bool = False, medium: Optional[str] = None, source: Optional[str] = None,
    kv_cache: bool = False,
) -> List[PredictedGeometry]:
    """Generate one deterministic (point-decoded) geometry per string (all in `tokenizer.mode`); `bf16`: autocast;
    `medium` / `source`: condition of a conditioned model (`condition_ids`: None = vacuum / mol3d_b3lyp, "null");
    `kv_cache`: cached generation (`cached_generation`)."""
    copies = _generate_geometries(model, tokenizer, strings, exclude_hydrogens, device, batch_size, bf16=bf16,
                                  condition=condition_ids(model, medium, source), kv_cache=kv_cache)
    return [geometries[0] for geometries in copies]


def sample_geometries(
    model,
    tokenizer: SequenceTokenizer,
    strings: Sequence[str],
    n_samples: int,
    temperature: float = 1.0,
    seed: int = 0,
    exclude_hydrogens: bool = False,
    device: torch.device | None = None,
    batch_size: int = 32,
    sample_bond_geometry: bool = False,
    bf16: bool = False,
    medium: Optional[str] = None,
    source: Optional[str] = None,
    kv_cache: bool = False,
) -> list[list[PredictedGeometry]]:
    """Draw `n_samples` conformers per string from the model's predicted distributions.

    Args:
        model: trained model; regression heads give `n_samples` identical point estimates.
        tokenizer: tokenizer of the checkpoint's mode.
        strings: SMILES or SELFIES.
        n_samples: conformers per molecule (>= 1).
        temperature: > 0; < 1 concentrates on the main modes, > 1 explores.
        seed: seeds one torch.Generator for the whole call (reproducible output).
        exclude_hydrogens: heavy atoms only (as the model was trained).
        device: model device (default CPU).
        batch_size: rows per generate call (molecules x samples).
        sample_bond_geometry: also sample r and theta (default: their point estimate).
        bf16: generate under bf16 autocast (default float32).
        kv_cache: cached generation (`cached_generation.cached_generate`).
        medium, source: condition of a conditioned model (`condition_ids`: None = vacuum / mol3d_b3lyp, "null").
    Returns:
        one list of `n_samples` geometries per string, in input order.
    Raises:
        ValueError: n_samples < 1 or temperature <= 0.
    """
    if n_samples < 1 or temperature <= 0:
        raise ValueError(f"need n_samples >= 1 and temperature > 0, got {n_samples}, {temperature}")
    device = device or torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(seed)
    return _generate_geometries(
        model, tokenizer, strings, exclude_hydrogens, device, batch_size, n_copies=n_samples, bf16=bf16,
        condition=condition_ids(model, medium, source), kv_cache=kv_cache,
        decoding="sample", temperature=temperature, generator=generator, sample_bond_geometry=sample_bond_geometry,
    )


def thermal_terms(geometry: PredictedGeometry) -> BondedTerms:
    """Force-field terms of a decoded molecule (`thermal.assign_terms`; the same for every geometry of one string);
    prints a warning to stderr when Sage did not type every term.

    Raises:
        ValueError: hydrogens missing from the geometry, or the molecule cannot be typed.
    """
    if len(geometry.cartesian) != len(geometry.sequence.atomic_numbers):
        raise ValueError("thermal noise needs all hydrogens: use a model trained with hydrogens")
    terms = assign_terms(geometry.to_rdkit_mol())
    warning = typing_warning(terms)
    if warning:
        print(f"thermal noise, {geometry.string}: {warning}", file=sys.stderr)
    return terms


def thermal_geometries(
    geometry: PredictedGeometry, temperature_k: float, n_copies: int, rng: np.random.Generator,
    terms: Optional[BondedTerms] = None,
) -> List[PredictedGeometry]:
    """`n_copies` draws of classical harmonic thermal motion at `temperature_k` around one decoded geometry
    (`thermal.thermal_zmatrix_samples`); T = 0 returns unchanged copies.

    Args:
        geometry: a decoded geometry with all hydrogens (a model trained with hydrogens).
        temperature_k: >= 0 kelvin.
        n_copies: >= 1.
        rng: NumPy generator.
        terms: `thermal_terms(geometry)` of the same string if already computed (default: computed here).
    Returns:
        new PredictedGeometry objects (same string and sequence; Z-matrix and Cartesian coordinates perturbed).
    Raises:
        ValueError: hydrogens missing from the geometry, negative temperature, n_copies < 1, or untypable molecule.
    """
    if terms is None:
        terms = thermal_terms(geometry)
    references = geometry.sequence.references
    internals = thermal_zmatrix_samples(geometry.to_rdkit_mol(), geometry.internal_coords, references, temperature_k,
                                        n_copies, rng, terms=terms)
    return [PredictedGeometry(geometry.string, geometry.parsed, geometry.sequence, internal,
                              internal_to_cartesian(internal, references)) for internal in internals]


def domain_problems(string: str, tokenizer: SequenceTokenizer, model, exclude_hydrogens: bool) -> Tuple[List[str], List[str]]:
    """Why the model cannot place a molecule (refusals) or may place it poorly (warnings).

    Refusals: several fragments ('.'), tokens outside the vocabulary (encoded as <unk>, the geometry would be silently
    wrong), more tokens or atoms than the model's position tables (`max_tokens`, `max_atoms`), a string that does not
    parse into an atom sequence. Warning: a net charge (every training molecule is neutral, CLAUDE.md "Data").

    Args:
        string: a model string (`model_strings` output) in `tokenizer.mode`.
        exclude_hydrogens: the model places heavy atoms only (`load_for_inference`).
    Returns:
        (refusals, warnings), each a list of messages; no refusal means the model can place the molecule.
    """
    if "." in string:
        return ["several fragments ('.'): one molecule per string"], []
    refusals: List[str] = []
    unknown = sorted({t for t in tokenizer.tokenize(string) if t not in tokenizer.token_to_id})
    if unknown:
        refusals.append(f"tokens outside the vocabulary {unknown}")
    elif len(tokenizer.encode(string)) > model.cfg.max_tokens:
        refusals.append(f"{len(tokenizer.encode(string))} tokens, the model takes at most {model.cfg.max_tokens}")
    try:
        parsed = parse_molecule(string, tokenizer.mode)
        sequence = build_atom_sequence(parsed, order=model.cfg.atom_order)
    except ValueError as exc:
        return refusals + [f"cannot build the atom sequence ({exc})"], []
    n_atoms = sequence.n_heavy if exclude_hydrogens else sequence.n_atoms
    if n_atoms > model.cfg.max_atoms:
        refusals.append(f"{n_atoms} atoms, the model places at most {model.cfg.max_atoms}")
    charge = sum(atom.GetFormalCharge() for atom in parsed.mol.GetAtoms())
    warnings = [f"net charge {charge:+d}: the model was trained on neutral molecules only"] if charge else []
    return refusals, warnings


def reference_smiles(parsed: ParsedMolecule) -> str:
    """SMILES of the parsed string's molecule with its stereo (the template of `stereo_matches`, also for SELFIES)."""
    return Chem.MolToSmiles(parsed.mol)


def choose_start(string: str, smiles: str, point: PredictedGeometry, samples: Sequence[PredictedGeometry], mode: str,
                 atom_order: str, rule: str = "gate_consensus", fallback_seed: int = START_FALLBACK_SEED) -> StartGeometry:
    """The start of one molecule from its point decoding and samples under one of START_RULES (`predict_starts`); shared with
    `evaluate.py starts`, which replays the rule on stored generations.

    gate_consensus: candidates ranked by `selection.gate_consensus_order`; point_first: the point, then the samples in order
    (here the samples must exist already; `predict_starts` draws them only when the point fails).
    Either way `structure_checks.select_start` takes the first candidate that passes the checks, as is or MMFF-repaired, else the
    ETKDG+MMFF fallback.

    Raises:
        ValueError: an unknown rule.
    """
    if rule not in START_RULES:
        raise ValueError(f"rule must be one of {START_RULES}, got {rule!r}")
    candidates = [("point", point)] + [(f"sample {k}", g) for k, g in enumerate(samples)]
    if rule == "gate_consensus":
        import selection  # noqa: PLC0415 - selection imports evaluate, which imports this module
        features = selection.geometry_features(string, mode, atom_order, np.stack([g.internal_coords for _, g in candidates]))
        candidates = [candidates[int(c)] for c in selection.gate_consensus_order(features)]
    return select_start(string, smiles, [(label, g.to_rdkit_mol()) for label, g in candidates], fallback_seed)


def predict_starts(
    model, tokenizer: SequenceTokenizer, strings: Sequence[str], exclude_hydrogens: bool, device: torch.device,
    n_samples: int = 32, seed: int = 0,
    batch_size: int = 32, bf16: bool = False, medium: Optional[str] = None, source: Optional[str] = None,
    kv_cache: bool = False, fallback_seed: int = START_FALLBACK_SEED, rule: str = DEFAULT_START_RULE,
) -> List[StartGeometry]:
    """One all-atom starting geometry per string for a DFT (or other QC) optimisation.

    rule "point_first" (round 22; the default since 2026-11-09, DEFAULT_START_RULE): the point decoding or its repair when
    it passes; samples are drawn and tried in order only when it fails (~6 % of T10k: ring-fusion stereocentres, E/Z bonds,
    macrocycle closure), then the fallback. Study B: fewer DFT steps than gate_consensus (0.724 vs 0.791 of ETKDG+MMFF).
    rule "gate_consensus" (the default 2026-10-29 to 11-09): every molecule gets `n_samples` model samples (temperature 1, drawn
    per molecule with `seed`); the point decoding and the samples are ranked by `selection.gate_consensus_order` (no
    clash and rings closed first, then the lowest mean RMSD to the other candidates; E23: -0.024 A on the T10k point RMSD
    with 32 samples), and the first candidate that is the string's molecule (bonds perceived from distances and the
    specified stereo, `structure_checks`), as is or after an MMFF94 repair, is the start, else the ETKDG+MMFF fallback
    (`structure_checks.select_start`).

    Args:
        model, tokenizer, exclude_hydrogens: `load_for_inference` output (a model trained with hydrogens); strings: model
            strings.
        n_samples: samples per molecule, 0..MAX_START_SAMPLES (0: the point decoding, then the fallback); seed: sampling
            seed.
        batch_size, bf16, medium, source, kv_cache: as `predict_geometries`.
        fallback_seed: ETKDG seed of the fallback.
        rule: one of START_RULES.
    Returns:
        one StartGeometry per string, in input order.
    Raises:
        ValueError: n_samples outside [0, MAX_START_SAMPLES], an unknown rule, or the model places heavy atoms only.
    """
    if not 0 <= n_samples <= MAX_START_SAMPLES:
        raise ValueError(f"n_samples must be in [0, {MAX_START_SAMPLES}], got {n_samples}")
    if rule not in START_RULES:
        raise ValueError(f"rule must be one of {START_RULES}, got {rule!r}")
    if exclude_hydrogens:
        raise ValueError("starting geometries need a model trained with hydrogens")
    points = predict_geometries(model, tokenizer, strings, False, device, batch_size, bf16=bf16, medium=medium,
                                source=source, kv_cache=kv_cache)
    smiles = [reference_smiles(g.parsed) for g in points]
    if rule == "gate_consensus":
        starts = []
        for string, smi, point in zip(strings, smiles, points):
            samples = (sample_geometries(model, tokenizer, [string], n_samples, 1.0, seed, False, device, batch_size,
                                         bf16=bf16, medium=medium, source=source, kv_cache=kv_cache)[0] if n_samples else [])
            starts.append(choose_start(string, smi, point, samples, tokenizer.mode, model.cfg.atom_order, rule, fallback_seed))
        return starts
    starts: List[Optional[StartGeometry]] = [first_valid_start(s, smi, [("point", g.to_rdkit_mol())])
                                             for s, smi, g in zip(strings, smiles, points)]
    for i in [i for i, start in enumerate(starts) if start is None]:
        # one sampling call per molecule with the same seed: a molecule's start does not depend on the other inputs
        samples = (sample_geometries(model, tokenizer, [strings[i]], n_samples, 1.0, seed, False, device, batch_size,
                                     bf16=bf16, medium=medium, source=source, kv_cache=kv_cache)[0] if n_samples else [])
        starts[i] = select_start(strings[i], smiles[i], [(f"sample {k}", g.to_rdkit_mol()) for k, g in enumerate(samples)],
                                 fallback_seed)
    return starts


def training_form(smiles: str) -> str:
    """RDKit canonical, kekulized, isomeric SMILES (the form of the training strings).

    The vocabularies have no aromatic tokens (`c`, `n`, `[nH]`, ...), so aromatic input must be kekulized.

    Raises:
        ValueError: RDKit cannot parse the string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles!r}")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True)


def model_strings(strings: Sequence[str], tokenizer: SequenceTokenizer, input_mode: Optional[str] = None) -> List[str]:
    """Rewrite user strings in the form the model was trained on (training form; SELFIES for a SELFIES model).

    Args:
        strings: input strings, all in `input_mode`.
        tokenizer: tokenizer of the checkpoint (its mode is the model's mode).
        input_mode: "smiles" or "selfies" (default: the model's mode). SMILES are rewritten with `training_form`
            and, for a SELFIES model, converted with `smiles_to_selfies`; SELFIES are used as given.
    Returns:
        the strings to feed the model, in input order.
    Raises:
        ValueError: SMILES that RDKit cannot parse or SELFIES input for a SMILES model. Tokens outside the vocabulary
            are refused where the strings are generated (`_generate_geometries`).
    """
    input_mode = input_mode or tokenizer.mode
    if input_mode == "smiles":
        rewritten = [training_form(s) for s in strings]
        if tokenizer.mode == "selfies":
            rewritten = [smiles_to_selfies(s)[0] for s in rewritten]
    elif tokenizer.mode == "selfies":
        rewritten = list(strings)
    else:
        raise ValueError("SELFIES input needs a SELFIES model")
    return rewritten


def load_for_inference(checkpoint: str, device: torch.device, vocab_file: Optional[str] = None, weights: Optional[str] = None):
    """Load model + tokenizer from a checkpoint (vocab path stored in the checkpoint unless overridden).

    `weights`: "ema" or "raw" (`training.load_model_from_checkpoint`); None: raw (since 2026-10-13; before, EMA when saved).
    """
    model, configs = load_model_from_checkpoint(checkpoint, device, weights=weights)
    data_cfg = configs["data"]
    tokenizer = SequenceTokenizer(vocab_file or data_cfg["vocab_file"], data_cfg["mode"])
    return model, tokenizer, bool(data_cfg.get("exclude_hydrogens", False))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--strings", nargs="*", default=[], help="SMILES or SELFIES strings (see --input_mode)")
    p.add_argument("--input_mode", choices=["smiles", "selfies"], default=None,
                   help="Mode of the input strings (default: the checkpoint's); SMILES are kekulized and canonicalized first")
    p.add_argument("--input_file", default=None, help="Text file with one string per line")
    p.add_argument("--vocab_file", default=None, help="Override the vocabulary path stored in the checkpoint")
    p.add_argument("--output_dir", default=None, help="Write one file per molecule here")
    p.add_argument("--format", choices=["xyz", "sdf", "json"], default="xyz")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--decoding", choices=["point", "sample"], default="point", help="point: deterministic, sample: draw conformers")
    p.add_argument("--n_samples", type=int, default=1,
                   help="Conformers per molecule (--decoding sample), or thermal copies of the point estimate (--temperature_k > 0)")
    p.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (--decoding sample)")
    p.add_argument("--temperature_k", type=float, default=0.0,
                   help="Classical thermal motion in kelvin around each decoded structure (thermal.py; default 0: none)")
    p.add_argument("--seed", type=int, default=0, help="Sampling seed (--decoding sample, --temperature_k)")
    p.add_argument("--sample_bond_geometry", action="store_true", help="Also sample r and theta (default: point estimate)")
    p.add_argument("--weights", choices=["ema", "raw"], default="raw",
                   help="Weight set to load (raw since 2026-10-13: better von Mises generation; ema: the averaged weights)")
    p.add_argument("--medium", default=None,
                   help=f"Conditioned models: medium (default {DEFAULT_MEDIUM}; {NULL_CONDITION!r}: unknown)")
    p.add_argument("--source", default=None,
                   help=f"Conditioned models: geometry source / level of theory (default {DEFAULT_SOURCE} in {DEFAULT_MEDIUM}, "
                        f"{NULL_CONDITION!r} with another medium; {NULL_CONDITION!r}: unknown)")
    p.add_argument("--start", action="store_true",
                   help="One checked all-atom starting geometry per molecule for a DFT / QC optimisation (predict_starts): "
                        "the checked point decoding, else --start_samples samples (--start_rule), else ETKDG+MMFF; "
                        "xyz or sdf with charge, multiplicity and source")
    p.add_argument("--start_samples", type=int, default=32,
                   help=f"--start: samples per molecule, 0-{MAX_START_SAMPLES} (point_first: only when the point fails)")
    p.add_argument("--start_rule", choices=START_RULES, default=DEFAULT_START_RULE,
                   help="--start: point_first (default) takes the checked point and samples only when it fails; gate_consensus "
                        "ranks the point and the samples (selection.py, E23)")
    p.add_argument("--kv_cache", action="store_true", help="Cached generation (cached_generation.py; same output up to rounding, faster)")
    p.add_argument("--bf16", action="store_true",
                   help="Generate under bf16 autocast, as evaluate.py generate does by default (GPU); default float32")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def placeable_strings(strings: Sequence[str], tokenizer: SequenceTokenizer, model, exclude_hydrogens: bool,
                      input_mode: Optional[str] = None) -> List[Tuple[int, str]]:
    """(input index, model string) of every input the model can place; the others are reported on stderr and skipped,
    so one bad string does not stop a batch (`model_strings` per string, then `domain_problems`; warnings printed)."""
    placeable = []
    for k, string in enumerate(strings):
        try:
            model_string = model_strings([string], tokenizer, input_mode)[0]
        except ValueError as exc:
            print(f"molecule {k} {string!r}: skipped ({exc})", file=sys.stderr)
            continue
        refusals, warnings = domain_problems(model_string, tokenizer, model, exclude_hydrogens)
        for warning in warnings:
            print(f"molecule {k} {string!r}: warning: {warning}", file=sys.stderr)
        if refusals:
            print(f"molecule {k} {string!r}: skipped ({'; '.join(refusals)})", file=sys.stderr)
            continue
        placeable.append((k, model_string))
    return placeable


def main(argv=None):
    args = parse_args(argv)
    strings = list(args.strings)
    if args.input_file:
        with open(args.input_file) as f:
            strings += [line.strip() for line in f if line.strip()]
    if not strings:
        raise SystemExit("no input strings given")
    n_inputs = len(strings)
    if args.start and not 0 <= args.start_samples <= MAX_START_SAMPLES:
        raise SystemExit(f"--start_samples must be in [0, {MAX_START_SAMPLES}], got {args.start_samples}")
    device = torch.device(args.device)
    model, tokenizer, exclude_hydrogens = load_for_inference(args.checkpoint, device, args.vocab_file, args.weights)
    condition_ids(model, args.medium, args.source)  # unknown names fail before any generation
    if args.temperature_k < 0 or args.n_samples < 1:
        raise SystemExit(f"need --temperature_k >= 0 and --n_samples >= 1, got {args.temperature_k}, {args.n_samples}")
    if args.temperature_k > 0 and exclude_hydrogens:
        raise SystemExit("--temperature_k needs a model trained with hydrogens")
    if args.start and (args.decoding != "point" or args.temperature_k > 0 or args.format == "json" or exclude_hydrogens):
        raise SystemExit("--start takes neither --decoding sample, --temperature_k nor --format json, and needs a model "
                         "trained with hydrogens")
    placeable = placeable_strings(strings, tokenizer, model, exclude_hydrogens, args.input_mode)
    if not placeable:
        raise SystemExit("no input string can be placed by this model")
    indices, strings = [k for k, _ in placeable], [s for _, s in placeable]
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    if args.start:
        starts = predict_starts(model, tokenizer, strings, exclude_hydrogens, device, args.start_samples, args.seed,
                                args.batch_size, args.bf16, args.medium, args.source, args.kv_cache, rule=args.start_rule)
        unchecked = []
        for k, start in zip(indices, starts):
            charge, multiplicity = start.charge_and_multiplicity()
            print(f"molecule {k} {start.string}: source {start.source}, topology_ok {int(start.topology_ok)}, "
                  f"stereo_ok {int(start.stereo_ok)}, charge {charge}, multiplicity {multiplicity}")
            if not (start.topology_ok and start.stereo_ok):  # no file: a QC run must not start from it unnoticed
                print(f"molecule {k} {start.string}: warning: no start passes the structure checks (source "
                      f"{start.source}); no file written", file=sys.stderr)
                unchecked.append(k)
            elif args.output_dir:
                path = os.path.join(args.output_dir, f"molecule_{k:05d}.{args.format}")
                write_start(path, args.format, start)
                print(f"written {path}")
        skipped = sorted(set(range(n_inputs)) - set(indices))  # placeable_strings refused them
        if unchecked or skipped:  # a batch QC run must not continue on fewer molecules unnoticed (round 25)
            raise SystemExit(f"{len(unchecked)} molecule(s) without a checked start: {unchecked}; "
                             f"{len(skipped)} input(s) skipped: {skipped}")
        return
    if args.decoding == "point":
        results = [[g] for g in predict_geometries(model, tokenizer, strings, exclude_hydrogens, device, args.batch_size,
                                                   args.bf16, args.medium, args.source, args.kv_cache)]
    else:
        results = sample_geometries(
            model, tokenizer, strings, args.n_samples, args.temperature, args.seed, exclude_hydrogens, device,
            args.batch_size, args.sample_bond_geometry, args.bf16, args.medium, args.source, args.kv_cache,
        )
    if args.temperature_k > 0:
        rng = np.random.default_rng(args.seed)
        n_copies = args.n_samples if args.decoding == "point" else 1
        noisy = []
        for samples in results:
            try:  # typed once per molecule; one untypable molecule does not stop the batch
                terms = thermal_terms(samples[0])
                noisy.append([copy for geometry in samples
                              for copy in thermal_geometries(geometry, args.temperature_k, n_copies, rng, terms)])
            except ValueError as exc:
                print(f"thermal noise, {samples[0].string}: skipped ({exc})", file=sys.stderr)
                noisy.append([])
        results = noisy
    sampled = args.decoding == "sample" or args.temperature_k > 0
    for k, samples in zip(indices, results):  # file numbers keep the input position, skipped inputs leave gaps
        if not samples:
            continue
        for s, result in enumerate(samples):
            label = f" (sample {s})" if sampled else ""
            print(f"\n# {result.string}{label}\n{result.zmatrix_table()}")
        if not args.output_dir:
            continue
        path = os.path.join(args.output_dir, f"molecule_{k:05d}.{args.format}")
        write_geometries(path, args.format, samples, sampled=sampled)
        print(f"written {path}")


def geometry_record(samples: list[PredictedGeometry]) -> dict:
    """JSON record of one molecule's geometries (one per sample; point decoding: one), atoms in placement order.

    Static part, shared by all samples: `version`, `string`, `mode`, `atom_order`, `tokens` (tokenizer output),
    per atom `symbols`, `atomic_numbers`, `token_positions` (index into `tokens`; hydrogens: their parent's token),
    `parent` (hydrogens: sequence index of the parent heavy atom, heavy atoms -1), `references` ([ref1, ref2, ref3],
    -1 undefined), and `bonds` ([i, j, order], i < j: the bond orders of the parsed string's RDKit molecule, aromatic
    1.5; hydrogens implicit in the string 1.0). Per sample under `samples`:
    `internal_coords` ([r A, theta deg, phi deg]) and `cartesian` (A). Frame k of the placement is `cartesian[:k + 1]`.

    Args:
        samples: geometries of one molecule (same string), as returned by predict_geometries / sample_geometries.
    Returns:
        a JSON-serialisable dict.
    Raises:
        ValueError: no samples, or samples of different strings.
    """
    if not samples or len({g.string for g in samples}) != 1:
        raise ValueError("geometry_record needs >= 1 geometry, all of the same string")
    first = samples[0]
    sequence, n = first.sequence, len(first.cartesian)
    # bonds of the parsed string (its RDKit bond orders), mapped to sequence indices; implicit hydrogens bond to parent
    seq_of_mol = {int(m): i for i, m in enumerate(sequence.mol_atom_index[:n]) if m >= 0}
    bonds = [
        [*sorted((seq_of_mol[b.GetBeginAtomIdx()], seq_of_mol[b.GetEndAtomIdx()])), b.GetBondTypeAsDouble()]
        for b in first.parsed.mol.GetBonds() if b.GetBeginAtomIdx() in seq_of_mol and b.GetEndAtomIdx() in seq_of_mol
    ]
    bonds += [[int(sequence.parent[i]), i, 1.0] for i in range(n) if sequence.parent[i] >= 0 and sequence.mol_atom_index[i] < 0]
    return {
        "version": GEOMETRY_JSON_VERSION, "string": first.string, "mode": first.parsed.mode,
        "atom_order": sequence.atom_order, "tokens": list(first.parsed.tokens),
        "symbols": list(sequence.symbols[:n]), "atomic_numbers": sequence.atomic_numbers[:n].tolist(),
        "token_positions": sequence.token_positions[:n].tolist(), "parent": sequence.parent[:n].tolist(),
        "references": sequence.references[:n].tolist(), "bonds": sorted(bonds),
        "samples": [{"internal_coords": g.internal_coords.tolist(), "cartesian": g.cartesian.tolist()} for g in samples],
    }


def write_geometries(path: str, file_format: str, samples: list[PredictedGeometry], sampled: bool) -> None:
    """Write the geometries of one molecule: point decoding as one structure; sampled conformers as
    multi-frame XYZ or one SDF record each (property `sample_index`); JSON: `geometry_record` either way."""
    if file_format == "xyz":
        with open(path, "w") as f:
            f.write("".join(result.to_xyz() for result in samples))
    elif file_format == "sdf":
        writer = Chem.SDWriter(path)
        for index, result in enumerate(samples):
            mol = result.to_rdkit_mol()
            if sampled:
                mol.SetIntProp("sample_index", index)
            writer.write(mol)
        writer.close()
    else:
        with open(path, "w") as f:
            json.dump(geometry_record(samples), f, indent=1)

if __name__ == "__main__":
    main()
