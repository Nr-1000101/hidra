#!/usr/bin/env python
"""Make every mol3d SMILES/SELFIES describe exactly the atoms of its 3D structure, with valid valences
(2026-10-07).

The mol3d strings were written by RDKit from Molecule3D's SDF files (dataset/scripts/data_mine.ipynb), which
carry no formal charges. The original PubChemQC calculations were neutral (every mol3d string has net charge 0),
but RDKit's perception of the charge-less records produced two artefacts (string audit job 22592723,
results/h_mismatch/):
  * hydrogens that are not in the geometry: implicit-hydrogen perception filled "missing" valence, e.g. a
    three-coordinate S became [SH]; 140 512 rows (3.6 %) have 1-7 more H in the SMILES than in the coordinates;
  * radicals where the neutral molecule is closed-shell: CS(=O)O written as C[S]([O])O, CO as [C]=O, N2O as
    [N][N][O]; ~12 % of the molecules contain radical electrons.

Repair of an affected row (more SMILES hydrogens than 3D hydrogens, or radical electrons), never guessing a
total charge: the string's heavy-atom graph is kept and every heavy atom gets exactly the hydrogens the 3D
data attaches to it (atom_mapping.map_molecule); then
  1. closed-shell neutral: bond orders (and, only if unavoidable, formal charges summing to 0) are re-assigned
     with RDKit's DetermineBondOrders, neutral hypervalent forms (S(=O), P(=S)) first as in mol3d;
  2. otherwise (odd electron count, or no closed-shell structure), if the hydrogens disagreed: the string's
     bond orders and charges are kept and left-over valence becomes radical electrons;
  3. otherwise (radicals, but the right hydrogens and no closed-shell structure) the row is left unchanged.
Stereo is read from the coordinates and the strings are rewritten in the mol3d convention
(common.strings_from_3d_mol: canonical kekulized isomeric SMILES, isomeric SELFIES; non-stereo SELFIES as in
data_mine.ipynb). Every new string is verified: it must map onto the 3D data with every heavy atom's hydrogen
count matching.

File changes (in place; originals kept once as `smiles_original` / `selfies_original` /
`selfies_nostereo_original` / `selfies_status_original`):
    smiles, selfies, selfies_nostereo, selfies_status   rewritten for repaired rows
    hydrogen_repair (n,) int8   0 unchanged, 1 closed-shell structure, 2 hydrogens corrected (radicals kept),
                                -1 not repairable (preprocess drops it: its hydrogen counts still disagree)
    attrs["isomers"]            rebuilt from the new smiles column ({smiles: [rows]})

Usage:
    python repair_hydrogens.py ../mol3d_data/mol3d_mil1.h5 ... --n_workers 127 --report report.json [--dry_run]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from typing import Optional, Sequence, Tuple

import h5py
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from common import apply_to_each, ordered_parallel_map, strings_from_3d_mol  # noqa: F401 (common applies the SELFIES constraints)
from reencode_selfies import encode_one

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "internal_coords_encoder_decoder"))
from atom_mapping import map_molecule  # noqa: E402
from molecule_graph import ParsedMolecule, parse_molecule, smiles_to_selfies  # noqa: E402

UNCHANGED, CLOSED_SHELL, HYDROGENS_CORRECTED, NOT_REPAIRABLE = 0, 1, 2, -1


def implied_hydrogen_total(smiles: str) -> int:
    """Number of hydrogens the SMILES implies (implicit, bracket and explicit [H])."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    return sum(a.GetTotalNumHs() for a in mol.GetAtoms()) + sum(a.GetAtomicNum() == 1 for a in mol.GetAtoms())


def has_radicals(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None and any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())


def skeleton_with_3d_hydrogens(parsed: ParsedMolecule, symbols: Sequence[str], coords: np.ndarray) -> Chem.RWMol:
    """Unsanitized molecule: the string's heavy atoms (charge, isotope) and kekulized bonds, plus exactly the
    3D data's hydrogens as explicit atoms, with the 3D conformer. No implicit hydrogens are allowed.

    Raises:
        atom_mapping.AtomMappingError: the 3D data cannot be aligned with the string.
    """
    mapped = map_molecule(parsed, symbols, coords)
    sequence = mapped.sequence
    kekulized = Chem.Mol(parsed.mol)
    Chem.Kekulize(kekulized, clearAromaticFlags=True)
    editable = Chem.RWMol()
    for i in range(sequence.n_heavy):
        source = kekulized.GetAtomWithIdx(int(sequence.mol_atom_index[i]))
        atom = Chem.Atom(source.GetAtomicNum())
        atom.SetFormalCharge(source.GetFormalCharge())
        atom.SetIsotope(source.GetIsotope())
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    mol_to_seq = {int(sequence.mol_atom_index[i]): i for i in range(sequence.n_heavy)}
    for bond in kekulized.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in mol_to_seq and b in mol_to_seq:
            editable.AddBond(mol_to_seq[a], mol_to_seq[b], bond.GetBondType())
    for h in range(sequence.n_heavy, sequence.n_atoms):
        index = editable.AddAtom(Chem.Atom(1))
        editable.AddBond(int(sequence.parent[h]), index, Chem.BondType.SINGLE)
    conformer = Chem.Conformer(sequence.n_atoms)
    for i, xyz in enumerate(mapped.coords):
        conformer.SetAtomPosition(i, [float(v) for v in xyz])
    editable.AddConformer(conformer, assignId=True)
    return editable


def keep_bond_orders(skeleton: Chem.RWMol) -> Chem.Mol:
    """The skeleton as written (string bond orders and charges), radicals where valence is left over.

    Raises:
        ValueError: a 3D hydrogen exceeds an atom's valence (the hydrogen sits elsewhere than the string implies).
    """
    mol = Chem.Mol(skeleton)
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001 - valence errors and friends
        raise ValueError(f"invalid valence with the 3D hydrogens: {exc}") from exc
    Chem.AssignRadicals(mol)
    return mol


HYPERVALENT_ELEMENTS = {"P", "S", "Se", "As", "Cl", "Br", "I"}  # neutral valence above the octet allowed in mol3d


def neutralize_ylides(mol: Chem.Mol) -> Chem.Mol:
    """Turn bonded [X+]-[Y-] pairs on hypervalent atoms into a neutral double bond (C[S+](C)[O-] -> CS(C)=O),
    the form mol3d uses; N+/O- (nitro), [C-]#[O+] and N#[N+][O-] stay charge-separated as in RDKit and mol3d."""
    editable = Chem.RWMol(mol)
    for bond in editable.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetFormalCharge() < 0:
            a, b = b, a
        if a.GetFormalCharge() == 1 and b.GetFormalCharge() == -1 and a.GetSymbol() in HYPERVALENT_ELEMENTS \
                and bond.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
            bond.SetBondType(Chem.BondType.DOUBLE if bond.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.TRIPLE)
            a.SetFormalCharge(0)
            b.SetFormalCharge(0)
    result = editable.GetMol()
    try:
        Chem.SanitizeMol(result)
    except Exception:  # noqa: BLE001 - keep the charge-separated form if the neutral one is not valid
        return mol
    return result


def charges_are_local(mol: Chem.Mol) -> bool:
    """True if every charged atom is bonded to an atom of opposite charge (zwitterionic groups such as N#[N+][O-]
    or [C-]#[O+]); separated charges across the molecule are not a sensible neutral structure."""
    for atom in mol.GetAtoms():
        charge = atom.GetFormalCharge()
        if charge and not any(n.GetFormalCharge() * charge < 0 for n in atom.GetNeighbors()):
            return False
    return True


def closed_shell_neutral(skeleton: Chem.RWMol) -> Chem.Mol:
    """Closed-shell, net-neutral bond orders for the skeleton's atoms and hydrogens.

    Uncharged structures are tried first; formal charges are allowed only if unavoidable and only in bonded
    +/- pairs ([C-]#[O+], N#[N+][O-]); bonded pairs on hypervalent atoms are then written neutral (S(=O), P(=S))
    as in mol3d.

    Raises:
        ValueError: no such structure (e.g. an odd number of electrons).
    """
    for allow_charges in (False, True):
        mol = Chem.RWMol(skeleton)
        for bond in mol.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
        for atom in mol.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetNumRadicalElectrons(0)
            atom.SetIsAromatic(False)
            atom.SetNoImplicit(True)
        mol = mol.GetMol()
        try:
            rdDetermineBonds.DetermineBondOrders(mol, charge=0, allowChargedFragments=allow_charges, embedChiral=False)
            Chem.SanitizeMol(mol)
        except Exception:  # noqa: BLE001 - no valid assignment for this setting
            continue
        mol = neutralize_ylides(mol)
        if Chem.GetFormalCharge(mol) == 0 and charges_are_local(mol) and not any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            return mol
    raise ValueError("no closed-shell neutral structure")


def hydrogens_match(smiles: str, symbols: Sequence[str], coords: np.ndarray) -> bool:
    """True if every heavy atom of `smiles` carries exactly the hydrogens the 3D data attaches to it."""
    if implied_hydrogen_total(smiles) != list(symbols).count("H"):
        return False
    return bool(map_molecule(parse_molecule(smiles, "smiles"), symbols, coords).hydrogen_count_matches)


def _strings(mol: Chem.Mol) -> dict:
    strings = strings_from_3d_mol(mol)
    selfies, status = encode_one(strings.smiles)
    flat = Chem.MolToSmiles(Chem.MolFromSmiles(strings.smiles), kekuleSmiles=True, canonical=True, isomericSmiles=False)
    flat_selfies, _ = smiles_to_selfies(flat)  # round-trip checked (plain sf.encoder is not, audit job 22593159)
    return {"smiles": strings.smiles, "selfies": selfies, "selfies_status": status, "selfies_nostereo": flat_selfies}


def repair_row(smiles: str, symbols: Sequence[str], coords: np.ndarray) -> Tuple[int, Optional[dict], str]:
    """Check one row and repair its strings if needed (module docstring).

    Rows with the right hydrogen total and no radicals are returned UNCHANGED without the (expensive) 3D mapping;
    the rare per-atom disagreements with equal totals are left to preprocess.py, which drops them.

    Returns:
        (status, new strings {"smiles", "selfies", "selfies_status", "selfies_nostereo"} or None, reason).
    """
    try:
        hydrogens_differ = implied_hydrogen_total(smiles) != list(symbols).count("H")
        if not hydrogens_differ and not has_radicals(smiles):
            return UNCHANGED, None, ""
        skeleton = skeleton_with_3d_hydrogens(parse_molecule(smiles, "smiles"), symbols, coords)
        candidates = []
        try:
            candidates.append((CLOSED_SHELL, closed_shell_neutral(skeleton)))
        except ValueError:
            pass
        if hydrogens_differ:
            try:
                candidates.append((HYDROGENS_CORRECTED, keep_bond_orders(skeleton)))
            except ValueError as exc:
                reason = str(exc)
        if not candidates:
            return (NOT_REPAIRABLE, None, reason) if hydrogens_differ else (UNCHANGED, None, "radicals kept: no closed-shell structure")
        for code, mol in candidates:
            try:
                strings = _strings(mol)  # raises ValueError if no faithful SELFIES exists
            except ValueError:
                continue
            if strings["selfies_status"] >= 0 and hydrogens_match(strings["smiles"], symbols, coords):
                return code, strings, ""
        return (NOT_REPAIRABLE, None, "repaired strings failed verification") if hydrogens_differ else (UNCHANGED, None, "closed-shell string failed verification")
    except Exception as exc:  # noqa: BLE001 - reported per row
        return NOT_REPAIRABLE, None, f"{type(exc).__name__}: {str(exc)[:150]}"


def _repair_job(job: tuple) -> tuple:
    smiles, atoms, coords = job
    return repair_row(smiles, atoms.split("|"), np.asarray(coords, dtype=np.float64).reshape(-1, 3))


def _decode(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def isomer_index(smiles: Sequence[str]) -> dict:
    """{smiles: [row indices]} in row order (the layout of attrs["isomers"])."""
    index: dict = {}
    for row, s in enumerate(smiles):
        index.setdefault(s, []).append(row)
    return index


def repair_file(path: str, n_workers: int, dry_run: bool, chunk_size: int = 256) -> dict:
    """Repair one molecule file in place (module docstring); returns a summary."""
    start = time.time()
    with h5py.File(path, "r") as h:
        smiles = [_decode(s) for s in h["smiles"][:]]
        atoms = [_decode(a) for a in h["atoms"][:]]
        coords = h["coords"][:]
        columns = {name: h[name][:] for name in ("selfies", "selfies_nostereo", "selfies_status")}
        stored_isomers = json.loads(h.attrs["isomers"]) if "isomers" in h.attrs else None
    task = functools.partial(apply_to_each, _repair_job)
    results = list(ordered_parallel_map(task, zip(smiles, atoms, coords), n_workers, chunk_size))
    status = np.array([r[0] for r in results], dtype=np.int8)
    new = {name: list(values) for name, values in columns.items()}
    new_smiles = list(smiles)
    for row, (code, strings, _) in enumerate(results):
        if code in (CLOSED_SHELL, HYDROGENS_CORRECTED):
            new_smiles[row] = strings["smiles"]
            for name in ("selfies", "selfies_nostereo", "selfies_status"):
                new[name][row] = strings[name]
    repaired_rows = np.flatnonzero(status > 0)
    summary = {
        "file": path, "rows": len(smiles), "seconds": None,
        "rows_by_status": {name: int((status == code).sum()) for name, code in (("unchanged", UNCHANGED), ("closed_shell", CLOSED_SHELL),
                                                                             ("hydrogens_corrected", HYDROGENS_CORRECTED), ("not_repairable", NOT_REPAIRABLE))},
        "isomers_attr_matched_old_column": stored_isomers == isomer_index(smiles) if stored_isomers is not None else None,
        "repaired_examples": [f"{smiles[r]} -> {new_smiles[r]}" for r in repaired_rows[:30]],
        "not_repairable_examples": [{"smiles": smiles[r], "reason": results[r][2]} for r in np.flatnonzero(status == NOT_REPAIRABLE)[:30]],
        "repaired_with_radicals": int(sum(1 for r in repaired_rows
                                          if any(a.GetNumRadicalElectrons() for a in Chem.MolFromSmiles(new_smiles[r]).GetAtoms()))),
    }
    if not dry_run:
        string_dtype = h5py.string_dtype("utf-8")
        with h5py.File(path, "r+") as h:
            for name in ("smiles", "selfies", "selfies_nostereo", "selfies_status"):
                if f"{name}_original" not in h:
                    h.copy(name, f"{name}_original")
            for name, values, dtype in (("smiles", new_smiles, string_dtype), ("selfies", new["selfies"], string_dtype),
                                        ("selfies_nostereo", new["selfies_nostereo"], string_dtype),
                                        ("selfies_status", new["selfies_status"], np.int8)):
                attrs = dict(h[name].attrs)
                del h[name]
                data = np.array([_decode(v) for v in values], dtype=object) if dtype is string_dtype else np.asarray(values, dtype=dtype)
                h.create_dataset(name, data=data, dtype=dtype)
                for key, value in attrs.items():
                    h[name].attrs[key] = value
            if "hydrogen_repair" in h:
                del h["hydrogen_repair"]
            h.create_dataset("hydrogen_repair", data=status)
            h["hydrogen_repair"].attrs["meaning"] = "0 unchanged, 1 closed-shell structure, 2 hydrogens corrected (radicals kept), -1 not repairable (repair_hydrogens.py)"
            if stored_isomers is not None:
                h.attrs["isomers"] = json.dumps(isomer_index(new_smiles))
    summary["seconds"] = round(time.time() - start)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--n_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--report", default=None)
    parser.add_argument("--dry_run", action="store_true", help="report only, do not modify the files")
    args = parser.parse_args(argv)
    summaries = []
    for path in args.files:
        summary = repair_file(path, args.n_workers, args.dry_run)
        print(json.dumps({k: v for k, v in summary.items() if not k.endswith("examples")}), flush=True)
        summaries.append(summary)
    if args.report:
        with open(args.report, "w") as f:
            json.dump(summaries, f, indent=1)


if __name__ == "__main__":
    main()
