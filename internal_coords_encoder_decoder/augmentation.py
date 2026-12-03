"""Randomized-SMILES augmentation: the same molecule and geometry under another valid SMILES string.

A training molecule is stored as one (canonical) SMILES with its atom sequence, Z-matrix and Cartesian coordinates
(preprocess.py). `randomized_smiles_molecule` writes another SMILES of the same heavy-atom graph and rebuilds the
molecule arrays for it as preprocessing would have for that string (graph arrays identical, Z-matrix values up to a
symmetric relabelling of equivalent atoms):

    stored string + Cartesians (sequence order; `RaggedInternalCoords.load(with_cartesian=True)`)
        --heavy_atom_mol, seeded atom permutation, MolToSmiles(canonical=False)--> random kekulized SMILES
        --RDKit output atom order--> heavy-atom correspondence (no graph matching: the string is written from the graph)
        --build_atom_sequence(order), atom_mapping.order_hydrogens--> new sequence, references, hydrogen order
        --cartesian_to_internal, coordinate_validity_mask--> Z-matrix targets of the new string

The geometry is unchanged; only the string, the placement order (for atom order "string") and the Z-matrix frames change,
so the model sees each molecule written in many ways (Bjerrum 2017, arXiv:1703.07076; Arus-Pous et al. 2019,
J. Cheminform. 11:71). Only SMILES: a SELFIES string can reorder atoms relative to its SMILES and would need the SELFIES
attribution instead of RDKit's output order. Strings whose stereo the rewrite cannot keep are not rewritten: E/Z
defined by an explicit hydrogen ("[H]/N=C(/N)C", dropped by `heavy_atom_mol`) and non-tetrahedral tags (@TB, @OH, @SP),
whose numbers depend on the neighbour order (a random order changed [P@TB6] into [P@TB4] in a test).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atom_mapping import order_hydrogens  # noqa: E402
from molecule_graph import build_atom_sequence, heavy_atom_mol, parse_molecule, string_ranks  # noqa: E402
from zmatrix import cartesian_to_internal, coordinate_validity_mask  # noqa: E402


UNREPRESENTABLE_STEREO = ("@TB", "@OH", "@SP")


def random_smiles(smiles: str, seed: int) -> Tuple[str, np.ndarray]:
    """A random kekulized, isomeric SMILES of the heavy-atom graph of `smiles`, reproducible for a seed.

    RDKit's `doRandom` does not follow `rdBase.SeedRandomNumberGenerator`, so the randomness is a seeded permutation of the
    atom indices followed by a non-canonical SMILES (written depth-first from atom 0 of the permuted molecule).

    Args:
        smiles: a SMILES of the dataset (heavy atoms in string order).
        seed: permutation seed.
    Returns:
        (random SMILES, output_order): heavy atom k of the new string is heavy atom output_order[k] of `smiles`.
    Raises:
        ValueError: unparsable string or a molecule RDKit cannot kekulize.
    """
    heavy = heavy_atom_mol(parse_molecule(smiles, "smiles"))
    Chem.Kekulize(heavy, clearAromaticFlags=True)
    permutation = np.random.default_rng(seed).permutation(heavy.GetNumAtoms())
    permuted = Chem.RenumberAtoms(heavy, [int(i) for i in permutation])  # atom j of `permuted` is atom permutation[j]
    written = Chem.MolToSmiles(permuted, canonical=False, kekuleSmiles=True, isomericSmiles=True)
    output = np.asarray(list(permuted.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"]), dtype=np.int64)
    return written, permutation[output]


def randomized_smiles_molecule(
    smiles: str, molecule: Dict[str, np.ndarray], n_heavy: int, atom_order: str, seed: int
) -> Optional[Tuple[str, Dict[str, np.ndarray]]]:
    """The stored molecule rewritten under a random SMILES, in the layout of `RaggedInternalCoords.molecule`.

    Args:
        smiles: the stored string.
        molecule: its stored arrays in sequence order (`atomic_numbers`, `parent`, `cartesian`).
        n_heavy: heavy atoms of the molecule.
        atom_order: placement order of the data (molecule_graph.ATOM_ORDERS).
        seed: string randomization seed.
    Returns:
        (new SMILES, arrays with atomic_numbers, token_positions, parent, references, internal_coords, coord_mask,
        cartesian), or None if the molecule cannot be rewritten consistently (RDKit failure, a hydrogen count the new
        string does not imply, a heavy-atom mismatch); the caller then keeps the stored string.
    Raises:
        KeyError: `molecule` has no `cartesian` (load the data with `with_cartesian=True`).
    """
    if "[H]" in smiles or any(tag in smiles for tag in UNREPRESENTABLE_STEREO):
        return None  # stereo that the rewritten string could not keep (see module docstring)
    try:
        new_smiles, output_order = random_smiles(smiles, seed)
        parsed, new_parsed = parse_molecule(smiles, "smiles"), parse_molecule(new_smiles, "smiles")
    except (ValueError, RuntimeError, KeyError):
        return None
    cartesian = np.asarray(molecule["cartesian"], dtype=np.float64)
    parent = np.asarray(molecule["parent"])
    # stored heavy row -> string atom (the identity in string order)
    placement = np.arange(n_heavy) if atom_order == "string" else string_ranks(parsed, build_atom_sequence(parsed, order=atom_order))
    if len(placement) != n_heavy or len(output_order) != n_heavy:
        return None
    heavy_xyz = np.empty((n_heavy, 3))
    heavy_xyz[placement] = cartesian[:n_heavy]
    hydrogen_rows = np.arange(n_heavy, len(parent))
    hydrogens_of = [hydrogen_rows[placement[parent[hydrogen_rows]] == atom] for atom in range(n_heavy)]  # per string atom
    numbers = np.asarray(molecule["atomic_numbers"])
    stored_numbers = np.empty(n_heavy, dtype=np.int64)
    stored_numbers[placement] = numbers[:n_heavy]
    new_counts = [len(hydrogens_of[int(atom)]) for atom in output_order]  # per heavy atom of the new string
    sequence = build_atom_sequence(new_parsed, hydrogen_counts=new_counts, order=atom_order)
    # hydrogens the new string implies, as build_atom_sequence counts them (no explicit [H]: screened above)
    implied_counts = [a.GetTotalNumHs(includeNeighbors=True) for a in new_parsed.mol.GetAtoms() if a.GetAtomicNum() > 1]
    new_placement = string_ranks(new_parsed, sequence)  # new sequence heavy row -> new string atom
    source_atom = output_order[new_placement]  # -> stored string atom
    if (sequence.n_heavy != n_heavy or sequence.n_atoms != len(parent) or list(implied_counts) != new_counts
            or not np.array_equal(sequence.atomic_numbers[:n_heavy], stored_numbers[source_atom])):
        return None
    coords = np.zeros((sequence.n_atoms, 3))
    coords[:n_heavy] = heavy_xyz[source_atom]
    order_hydrogens(sequence, coords, [list(hydrogens_of[int(atom)]) for atom in source_atom], cartesian)
    internal = cartesian_to_internal(coords, sequence.references)
    return new_smiles, {
        "atomic_numbers": sequence.atomic_numbers.astype(np.int8),
        "token_positions": sequence.token_positions.astype(np.int32),
        "parent": sequence.parent.astype(np.int32),
        "references": sequence.references.astype(np.int32),
        "internal_coords": internal.astype(np.float32),
        "coord_mask": coordinate_validity_mask(internal, coords, sequence.references),
        "cartesian": coords.astype(np.float32),
    }
