"""Exact alignment of 3D data (element symbols + Cartesian coordinates in file order)
with the atom sequence derived from a SMILES/SELFIES string.

The molecule HDF5 files store atoms in the order of the original SDF records, which is
unrelated to the order in which atoms appear in the canonical SMILES. The alignment is
done by graph isomorphism, never by distance heuristics:

  1. `connectivity_from_xyz`: bonds are perceived from the coordinates (RDKit
     DetermineConnectivity, covalent-radius based).
  2. `match_heavy_atoms`: the heavy-atom graph of the string (elements + bonds, bond
     orders / charges / radicals ignored) is matched as a substructure into the
     heavy-atom graph of the 3D data. Graph automorphisms give several candidate
     mappings; the first one whose 3D-derived stereochemistry reproduces the stereo
     tags written in the string is selected, so chiral centres and double bonds end
     up on the correct atoms.
  3. `assign_hydrogens`: every hydrogen of the 3D data is attached to its nearest heavy
     atom; hydrogens of one parent are ordered by their dihedral angle in the parent's
     Z-matrix frame (`order_hydrogens`), giving a deterministic, learnable label order.

`map_molecule` chains the three steps and returns the atom sequence together with the
coordinates permuted into sequence order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from molecule_graph import AtomSequence, ParsedMolecule, build_atom_sequence, heavy_atom_mol, string_ranks
from zmatrix import UNDEFINED_REFERENCE, angle, dihedral, distance


class AtomMappingError(ValueError):
    """Raised when the 3D data cannot be aligned with the string."""


def connectivity_from_xyz(symbols: Sequence[str], coords: np.ndarray) -> Chem.Mol:
    """Build an RDKit molecule with bonds perceived from Cartesian coordinates.

    Only connectivity is determined (single bonds everywhere); bond orders are not
    needed for the graph matching.
    """
    editable = Chem.RWMol()
    for symbol in symbols:
        editable.AddAtom(Chem.Atom(symbol))
    conformer = Chem.Conformer(len(symbols))
    for i, xyz in enumerate(coords):
        conformer.SetAtomPosition(i, [float(v) for v in xyz])
    editable.AddConformer(conformer, assignId=True)
    mol = editable.GetMol()
    rdDetermineBonds.DetermineConnectivity(mol)
    return mol


def connectivity_only_graph(mol: Chem.Mol, keep_atom: Optional[Sequence[bool]] = None) -> tuple[Chem.Mol, np.ndarray]:
    """Copy of `mol` reduced to elements and bonds (all single, no aromaticity, charges,
    radicals or stereo), optionally restricted to `keep_atom`.

    Returns:
        the reduced mol and an index map new_index -> original_index.
    """
    keep = np.ones(mol.GetNumAtoms(), dtype=bool) if keep_atom is None else np.asarray(keep_atom, dtype=bool)
    old_to_new = {old: new for new, old in enumerate(np.flatnonzero(keep))}
    editable = Chem.RWMol()
    for old in np.flatnonzero(keep):
        atom = Chem.Atom(mol.GetAtomWithIdx(int(old)).GetAtomicNum())
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if keep[a] and keep[b]:
            editable.AddBond(old_to_new[a], old_to_new[b], Chem.BondType.SINGLE)
    graph = editable.GetMol()
    graph.UpdatePropertyCache(strict=False)
    return graph, np.flatnonzero(keep)


def _stereo_signature(mol: Chem.Mol) -> str:
    """Canonical isomeric SMILES used to compare stereochemistry assignments."""
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _has_stereo_tags(mol: Chem.Mol) -> bool:
    has_chiral = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms())
    has_bond_stereo = any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds())
    return has_chiral or has_bond_stereo


def _stereo_from_coords(reference_mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    """Copy of `reference_mol` whose stereo tags are re-derived from `coords`, keeping
    tags only where the reference specifies them (so unspecified centres do not cause
    spurious mismatches)."""
    candidate = Chem.Mol(reference_mol)
    conformer = Chem.Conformer(candidate.GetNumAtoms())
    for i, xyz in enumerate(coords):
        conformer.SetAtomPosition(i, [float(v) for v in xyz])
    candidate.RemoveAllConformers()
    candidate.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(candidate, replaceExistingTags=True)
    for ref_atom, cand_atom in zip(reference_mol.GetAtoms(), candidate.GetAtoms()):
        if ref_atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            cand_atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for ref_bond, cand_bond in zip(reference_mol.GetBonds(), candidate.GetBonds()):
        if ref_bond.GetStereo() == Chem.BondStereo.STEREONONE:
            cand_bond.SetStereo(Chem.BondStereo.STEREONONE)
    return candidate


@dataclass
class HeavyAtomMatch:
    """Result of `match_heavy_atoms`.

    Attributes:
        xyz_index: (n_heavy,) index into the 3D data for every heavy atom of the string.
        stereo_consistent: True if the chosen candidate reproduces the string's stereo
            tags from the coordinates (or the string has no stereo tags).
        hydrogen_count_matches: True if every heavy atom carries exactly the number of
            hydrogens the string implies under the chosen candidate.
        n_candidates: number of automorphism candidates examined.
    """

    xyz_index: np.ndarray
    stereo_consistent: bool
    hydrogen_count_matches: bool
    n_candidates: int


def match_heavy_atoms(
    parsed: ParsedMolecule,
    xyz_symbols: Sequence[str],
    xyz_mol: Chem.Mol,
    xyz_coords: np.ndarray,
    implied_hydrogen_counts: np.ndarray,
    max_candidates: int = 512,
) -> HeavyAtomMatch:
    """Map the heavy atoms of `parsed` onto the heavy atoms of `xyz_mol` by graph
    isomorphism. Automorphisms of the element/connectivity graph (e.g. the two oxygens
    of a carboxylic acid, or the arms of a chiral centre) are disambiguated by two
    criteria, in order: the hydrogen count per heavy atom must match the string, and the
    stereochemistry derived from the coordinates must reproduce the string's tags.

    Raises:
        AtomMappingError: heavy atom counts differ or the graphs are not isomorphic.
    """
    heavy_mol = heavy_atom_mol(parsed)
    xyz_heavy = np.array([a.GetAtomicNum() > 1 for a in xyz_mol.GetAtoms()])
    if heavy_mol.GetNumAtoms() != int(xyz_heavy.sum()):
        raise AtomMappingError(
            f"Heavy atom count mismatch: string has {heavy_mol.GetNumAtoms()}, 3D data has {int(xyz_heavy.sum())}"
        )
    query, _ = connectivity_only_graph(heavy_mol)
    target, target_to_xyz = connectivity_only_graph(xyz_mol, keep_atom=xyz_heavy)
    # Note: the perceived graph may contain a few extra bonds (close contacts in strained
    # systems); substructure matching tolerates extra target bonds but not missing ones.
    matches = target.GetSubstructMatches(query, uniquify=False, useChirality=False, maxMatches=max_candidates)
    if not matches:
        raise AtomMappingError("Heavy atom graphs are not isomorphic")

    check_stereo = _has_stereo_tags(heavy_mol)
    reference_signature = _stereo_signature(heavy_mol) if check_stereo else None
    best: Optional[HeavyAtomMatch] = None
    for n_examined, match in enumerate(matches, start=1):
        xyz_index = target_to_xyz[np.asarray(match)]
        h_counts = [len(h) for h in assign_hydrogens(xyz_symbols, xyz_coords, xyz_index)]
        h_ok = bool(np.array_equal(h_counts, implied_hydrogen_counts))
        stereo_ok = True
        if check_stereo:
            stereo_ok = _stereo_signature(_stereo_from_coords(heavy_mol, xyz_coords[xyz_index])) == reference_signature
        candidate = HeavyAtomMatch(xyz_index, stereo_ok, h_ok, n_examined)
        if best is None or (h_ok, stereo_ok) > (best.hydrogen_count_matches, best.stereo_consistent):
            best = candidate
        if h_ok and stereo_ok:
            break
    return best


def assign_hydrogens(
    xyz_symbols: Sequence[str], xyz_coords: np.ndarray, heavy_xyz_index: np.ndarray
) -> List[List[int]]:
    """Attach every hydrogen of the 3D data to its nearest heavy atom.

    Returns:
        for each heavy atom (in sequence order) the list of hydrogen indices into the
        3D data (unordered).
    """
    symbols = np.asarray(xyz_symbols)
    h_indices = np.flatnonzero(symbols == "H")
    hydrogens: List[List[int]] = [[] for _ in range(len(heavy_xyz_index))]
    if len(h_indices) == 0:
        return hydrogens
    d = distance(xyz_coords[h_indices][:, None, :], xyz_coords[heavy_xyz_index][None, :, :])
    for h_idx, parent_seq_idx in zip(h_indices, d.argmin(axis=1)):
        hydrogens[int(parent_seq_idx)].append(int(h_idx))
    return hydrogens


def order_hydrogens(
    sequence: AtomSequence, coords_in_sequence_order: np.ndarray, hydrogen_xyz_index: List[List[int]], xyz_coords: np.ndarray
) -> np.ndarray:
    """Deterministically order the hydrogens of each parent and return their xyz indices
    in final sequence order.

    Hydrogens of one parent share the Z-matrix frame of the parent's first hydrogen
    (ref1 = parent, ref2, ref3), so sorting by dihedral (then angle, then distance)
    yields a canonical order: e.g. for a methyl group the three dihedrals x, x+120,
    x+240 (wrapped) are assigned to slots 1, 2, 3 in ascending order.

    Args:
        sequence: atom sequence (heavy atoms + hydrogen slots, references set).
        coords_in_sequence_order: (n, 3) array; heavy atom rows must be filled, hydrogen
            rows are filled in here as they are ordered.
        hydrogen_xyz_index: per heavy atom, unordered hydrogen indices into xyz_coords.
        xyz_coords: coordinates of the 3D data.

    Returns:
        (n_hydrogens,) xyz indices in sequence order (positions n_heavy .. n-1).
    """
    ordered: List[int] = []
    slot = sequence.n_heavy
    for parent_seq_idx, h_list in enumerate(hydrogen_xyz_index):
        if not h_list:
            continue
        ref1, ref2, ref3 = sequence.references[slot]
        h_coords = xyz_coords[h_list]
        p1 = coords_in_sequence_order[ref1]
        keys = [distance(h_coords, p1)]
        if ref2 != UNDEFINED_REFERENCE:
            keys.insert(0, angle(h_coords, p1, coords_in_sequence_order[ref2]))
        if ref3 != UNDEFINED_REFERENCE:
            keys.insert(0, dihedral(h_coords, p1, coords_in_sequence_order[ref2], coords_in_sequence_order[ref3]))
        order = np.lexsort([np.round(k, 3) for k in reversed(keys)])  # primary key = first in `keys`
        for local_idx in order:
            coords_in_sequence_order[slot] = h_coords[local_idx]
            ordered.append(h_list[local_idx])
            slot += 1
    return np.asarray(ordered, dtype=np.int64)


@dataclass
class MappedMolecule:
    """Atom sequence of a string together with its aligned 3D coordinates.

    Attributes:
        sequence: graph-derived atom sequence (hydrogen counts taken from the 3D data).
        coords: (n, 3) Cartesian coordinates in sequence order.
        xyz_index: (n,) permutation such that xyz_coords[xyz_index] == coords.
        stereo_consistent: see HeavyAtomMatch.
        hydrogen_count_matches: True if the 3D data has exactly the hydrogens the string
            implies for every heavy atom.
    """

    sequence: AtomSequence
    coords: np.ndarray
    xyz_index: np.ndarray
    stereo_consistent: bool
    hydrogen_count_matches: bool


def map_molecule(
    parsed: ParsedMolecule, xyz_symbols: Sequence[str], xyz_coords: np.ndarray, max_candidates: int = 512,
    order: str = "string",
) -> MappedMolecule:
    """Align 3D data with the atom sequence of a parsed string (see module docstring).

    Args:
        order: heavy-atom placement order of the sequence (molecule_graph.ATOM_ORDERS).
    """
    xyz_coords = np.asarray(xyz_coords, dtype=np.float64)
    if len(xyz_symbols) != len(xyz_coords):
        raise AtomMappingError("symbols/coords length mismatch")
    implied_sequence = build_atom_sequence(parsed)  # hydrogen counts implied by the string
    implied_per_parent = np.bincount(implied_sequence.parent[implied_sequence.is_hydrogen], minlength=implied_sequence.n_heavy)

    xyz_mol = connectivity_from_xyz(xyz_symbols, xyz_coords)
    heavy_match = match_heavy_atoms(parsed, xyz_symbols, xyz_mol, xyz_coords, implied_per_parent, max_candidates)
    hydrogen_xyz_index = assign_hydrogens(xyz_symbols, xyz_coords, heavy_match.xyz_index)  # heavy atoms in string order
    hydrogen_counts = [len(h) for h in hydrogen_xyz_index]  # the 3D data is the ground truth

    sequence = build_atom_sequence(parsed, hydrogen_counts=hydrogen_counts, order=order)
    placement = string_ranks(parsed, sequence)  # sequence heavy atom -> string-order heavy atom
    heavy_xyz_index = heavy_match.xyz_index[placement]
    coords = np.zeros((sequence.n_atoms, 3), dtype=np.float64)
    coords[: sequence.n_heavy] = xyz_coords[heavy_xyz_index]
    hydrogen_order = order_hydrogens(sequence, coords, [hydrogen_xyz_index[k] for k in placement], xyz_coords)
    xyz_index = np.concatenate([heavy_xyz_index, hydrogen_order]).astype(np.int64)
    return MappedMolecule(sequence, coords, xyz_index, heavy_match.stereo_consistent, heavy_match.hydrogen_count_matches)
