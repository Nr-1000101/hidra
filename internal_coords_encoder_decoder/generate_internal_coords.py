#!/usr/bin/env python
# coding: utf-8

"""
Generate internal coordinates (Z-matrix) from HDF5 molecular data.

This script handles the atom ordering mismatch between HDF5 files and RDKit:
- HDF5: Canonical order (heavy atoms first, then hydrogens)
- RDKit: SMILES traversal order (atoms in parsing order)

The script uses distance-based matching with bond graph constraints to align
HDF5 coordinates with SMILES/SELFIES atom order before generating Z-matrices.

Z-matrix format (per atom):
- Atom 0: (0, 0, 0) - origin
- Atom 1: (r01, 0, 0) - distance to atom 0
- Atom 2: (r12, a012, 0) - distance to atom 1, angle at atom 1
- Atom 3+: (r, theta, phi) - distance, angle, dihedral

Output HDF5 structure:
- smiles: SMILES strings
- selfies: SELFIES strings
- atoms: Reordered atom symbols (pipe-separated, e.g., "C|C|O|H|H")
- internal_coords: (n_molecules, max_atoms, 3) float32 - [r, theta, phi]
- references: (n_molecules, max_atoms, 3) int32 - [ref1, ref2, ref3]
- reordered_coords: (n_molecules, max_atoms, 3) float32 - Cartesian coords
- n_atoms: (n_molecules,) int32 - number of atoms per molecule

Usage:
    python generate_internal_coords.py --mol_files ../mol3d_data/mol3d_mil1.h5 \\
                                        --output_dir ../mol3d_data/internal_coords \\
                                        --mode smiles \\
                                        --max_molecules 1000

Requirements:
    - RDKit (for SMILES parsing and bond graph)
    - h5py, numpy, scipy
"""

import argparse
import os
import sys
from typing import List, Tuple, Dict, Optional
import numpy as np
import h5py
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("ERROR: RDKit is required for this script")
    print("Install with: pip install rdkit")
    sys.exit(1)


# --- Distance Matrix and Atom Matching ---

def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute pairwise distance matrix from coordinates.

    Args:
        coords: Coordinates (n_atoms, 3)

    Returns:
        Distance matrix (n_atoms, n_atoms)
    """
    n = len(coords)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def get_bond_lengths() -> Dict[Tuple[str, str], Tuple[float, float]]:
    """Get typical bond length ranges for common element pairs.

    Returns:
        Dict mapping (elem1, elem2) -> (min_dist, max_dist) in Angstroms
    """
    # Typical single bond lengths with tolerance
    bonds = {
        ('C', 'C'): (1.2, 1.6),
        ('C', 'N'): (1.2, 1.5),
        ('C', 'O'): (1.1, 1.5),
        ('C', 'S'): (1.6, 1.9),
        ('C', 'H'): (1.0, 1.2),
        ('C', 'F'): (1.2, 1.5),
        ('C', 'Cl'): (1.6, 1.9),
        ('C', 'Br'): (1.8, 2.1),
        ('C', 'I'): (2.0, 2.3),
        ('N', 'N'): (1.1, 1.5),
        ('N', 'O'): (1.1, 1.5),
        ('N', 'H'): (0.9, 1.1),
        ('N', 'S'): (1.5, 1.8),
        ('O', 'O'): (1.1, 1.6),
        ('O', 'H'): (0.9, 1.1),
        ('O', 'S'): (1.4, 1.7),
        ('S', 'S'): (1.9, 2.2),
        ('S', 'H'): (1.3, 1.5),
        ('P', 'O'): (1.4, 1.7),
        ('P', 'C'): (1.7, 2.0),
        ('P', 'N'): (1.5, 1.8),
        ('P', 'S'): (1.9, 2.2),
        ('P', 'H'): (1.3, 1.5),
    }
    # Make symmetric
    symmetric_bonds = {}
    for (a, b), v in bonds.items():
        symmetric_bonds[(a, b)] = v
        symmetric_bonds[(b, a)] = v
    return symmetric_bonds


def map_hdf5_to_rdkit_order(
    smiles: str,
    hdf5_atoms: List[str],
    hdf5_coords: np.ndarray,
    verbose: bool = False
) -> Optional[Tuple[np.ndarray, Chem.Mol]]:
    """Map HDF5 coordinates to RDKit SMILES atom ordering.

    Uses element-wise grouping and distance-based matching with bond graph
    constraints to align HDF5 atoms with RDKit's SMILES parsing order.

    HDF5 atom list is treated as ground truth. SMILES is only used for
    connectivity information. Handles cases where SMILES has explicit H
    notation (e.g., [S@@H]) but H isn't in the HDF5 coordinates.

    Args:
        smiles: SMILES string
        hdf5_atoms: List of atom symbols from HDF5 (ground truth)
        hdf5_coords: Coordinates from HDF5 (n_atoms, 3)
        verbose: Print debug info

    Returns:
        Tuple of (mapping array, RDKit mol with H) or None if mapping fails.
        mapping: Permutation where hdf5_coords[mapping] gives RDKit-ordered coords
    """
    # Parse SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        if verbose:
            print(f"  Failed to parse SMILES: {smiles}")
        return None

    # Add hydrogens
    mol_h = Chem.AddHs(mol)
    rdkit_atoms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]

    n_hdf5 = len(hdf5_atoms)
    n_rdkit = len(rdkit_atoms)

    # Handle explicit H mismatch: SMILES notation like [S@@H] adds H that
    # doesn't exist in HDF5 coordinates (HDF5 is ground truth)
    if n_hdf5 != n_rdkit:
        hdf5_h = sum(1 for a in hdf5_atoms if a == 'H')
        rdkit_h = sum(1 for a in rdkit_atoms if a == 'H')
        h_diff = rdkit_h - hdf5_h

        # Check if difference is only in H count and heavy atoms match
        hdf5_heavy = [a for a in hdf5_atoms if a != 'H']
        rdkit_heavy = [a for a in rdkit_atoms if a != 'H']

        if sorted(hdf5_heavy) == sorted(rdkit_heavy) and h_diff > 0:
            if verbose:
                print(f"  Explicit H in SMILES notation: RDKit has {h_diff} extra H")
                print(f"  Using HDF5 atom count as ground truth ({n_hdf5} atoms)")

            # Remove extra H atoms from RDKit molecule to match HDF5
            # Find H atoms that were added due to explicit H notation in SMILES
            # This includes [S@@H], [PH], [C@@H], [C@H], etc.
            atoms_to_remove = []

            # First, identify atoms that had explicit H in original SMILES
            explicit_h_parents = set()
            for atom in mol.GetAtoms():
                if atom.GetNumExplicitHs() > 0:
                    explicit_h_parents.add(atom.GetIdx())

            # Find H atoms attached to these parents
            for atom in mol_h.GetAtoms():
                if atom.GetSymbol() == 'H':
                    neighbors = atom.GetNeighbors()
                    if neighbors:
                        parent = neighbors[0]
                        # Check if parent had explicit H in original SMILES
                        if parent.GetIdx() in explicit_h_parents:
                            atoms_to_remove.append(atom.GetIdx())
                            if len(atoms_to_remove) >= h_diff:
                                break

            if len(atoms_to_remove) >= h_diff:
                # Create editable molecule and remove extra H
                edit_mol = Chem.RWMol(mol_h)
                # Remove only h_diff atoms, in reverse order to preserve indices
                for idx in sorted(atoms_to_remove[:h_diff], reverse=True):
                    edit_mol.RemoveAtom(idx)
                mol_h = edit_mol.GetMol()
                rdkit_atoms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
                n_rdkit = len(rdkit_atoms)

                if verbose:
                    print(f"  Removed {h_diff} explicit H, now {n_rdkit} atoms")

            # After explicit H removal (or if none found), check if still mismatched
            # and use last resort to remove remaining extra H
            if len(atoms_to_remove) > 0 and len(atoms_to_remove) < h_diff:
                # Partial match - remove what we identified first
                edit_mol = Chem.RWMol(mol_h)
                for idx in sorted(atoms_to_remove, reverse=True):
                    edit_mol.RemoveAtom(idx)
                mol_h = edit_mol.GetMol()
                rdkit_atoms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
                n_rdkit = len(rdkit_atoms)
                removed_so_far = len(atoms_to_remove)

                if verbose:
                    print(f"  Removed {removed_so_far} explicit H, now {n_rdkit} atoms")

                # Still need to remove more H - use last resort
                remaining_diff = n_rdkit - n_hdf5
                if remaining_diff > 0:
                    h_indices = [atom.GetIdx() for atom in mol_h.GetAtoms() if atom.GetSymbol() == 'H']
                    if len(h_indices) >= remaining_diff:
                        edit_mol = Chem.RWMol(mol_h)
                        for idx in sorted(h_indices[-remaining_diff:], reverse=True):
                            edit_mol.RemoveAtom(idx)
                        mol_h = edit_mol.GetMol()
                        rdkit_atoms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
                        n_rdkit = len(rdkit_atoms)
                        if verbose:
                            print(f"  Removed {remaining_diff} more H (last resort), now {n_rdkit} atoms")

            elif len(atoms_to_remove) == 0:
                # No explicit H found - this is likely a data inconsistency
                # Try removing arbitrary H atoms as last resort
                if verbose:
                    print(f"  No explicit H found, trying last resort: remove {h_diff} arbitrary H")

                # Find all H atoms and remove the last h_diff ones
                h_indices = [atom.GetIdx() for atom in mol_h.GetAtoms() if atom.GetSymbol() == 'H']
                if len(h_indices) >= h_diff:
                    edit_mol = Chem.RWMol(mol_h)
                    for idx in sorted(h_indices[-h_diff:], reverse=True):
                        edit_mol.RemoveAtom(idx)
                    mol_h = edit_mol.GetMol()
                    rdkit_atoms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
                    n_rdkit = len(rdkit_atoms)
                    if verbose:
                        print(f"  Removed {h_diff} H (last resort), now {n_rdkit} atoms")
                else:
                    if verbose:
                        print(f"  Could not fix atom count mismatch, skipping")
                    return None

    if n_hdf5 != n_rdkit:
        if verbose:
            print(f"  Atom count mismatch: HDF5={n_hdf5}, RDKit={n_rdkit}")
        return None

    # Group atoms by element
    hdf5_by_elem = defaultdict(list)
    rdkit_by_elem = defaultdict(list)

    for i, atom in enumerate(hdf5_atoms):
        hdf5_by_elem[atom].append(i)
    for i, atom in enumerate(rdkit_atoms):
        rdkit_by_elem[atom].append(i)

    # Check element counts match
    if set(hdf5_by_elem.keys()) != set(rdkit_by_elem.keys()):
        if verbose:
            print(f"  Element types don't match: HDF5={set(hdf5_by_elem.keys())}, RDKit={set(rdkit_by_elem.keys())}")
        return None

    for elem in hdf5_by_elem:
        if len(hdf5_by_elem[elem]) != len(rdkit_by_elem[elem]):
            if verbose:
                print(f"  Element count mismatch for {elem}: HDF5={len(hdf5_by_elem[elem])}, RDKit={len(rdkit_by_elem[elem])}")
            return None

    # Build RDKit bond graph
    bond_graph = defaultdict(set)
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_graph[i].add(j)
        bond_graph[j].add(i)

    # Compute HDF5 distance matrix
    dist_matrix = compute_distance_matrix(hdf5_coords)
    bond_lengths = get_bond_lengths()

    # Initialize mapping: rdkit_idx -> hdf5_idx
    mapping = np.full(n_rdkit, -1, dtype=np.int32)

    # For single-atom elements, direct assignment
    for elem in hdf5_by_elem:
        if len(hdf5_by_elem[elem]) == 1:
            rdkit_idx = rdkit_by_elem[elem][0]
            hdf5_idx = hdf5_by_elem[elem][0]
            mapping[rdkit_idx] = hdf5_idx

    # ITERATIVE ASSIGNMENT with bond distance constraints
    # Instead of Hungarian on all atoms of same element at once,
    # assign atoms one at a time, always picking the most constrained

    MAX_BOND_DIST = 2.5  # Maximum reasonable bond distance
    unassigned_rdkit = set(range(n_rdkit))
    unassigned_hdf5 = set(range(n_hdf5))

    # Remove already-assigned atoms (single-element groups)
    for rdkit_idx in range(n_rdkit):
        if mapping[rdkit_idx] >= 0:
            unassigned_rdkit.discard(rdkit_idx)
            unassigned_hdf5.discard(mapping[rdkit_idx])

    # Iteratively assign most-constrained atom
    max_iterations = n_rdkit * 2  # Safety limit
    iteration = 0

    while unassigned_rdkit and iteration < max_iterations:
        iteration += 1
        best_assignment = None
        best_score = float('inf')
        best_rdkit = None

        # Find the most constrained unassigned atom
        # (one with most assigned neighbors, fewest valid candidates)
        for rdkit_idx in unassigned_rdkit:
            rdkit_elem = rdkit_atoms[rdkit_idx]
            neighbors = bond_graph[rdkit_idx]

            # Count assigned neighbors
            assigned_neighbors = [(n, mapping[n]) for n in neighbors if mapping[n] >= 0]

            # Find valid HDF5 candidates (same element, not yet assigned)
            candidates = [h for h in hdf5_by_elem[rdkit_elem] if h in unassigned_hdf5]

            if not candidates:
                continue

            # Score each candidate
            for hdf5_idx in candidates:
                valid = True
                score = 0.0

                # Check bonds to assigned neighbors (HARD constraint)
                for neighbor_rdkit, neighbor_hdf5 in assigned_neighbors:
                    d = dist_matrix[hdf5_idx, neighbor_hdf5]
                    if d > MAX_BOND_DIST or d < 0.5:
                        valid = False
                        break
                    # Prefer distances close to typical bond length
                    score += (d - 1.5) ** 2

                if not valid:
                    continue

                # Bonus: prefer candidates that have potential neighbors nearby
                for neighbor_rdkit in neighbors:
                    if mapping[neighbor_rdkit] < 0:  # Unassigned neighbor
                        neighbor_elem = rdkit_atoms[neighbor_rdkit]
                        neighbor_cands = [h for h in hdf5_by_elem[neighbor_elem]
                                         if h in unassigned_hdf5 and h != hdf5_idx]
                        if neighbor_cands:
                            min_d = min(dist_matrix[hdf5_idx, c] for c in neighbor_cands)
                            if min_d <= MAX_BOND_DIST:
                                score -= 0.1  # Small bonus for having nearby candidates

                # Prefer atoms with more assigned neighbors (more constrained = more reliable)
                constraint_bonus = len(assigned_neighbors) * 10

                final_score = score - constraint_bonus

                if final_score < best_score:
                    best_score = final_score
                    best_assignment = hdf5_idx
                    best_rdkit = rdkit_idx

        if best_assignment is not None:
            mapping[best_rdkit] = best_assignment
            unassigned_rdkit.discard(best_rdkit)
            unassigned_hdf5.discard(best_assignment)
        else:
            # No valid assignment found - try fallback with Hungarian on remaining
            break

    # Fallback: if iterative didn't complete, use Hungarian on remaining atoms
    if unassigned_rdkit:
        # Group remaining by element
        remaining_by_elem = defaultdict(list)
        for rdkit_idx in unassigned_rdkit:
            remaining_by_elem[rdkit_atoms[rdkit_idx]].append(rdkit_idx)

        for elem, rdkit_indices in remaining_by_elem.items():
            hdf5_indices = [h for h in hdf5_by_elem[elem] if h in unassigned_hdf5]

            if len(rdkit_indices) != len(hdf5_indices):
                continue

            n_elem = len(rdkit_indices)
            if n_elem == 0:
                continue

            # Build cost matrix
            cost_matrix = np.zeros((n_elem, n_elem))

            for i, rdkit_idx in enumerate(rdkit_indices):
                for j, hdf5_idx in enumerate(hdf5_indices):
                    # Cost = sum of distances to assigned neighbors
                    cost = 0.0
                    for neighbor in bond_graph[rdkit_idx]:
                        if mapping[neighbor] >= 0:
                            d = dist_matrix[hdf5_idx, mapping[neighbor]]
                            if d > MAX_BOND_DIST:
                                cost += 1000  # Heavy penalty
                            else:
                                cost += d
                    cost_matrix[i, j] = cost

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for i, j in zip(row_ind, col_ind):
                mapping[rdkit_indices[i]] = hdf5_indices[j]
                unassigned_hdf5.discard(hdf5_indices[j])

    # Verify all mapped
    if -1 in mapping:
        if verbose:
            print(f"  Incomplete mapping: {np.sum(mapping == -1)} unmapped atoms")
        return None

    # Validate mapping by checking bond distances (warning only, don't reject)
    # For molecules with many equivalent atoms (aromatic rings), the Hungarian
    # algorithm may produce suboptimal mappings. We accept these but warn.
    if verbose:
        reordered_coords = hdf5_coords[mapping]
        bond_lengths = get_bond_lengths()
        bad_bonds = 0

        for bond in mol_h.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            d = np.linalg.norm(reordered_coords[i] - reordered_coords[j])

            sym_i = mol_h.GetAtomWithIdx(i).GetSymbol()
            sym_j = mol_h.GetAtomWithIdx(j).GetSymbol()
            key = (sym_i, sym_j)

            if key in bond_lengths:
                min_d, max_d = bond_lengths[key]
                if d < min_d * 0.7 or d > max_d * 1.5:
                    bad_bonds += 1
            else:
                if d < 0.5 or d > 3.0:
                    bad_bonds += 1

        if bad_bonds > 0:
            print(f"  Warning: {bad_bonds} bonds with unusual distances (mapping may be imperfect)")

    # Return mapping and mol: hdf5_coords[mapping] gives RDKit order
    return mapping, mol_h


# --- Internal Coordinates Calculation ---

def calculate_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Calculate Euclidean distance between two points."""
    return np.linalg.norm(p1 - p2)


def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculate angle p1-p2-p3 in degrees (angle at p2).

    Args:
        p1: First point
        p2: Central point (vertex)
        p3: Third point

    Returns:
        Angle in degrees (0-180)
    """
    v1 = p1 - p2
    v2 = p3 - p2

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < 1e-8 or norm2 < 1e-8:
        return 0.0

    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return np.degrees(np.arccos(cos_angle))


def calculate_dihedral(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray
) -> float:
    """Calculate dihedral angle p1-p2-p3-p4 in degrees.

    Uses the standard definition: angle between plane(p1,p2,p3) and plane(p2,p3,p4).

    Args:
        p1, p2, p3, p4: Four points defining the dihedral

    Returns:
        Dihedral angle in degrees (-180 to 180)
    """
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3

    # Normal vectors to planes
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)

    n1_norm = np.linalg.norm(n1)
    n2_norm = np.linalg.norm(n2)
    b2_norm = np.linalg.norm(b2)

    if n1_norm < 1e-8 or n2_norm < 1e-8 or b2_norm < 1e-8:
        return 0.0

    n1 = n1 / n1_norm
    n2 = n2 / n2_norm

    m1 = np.cross(n1, b2 / b2_norm)

    x = np.dot(n1, n2)
    y = np.dot(m1, n2)

    return np.degrees(np.arctan2(y, x))


def get_reference_atoms_bonded(
    atom_idx: int,
    bond_graph: Dict[int, set],
    n_atoms: int,
    coords: Optional[np.ndarray] = None,
    collinear_threshold: float = 170.0
) -> Tuple[int, int, int]:
    """Get reference atoms for Z-matrix following bond graph connectivity.

    References flow through the molecular graph where possible:
    - ref1: directly bonded to current atom (with lower index)
    - ref2: directly bonded to ref1 (with lower index, not current atom)
    - ref3: directly bonded to ref2 (with lower index, not ref1 or current atom)

    For atoms 0-2, uses fixed sequential references for consistency with
    reconstruction algorithm.

    IMPORTANT: When coords are provided, ref3 selection avoids creating
    collinear ref1-ref2-ref3 configurations. This prevents undefined dihedral
    reference planes (e.g., when ref3 is in a linear group like C#N or C#C).

    Args:
        atom_idx: Current atom index
        bond_graph: Bond connectivity {atom_idx: set of bonded neighbors}
        n_atoms: Total number of atoms
        coords: Optional coordinates array for collinearity checking
        collinear_threshold: Angle threshold (degrees) above which ref1-ref2-ref3
            is considered collinear and ref3 should be avoided

    Returns:
        Tuple of (ref1, ref2, ref3) reference atom indices
    """
    def is_collinear(r1: int, r2: int, r3: int) -> bool:
        """Check if three atoms are (nearly) collinear (angle ≈ 180° or ≈ 0°)."""
        if coords is None:
            return False
        v1 = coords[r1] - coords[r2]
        v2 = coords[r3] - coords[r2]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-8 or n2 < 1e-8:
            return True  # Degenerate case
        cos_angle = np.dot(v1, v2) / (n1 * n2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))
        # Collinear if angle is close to 180° or close to 0°
        return angle > collinear_threshold or angle < (180.0 - collinear_threshold)

    if atom_idx == 0:
        return (0, 0, 0)
    elif atom_idx == 1:
        return (0, 0, 0)
    elif atom_idx == 2:
        return (1, 0, 0)
    else:
        # For atom_idx >= 3: build chain through bond graph
        used = {atom_idx}

        # ref1: bonded atom with lower index (prefer highest = most recent)
        bonded = [i for i in bond_graph.get(atom_idx, set()) if i < atom_idx]
        if bonded:
            ref1 = max(bonded)
        else:
            ref1 = atom_idx - 1  # Fallback
        used.add(ref1)

        # ref2: bonded to ref1, not used yet, prefer highest index
        bonded1 = [i for i in bond_graph.get(ref1, set()) if i < atom_idx and i not in used]
        if bonded1:
            ref2 = max(bonded1)
        else:
            # Fallback: any placed atom not in used
            candidates = [i for i in range(atom_idx) if i not in used]
            ref2 = max(candidates) if candidates else 0
        used.add(ref2)

        # ref3: bonded to ref2, not used yet, AVOIDING COLLINEAR configurations
        bonded2 = [i for i in bond_graph.get(ref2, set()) if i < atom_idx and i not in used]

        # Filter out candidates that would create collinear ref1-ref2-ref3
        if coords is not None:
            bonded2 = [i for i in bonded2 if not is_collinear(ref1, ref2, i)]

        if bonded2:
            ref3 = max(bonded2)
        else:
            # Fallback: try ref1's other neighbors (avoiding collinear)
            other_bonded = [i for i in bond_graph.get(ref1, set())
                          if i < atom_idx and i not in used]
            if coords is not None:
                other_bonded = [i for i in other_bonded if not is_collinear(ref1, ref2, i)]

            if other_bonded:
                ref3 = max(other_bonded)
            else:
                # Last resort: any placed atom not in used (avoiding collinear)
                candidates = [i for i in range(atom_idx) if i not in used]
                if coords is not None:
                    non_collinear = [i for i in candidates if not is_collinear(ref1, ref2, i)]
                    if non_collinear:
                        candidates = non_collinear
                ref3 = max(candidates) if candidates else 0

        # Ensure refs are distinct
        if ref3 == ref1 or ref3 == ref2:
            candidates = [i for i in range(atom_idx) if i != ref1 and i != ref2]
            if coords is not None:
                non_collinear = [i for i in candidates if not is_collinear(ref1, ref2, i)]
                if non_collinear:
                    candidates = non_collinear
            ref3 = max(candidates) if candidates else 0

        return (ref1, ref2, ref3)


def coords_to_internal(
    coords: np.ndarray,
    mol: Optional[Chem.Mol] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Cartesian coordinates to internal coordinates (Z-matrix).

    Z-matrix format:
    - Atom 0: (0, 0, 0)
    - Atom 1: (r01, 0, 0)  - distance to atom 0
    - Atom 2: (r12, a012, 0) - distance to atom 1, angle 2-1-0
    - Atom i: (r, theta, phi) - distance to ref1, angle i-ref1-ref2, dihedral i-ref1-ref2-ref3

    Note: Near-linear geometries (theta ≈ 180°) have numerically unstable dihedrals.
    This is an inherent limitation of Z-matrices, not a bug.

    Args:
        coords: Cartesian coordinates (n_atoms, 3) in SMILES order
        mol: Optional RDKit Mol object for bond graph (if None, uses sequential refs)

    Returns:
        Tuple of:
        - internal_coords: (n_atoms, 3) array of [r, theta, phi]
        - references: (n_atoms, 3) array of [ref1, ref2, ref3] indices
    """
    n_atoms = len(coords)
    internal_coords = np.zeros((n_atoms, 3), dtype=np.float32)
    references = np.zeros((n_atoms, 3), dtype=np.int32)

    # Build bond graph if mol provided
    if mol is not None:
        bond_graph = defaultdict(set)
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bond_graph[i].add(j)
            bond_graph[j].add(i)
    else:
        bond_graph = {}

    for i in range(n_atoms):
        ref1, ref2, ref3 = get_reference_atoms_bonded(i, bond_graph, n_atoms, coords)
        references[i] = [ref1, ref2, ref3]

        if i == 0:
            # Origin: (0, 0, 0)
            internal_coords[i] = [0.0, 0.0, 0.0]

        elif i == 1:
            # First atom: distance to atom 0
            r = calculate_distance(coords[i], coords[ref1])
            internal_coords[i] = [r, 0.0, 0.0]

        elif i == 2:
            # Second atom: distance + angle
            r = calculate_distance(coords[i], coords[ref1])
            theta = calculate_angle(coords[i], coords[ref1], coords[ref2])
            internal_coords[i] = [r, theta, 0.0]

        else:
            # Full Z-matrix: distance + angle + dihedral
            r = calculate_distance(coords[i], coords[ref1])
            theta = calculate_angle(coords[i], coords[ref1], coords[ref2])
            phi = calculate_dihedral(coords[i], coords[ref1], coords[ref2], coords[ref3])
            internal_coords[i] = [r, theta, phi]

    return internal_coords, references


def internal_to_coords(
    internal_coords: np.ndarray,
    references: np.ndarray
) -> np.ndarray:
    """Convert internal coordinates back to Cartesian coordinates.

    This is the inverse of coords_to_internal(), used for verification.
    Uses the NeRF (Natural Extension Reference Frame) algorithm for reconstruction.

    Convention:
    - Atom 0: origin (0, 0, 0)
    - Atom 1: along positive x-axis at distance r
    - Atom 2: in xy-plane (z=0), using angle from ref1-ref2 direction
    - Atom 3+: using full r, theta, phi with dihedral defining rotation

    Args:
        internal_coords: (n_atoms, 3) array of [r, theta, phi]
        references: (n_atoms, 3) array of [ref1, ref2, ref3] indices

    Returns:
        Cartesian coordinates (n_atoms, 3)
    """
    n_atoms = len(internal_coords)
    coords = np.zeros((n_atoms, 3), dtype=np.float64)

    for i in range(n_atoms):
        r, theta, phi = internal_coords[i]
        ref1, ref2, ref3 = int(references[i, 0]), int(references[i, 1]), int(references[i, 2])

        if i == 0:
            coords[i] = [0.0, 0.0, 0.0]

        elif i == 1:
            # Place along positive x-axis
            coords[i] = coords[ref1] + np.array([r, 0.0, 0.0])

        elif i == 2:
            # Place in xy-plane using NeRF approach
            theta_rad = np.radians(theta)

            # Vector from ref1 toward ref2 (direction of the bond axis)
            v12 = coords[ref2] - coords[ref1]
            v12_len = np.linalg.norm(v12)
            if v12_len < 1e-8:
                bc = np.array([-1.0, 0.0, 0.0])  # Default: pointing back toward origin
            else:
                bc = v12 / v12_len

            # Use z-axis to create consistent perpendicular in xy-plane
            # Cross product of bc with z-axis gives perpendicular pointing in +y direction
            z_axis = np.array([0.0, 0.0, 1.0])
            perp = np.cross(bc, z_axis)
            perp_len = np.linalg.norm(perp)
            if perp_len < 1e-8:
                # bc is along z-axis, use y-axis as perpendicular
                perp = np.array([0.0, 1.0, 0.0])
            else:
                perp = perp / perp_len

            # Place atom at angle theta from the ref2 direction
            # theta = 0 means along bc (toward ref2)
            # theta = 180 means opposite to bc
            direction = np.cos(theta_rad) * bc + np.sin(theta_rad) * perp
            coords[i] = coords[ref1] + r * direction

        else:
            # Full reconstruction using dihedral (NeRF algorithm)
            theta_rad = np.radians(theta)
            phi_rad = np.radians(phi)

            p1 = coords[ref1]
            p2 = coords[ref2]
            p3 = coords[ref3]

            # Build local coordinate frame at ref1:
            # bc: unit vector from ref1 toward ref2 (bond direction)
            bc = p2 - p1
            bc_len = np.linalg.norm(bc)
            if bc_len < 1e-8:
                bc = np.array([1.0, 0.0, 0.0])
            else:
                bc = bc / bc_len

            # n: normal to plane defined by ref3-ref2-ref1
            # This defines the dihedral reference plane
            v23 = p3 - p2
            n = np.cross(bc, v23)
            n_len = np.linalg.norm(n)
            if n_len < 1e-8:
                # Collinear case: use arbitrary perpendicular
                if abs(bc[0]) < 0.9:
                    n = np.cross(bc, np.array([1.0, 0.0, 0.0]))
                else:
                    n = np.cross(bc, np.array([0.0, 1.0, 0.0]))
                n_len = np.linalg.norm(n)
            n = n / n_len

            # d: in-plane direction perpendicular to bc
            d = np.cross(n, bc)
            d_len = np.linalg.norm(d)
            if d_len > 1e-8:
                d = d / d_len

            # Place new atom using spherical-like coordinates in local frame:
            # - theta: angle from bc direction (0 = along bc, 180 = opposite)
            # - phi: dihedral rotation around bc axis
            sin_theta = np.sin(theta_rad)
            cos_theta = np.cos(theta_rad)
            sin_phi = np.sin(phi_rad)
            cos_phi = np.cos(phi_rad)

            # Direction vector in local frame, then transform to global
            direction = (cos_theta * bc +
                        sin_theta * cos_phi * d +
                        sin_theta * sin_phi * n)

            coords[i] = p1 + r * direction

    return coords


# --- Main Processing Pipeline ---

def process_molecule(
    smiles: str,
    selfies: str,
    hdf5_atoms: List[str],
    hdf5_coords: np.ndarray,
    mode: str = 'smiles',
    verbose: bool = False
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], int]]:
    """Process a single molecule to generate internal coordinates.

    Args:
        smiles: SMILES string
        selfies: SELFIES string
        hdf5_atoms: Atom symbols from HDF5
        hdf5_coords: Cartesian coordinates from HDF5 (n_atoms, 3)
        mode: 'smiles' or 'selfies'
        verbose: Print debug info

    Returns:
        Tuple of (internal_coords, references, reordered_coords, reordered_atoms, n_atoms)
        or None if processing fails
    """
    # Map HDF5 to RDKit order
    result = map_hdf5_to_rdkit_order(smiles, hdf5_atoms, hdf5_coords, verbose)

    if result is None:
        return None

    mapping, mol_h = result

    # Reorder coordinates and atoms to RDKit order
    reordered_coords = hdf5_coords[mapping]
    reordered_atoms = [hdf5_atoms[i] for i in mapping]

    # Generate internal coordinates
    internal_coords, references = coords_to_internal(reordered_coords, mol_h)

    n_atoms = len(reordered_coords)

    return internal_coords, references, reordered_coords, reordered_atoms, n_atoms


def preprocess_dataset(
    mol_files: List[str],
    output_dir: str,
    mode: str = 'smiles',
    max_molecules: Optional[int] = None,
    sample_n: Optional[int] = None,
    seed: int = 42,
    verify: bool = True,
    verbose: bool = False
):
    """Process HDF5 dataset to generate internal coordinates.

    Args:
        mol_files: List of HDF5 files with molecules
        output_dir: Directory to save output files
        mode: 'smiles' or 'selfies'
        max_molecules: Max molecules per file (process first N, for testing)
        sample_n: Random subsample size per file (None = all)
        seed: Random seed for subsampling reproducibility
        verify: Verify reconstruction accuracy
        verbose: Print debug info
    """
    os.makedirs(output_dir, exist_ok=True)

    for mol_file in mol_files:
        print(f"\n{'='*80}")
        print(f"Processing: {mol_file}")
        print(f"{'='*80}\n")

        # Output file
        base_name = os.path.basename(mol_file).replace('.h5', '')
        suffix = f"_sample{sample_n}" if sample_n else ""
        output_file = os.path.join(output_dir, f"{base_name}_internal_coords{suffix}.h5")

        with h5py.File(mol_file, 'r') as f_in, \
             h5py.File(output_file, 'w') as f_out:

            # Get dataset size
            n_total = len(f_in['smiles'])
            if max_molecules:
                n_total = min(n_total, max_molecules)

            # Build index list (all or random subsample)
            if sample_n and sample_n < n_total:
                rng = np.random.RandomState(seed)
                indices = sorted(rng.choice(n_total, size=sample_n, replace=False))
                print(f"Total molecules in file: {n_total}")
                print(f"Random subsample: {len(indices)} (seed={seed})")
            else:
                indices = list(range(n_total))
                print(f"Total molecules: {n_total}")

            # First pass: determine max atoms and valid molecules
            print("\nScanning dataset...")
            max_atoms = 0
            valid_data = []

            for i in tqdm(indices, desc="Scanning"):
                try:
                    # Read data
                    smiles = f_in['smiles'][i]
                    selfies = f_in['selfies'][i]
                    atoms_str = f_in['atoms'][i]
                    coords_flat = f_in['coords'][i]

                    # Decode bytes
                    if isinstance(smiles, bytes):
                        smiles = smiles.decode('utf-8')
                    if isinstance(selfies, bytes):
                        selfies = selfies.decode('utf-8')
                    if isinstance(atoms_str, bytes):
                        atoms_str = atoms_str.decode('utf-8')

                    # Parse atoms
                    atoms = atoms_str.split('|')
                    n_atoms = len(atoms)

                    # Reshape coords
                    coords = np.array(coords_flat, dtype=np.float32).reshape(n_atoms, 3)

                    max_atoms = max(max_atoms, n_atoms)
                    valid_data.append((i, smiles, selfies, atoms, coords))

                except Exception as e:
                    if verbose:
                        print(f"  Skip molecule {i}: {e}")
                    continue

            n_valid = len(valid_data)
            print(f"Valid molecules: {n_valid}/{len(indices)}")
            print(f"Max atoms: {max_atoms}")

            # Prepare output arrays
            internal_coords_data = np.zeros((n_valid, max_atoms, 3), dtype=np.float32)
            references_data = np.zeros((n_valid, max_atoms, 3), dtype=np.int32)
            reordered_coords_data = np.zeros((n_valid, max_atoms, 3), dtype=np.float32)
            n_atoms_data = np.zeros(n_valid, dtype=np.int32)
            smiles_list = []
            selfies_list = []
            atoms_list = []

            # Process molecules
            print(f"\nGenerating internal coordinates...")
            success_count = 0
            fail_count = 0
            rmsd_values = []

            for out_idx, (data_idx, smiles, selfies, atoms, coords) in enumerate(
                tqdm(valid_data, desc="Processing")
            ):
                result = process_molecule(
                    smiles, selfies, atoms, coords, mode, verbose
                )

                if result is not None:
                    internal_coords, references, reordered_coords, reordered_atoms, n_atoms = result

                    # Store data
                    internal_coords_data[out_idx, :n_atoms] = internal_coords
                    references_data[out_idx, :n_atoms] = references
                    reordered_coords_data[out_idx, :n_atoms] = reordered_coords
                    n_atoms_data[out_idx] = n_atoms
                    smiles_list.append(smiles)
                    selfies_list.append(selfies)
                    atoms_list.append('|'.join(reordered_atoms))

                    # Verify reconstruction using pairwise distance comparison
                    # (Z-matrix reconstruction places molecule in canonical orientation,
                    # so direct coordinate comparison would be meaningless)
                    if verify:
                        reconstructed = internal_to_coords(internal_coords, references)
                        # Compare all pairwise distances
                        max_dist_err = 0.0
                        for i in range(n_atoms):
                            for j in range(i+1, n_atoms):
                                d_orig = np.linalg.norm(reordered_coords[i] - reordered_coords[j])
                                d_recon = np.linalg.norm(reconstructed[i] - reconstructed[j])
                                max_dist_err = max(max_dist_err, abs(d_orig - d_recon))
                        rmsd_values.append(max_dist_err)

                    success_count += 1
                else:
                    # Store empty data
                    smiles_list.append(smiles)
                    selfies_list.append(selfies)
                    atoms_list.append('|'.join(atoms))
                    fail_count += 1

            # Save to HDF5
            print("\nSaving to HDF5...")
            f_out.create_dataset('smiles', data=smiles_list, dtype=h5py.string_dtype())
            f_out.create_dataset('selfies', data=selfies_list, dtype=h5py.string_dtype())
            f_out.create_dataset('atoms', data=atoms_list, dtype=h5py.string_dtype())
            f_out.create_dataset('internal_coords', data=internal_coords_data, compression='gzip')
            # Alias for dataset compatibility (H5ZMatrixDataset reads 'zmatrix')
            f_out.create_dataset('zmatrix', data=internal_coords_data, compression='gzip')
            f_out.create_dataset('references', data=references_data, compression='gzip')
            f_out.create_dataset('reordered_coords', data=reordered_coords_data, compression='gzip')
            f_out.create_dataset('n_atoms', data=n_atoms_data, compression='gzip')

            # Metadata
            f_out.attrs['mode'] = mode
            f_out.attrs['max_atoms'] = max_atoms
            f_out.attrs['n_molecules'] = n_valid
            f_out.attrs['success_count'] = success_count
            f_out.attrs['fail_count'] = fail_count
            if sample_n:
                f_out.attrs['sample_n'] = sample_n
                f_out.attrs['seed'] = seed

            # Print results
            print(f"\n{'='*80}")
            print(f"Results:")
            print(f"  Output: {output_file}")
            print(f"  Total molecules: {n_valid}")
            print(f"  Success: {success_count}")
            print(f"  Failed: {fail_count}")
            print(f"  Max atoms: {max_atoms}")

            if verify and rmsd_values:
                print(f"\nReconstruction verification (max pairwise distance error):")
                print(f"  Mean error: {np.mean(rmsd_values):.6f} Å")
                print(f"  Max error: {np.max(rmsd_values):.6f} Å")
                print(f"  Min error: {np.min(rmsd_values):.6f} Å")
                print(f"  Molecules with error > 0.01: {np.sum(np.array(rmsd_values) > 0.01)}")

            print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate internal coordinates from HDF5 molecular data"
    )

    parser.add_argument(
        '--mol_files',
        type=str,
        nargs='+',
        required=True,
        help='HDF5 files with molecules. Supports glob patterns, e.g.: '
             '../mol3d_data/mol3d_mil*.h5'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='../mol3d_data/internal_coords',
        help='Output directory for internal coordinates HDF5 files'
    )

    parser.add_argument(
        '--mode',
        type=str,
        choices=['smiles', 'selfies'],
        default='smiles',
        help='Molecule representation mode'
    )

    parser.add_argument(
        '--max_molecules',
        type=int,
        default=None,
        help='Process first N molecules per file (sequential, for testing)'
    )

    parser.add_argument(
        '--sample_n',
        type=int,
        default=None,
        help='Random subsample of N molecules per file'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for subsampling (default: 42)'
    )

    parser.add_argument(
        '--no_verify',
        action='store_true',
        help='Skip reconstruction verification'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print verbose debug info'
    )

    args = parser.parse_args()

    # Expand glob patterns in mol_files
    import glob
    expanded_files = []
    for pattern in args.mol_files:
        matches = sorted(glob.glob(pattern))
        if matches:
            expanded_files.extend(matches)
        else:
            # Not a glob — treat as literal path
            expanded_files.append(pattern)

    # Verify input files exist
    for f in expanded_files:
        if not os.path.exists(f):
            print(f"ERROR: File not found: {f}")
            sys.exit(1)

    if not expanded_files:
        print("ERROR: No input files found")
        sys.exit(1)

    print("="*80)
    print("Internal Coordinates Generation")
    print("="*80)
    print(f"Mode: {args.mode}")
    print(f"Input files ({len(expanded_files)}):")
    for f in expanded_files:
        print(f"  {f}")
    print(f"Output directory: {args.output_dir}")
    print(f"Verify reconstruction: {not args.no_verify}")
    if args.max_molecules:
        print(f"Max molecules per file: {args.max_molecules}")
    if args.sample_n:
        print(f"Random subsample: {args.sample_n} per file (seed={args.seed})")
    print("="*80)

    preprocess_dataset(
        expanded_files,
        args.output_dir,
        args.mode,
        args.max_molecules,
        sample_n=args.sample_n,
        seed=args.seed,
        verify=not args.no_verify,
        verbose=args.verbose
    )

    print("\n✓ Internal coordinates generation complete!")


if __name__ == "__main__":
    main()
