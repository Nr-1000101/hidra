#!/usr/bin/env python
# coding: utf-8

"""
Quantum chemistry input file writers for SMILES → DFT geometry initialization.

Converts HIDRA-predicted Z-matrix coordinates to ready-to-submit input files
for Gaussian and ORCA, using the same atom ordering and reference atom selection
as the preprocessing pipeline (generate_internal_coords.py).

Public API:
    get_molecule_info(smiles)           → MoleculeInfo namedtuple
    format_gaussian_gjf(...)            → str
    format_orca_inp(...)                → str
    write_gaussian_gjf(path, ...)       → None
    write_orca_inp(path, ...)           → None
"""

import os
from collections import defaultdict, namedtuple
from typing import List, Optional, Tuple

import numpy as np

try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# Import reference atom selection from preprocessing (same algorithm used in training)
from generate_internal_coords import get_reference_atoms_bonded, internal_to_coords


# --- Data container ---

MoleculeInfo = namedtuple('MoleculeInfo', [
    'atom_symbols',   # List[str]: element symbols in SMILES traversal order (with H)
    'n_atoms',        # int
    'charge',         # int: formal charge
    'multiplicity',   # int: spin multiplicity (2S+1)
    'references',     # np.ndarray (n_atoms, 3): Z-matrix reference indices
    'bond_graph',     # dict: {atom_idx: set of bonded neighbors}
])


# --- SMILES parsing ---

def get_molecule_info(smiles: str) -> MoleculeInfo:
    """Parse a SMILES string and extract all information needed for QC input.

    Uses RDKit to add explicit hydrogens, determine atom ordering (same SMILES
    traversal order as the preprocessing pipeline), compute reference atoms for
    the Z-matrix, and infer charge and multiplicity.

    Args:
        smiles: SMILES string (standard or canonical)

    Returns:
        MoleculeInfo with atom_symbols, n_atoms, charge, multiplicity,
        references, and bond_graph.

    Raises:
        ValueError: If SMILES cannot be parsed by RDKit.
        ImportError: If RDKit is not installed.
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for QC input generation. Install with: pip install rdkit")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    mol_h = Chem.AddHs(mol)

    # Atom symbols in RDKit (SMILES traversal) order
    atom_symbols = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
    n_atoms = len(atom_symbols)

    # Formal charge
    charge = Chem.GetFormalCharge(mol_h)

    # Spin multiplicity: 2S+1 where S = n_radicals/2
    # For standard closed-shell organics this is always 1
    n_radicals = sum(atom.GetNumRadicalElectrons() for atom in mol_h.GetAtoms())
    multiplicity = n_radicals + 1  # 2*(n_radicals/2) + 1

    # Bond graph
    bond_graph = defaultdict(set)
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_graph[i].add(j)
        bond_graph[j].add(i)

    # Reference atoms (same algorithm as generate_internal_coords.py)
    references = np.zeros((n_atoms, 3), dtype=np.int32)
    for i in range(n_atoms):
        ref1, ref2, ref3 = get_reference_atoms_bonded(i, bond_graph, n_atoms)
        references[i] = [ref1, ref2, ref3]

    return MoleculeInfo(
        atom_symbols=atom_symbols,
        n_atoms=n_atoms,
        charge=charge,
        multiplicity=multiplicity,
        references=references,
        bond_graph=dict(bond_graph),
    )


def zmatrix_to_cartesian(
    zmatrix: np.ndarray,
    references: np.ndarray,
    n_atoms: int
) -> np.ndarray:
    """Convert Z-matrix internal coordinates to Cartesian using NeRF.

    Args:
        zmatrix: (n_atoms, 3) array of [r (Å), theta (deg), phi (deg)]
        references: (n_atoms, 3) array of reference atom indices
        n_atoms: Number of valid atoms (may be less than zmatrix.shape[0])

    Returns:
        Cartesian coordinates (n_atoms, 3) in Angstroms
    """
    return internal_to_coords(zmatrix[:n_atoms], references[:n_atoms])


# --- Gaussian writer ---

def format_gaussian_gjf(
    mol_info: MoleculeInfo,
    zmatrix: np.ndarray,
    method: str = 'B3LYP',
    basis: str = '6-31G(d)',
    job_type: str = 'Opt',
    extra_keywords: str = '',
    title: str = 'HIDRA geometry initialization',
    n_procs: int = 8,
    mem_gb: int = 8,
    checkpoint: Optional[str] = None,
) -> str:
    """Format a Gaussian .gjf input file using Z-matrix coordinates.

    The Z-matrix is written directly in Gaussian's native format, which is the
    native output of the HIDRA decoder. No coordinate conversion is needed.

    Atom ordering follows SMILES traversal order (same as HIDRA training data).
    Reference atom indices are 1-based (Gaussian convention).

    Args:
        mol_info: MoleculeInfo from get_molecule_info()
        zmatrix: (n_atoms, 3) predicted Z-matrix [r, theta, phi]
        method: DFT functional (default B3LYP)
        basis: Basis set (default 6-31G(d))
        job_type: Gaussian job keyword (Opt, SP, Freq, etc.)
        extra_keywords: Additional route section keywords (e.g. 'EmpiricalDispersion=GD3BJ')
        title: Comment line in the input file
        n_procs: Number of CPU cores
        mem_gb: Memory in GB
        checkpoint: Optional .chk file path (None = auto-named from title)

    Returns:
        Complete Gaussian .gjf file as a string
    """
    atoms = mol_info.atom_symbols
    refs = mol_info.references
    n = mol_info.n_atoms

    import re
    chk_name = checkpoint if checkpoint else re.sub(r'[^\w\-.]', '_', title) + '.chk'
    route = f'#p {method}/{basis} {job_type}'
    if extra_keywords:
        route += f' {extra_keywords}'

    lines = []

    # Link0 section
    lines.append(f'%chk={chk_name}')
    lines.append(f'%mem={mem_gb}GB')
    lines.append(f'%nprocshared={n_procs}')
    lines.append(route)
    lines.append('')
    lines.append(title)
    lines.append('')
    lines.append(f'{mol_info.charge} {mol_info.multiplicity}')

    # Z-matrix body
    # Atom 0: just the element symbol
    lines.append(atoms[0])

    if n > 1:
        # Atom 1: element  ref1  r
        r1 = float(zmatrix[1, 0])
        lines.append(f'{atoms[1]}  {refs[1, 0] + 1}  {r1:.6f}')

    if n > 2:
        # Atom 2: element  ref1  r  ref2  theta
        r2 = float(zmatrix[2, 0])
        t2 = float(zmatrix[2, 1])
        lines.append(f'{atoms[2]}  {refs[2, 0] + 1}  {r2:.6f}  {refs[2, 1] + 1}  {t2:.4f}')

    for i in range(3, n):
        # Atom i: element  ref1  r  ref2  theta  ref3  phi
        r = float(zmatrix[i, 0])
        t = float(zmatrix[i, 1])
        p = float(zmatrix[i, 2])
        lines.append(
            f'{atoms[i]}  {refs[i, 0] + 1}  {r:.6f}'
            f'  {refs[i, 1] + 1}  {t:.4f}'
            f'  {refs[i, 2] + 1}  {p:.4f}'
        )

    lines.append('')
    lines.append('')  # Gaussian requires trailing blank lines

    return '\n'.join(lines)


# --- ORCA writer ---

def format_orca_inp(
    mol_info: MoleculeInfo,
    zmatrix: np.ndarray,
    method: str = 'B3LYP',
    basis: str = '6-31G*',
    job_type: str = 'Opt',
    extra_keywords: str = '',
    n_procs: int = 8,
    mem_per_core_mb: int = 1000,
) -> str:
    """Format an ORCA .inp input file using Cartesian coordinates.

    Converts the predicted Z-matrix to Cartesian coordinates via NeRF before
    writing, since ORCA's native format uses Cartesian xyz.

    Args:
        mol_info: MoleculeInfo from get_molecule_info()
        zmatrix: (n_atoms, 3) predicted Z-matrix [r, theta, phi]
        method: DFT functional (default B3LYP)
        basis: Basis set (default 6-31G* — ORCA notation)
        job_type: ORCA job keyword (Opt, SP, Freq, etc.)
        extra_keywords: Additional simple keywords (e.g. 'D3BJ TightSCF')
        n_procs: Number of CPU cores
        mem_per_core_mb: Memory per core in MB

    Returns:
        Complete ORCA .inp file as a string
    """
    n = mol_info.n_atoms

    # Convert Z-matrix → Cartesian
    cart = zmatrix_to_cartesian(zmatrix, mol_info.references, n)

    keywords = f'! {method} {basis} {job_type}'
    if extra_keywords:
        keywords += f' {extra_keywords}'

    lines = []
    lines.append(keywords)
    lines.append('')
    lines.append(f'%pal nprocs {n_procs} end')
    lines.append(f'%maxcore {mem_per_core_mb}')
    lines.append('')
    lines.append(f'* xyz {mol_info.charge} {mol_info.multiplicity}')

    for i in range(n):
        x, y, z = cart[i]
        lines.append(f'{mol_info.atom_symbols[i]:<4s}  {x:12.6f}  {y:12.6f}  {z:12.6f}')

    lines.append('*')
    lines.append('')

    return '\n'.join(lines)


# --- File writers ---

def write_gaussian_gjf(
    path: str,
    mol_info: MoleculeInfo,
    zmatrix: np.ndarray,
    **kwargs
) -> None:
    """Write a Gaussian .gjf file to disk.

    Args:
        path: Output file path (should end with .gjf or .com)
        mol_info: MoleculeInfo from get_molecule_info()
        zmatrix: (n_atoms, 3) predicted Z-matrix
        **kwargs: Forwarded to format_gaussian_gjf()
    """
    content = format_gaussian_gjf(mol_info, zmatrix, **kwargs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write(content)


def write_orca_inp(
    path: str,
    mol_info: MoleculeInfo,
    zmatrix: np.ndarray,
    **kwargs
) -> None:
    """Write an ORCA .inp file to disk.

    Args:
        path: Output file path (should end with .inp)
        mol_info: MoleculeInfo from get_molecule_info()
        zmatrix: (n_atoms, 3) predicted Z-matrix
        **kwargs: Forwarded to format_orca_inp()
    """
    content = format_orca_inp(mol_info, zmatrix, **kwargs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write(content)
