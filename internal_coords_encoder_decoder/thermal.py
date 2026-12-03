"""Classical harmonic thermal noise at a temperature in kelvin for decoded geometries.

The decoder predicts minimum-like structures. `inference.py --temperature_k T` adds the motion of a classical
harmonic molecule at T around each decoded structure (bond flexibility; DESIGN.md §Thermal noise):

    bond graph --OpenFF Sage 2.3.0 bonded terms (SMIRKS matched with RDKit; UFF fallback)--> stiffness k per term
    k, geometry --H = J^T diag(k) J--> stiffness Hessian (kcal/mol/A^2, positive semi-definite)
    H --kT H^+ (rigid-body motions excluded)--> Cartesian covariance --B C B^T--> Z-matrix covariance
    --Gaussian draw--> r, theta, phi + noise --zmatrix.internal_to_cartesian--> perturbed geometry

Choices (round 13):
- Classical: the configurational distribution exp(-V/kT) does not depend on atomic masses (masses enter only
  through quantum zero-point motion); T = 0 K returns the input unchanged.
- Constants are reused, not computed: the bonded parameters of the OpenFF Sage 2.3.0 force field
  (forcefields/openff_unconstrained-2.3.0.offxml, CC-BY 4.0, The Open Force Field Initiative), assigned by its
  SMIRKS patterns, last match wins, MDL aromaticity. Bonds and angles Sage does not type use UFF (RDKit).
- Gauss-Newton Hessian: every term adds k * grad(q) grad(q)^T at the decoded geometry and nothing for q - q0, so
  the Hessian stays positive semi-definite where the model's bond lengths and angles differ from Sage's reference
  values. Torsion curvature is taken at the actual dihedral and clipped at 0.
- Sage torsions were fitted together with 1-4 non-bonded terms that need partial charges; only the bonded terms
  are used here and the per-kind multipliers CALIBRATION, fitted against the DFT Hessians of Hessian QM9
  (`thermal_calibration.py`, research repository, not included), absorb the difference.
- Noise is drawn in Z-matrix coordinates and rebuilt, so a rotation about a bond stays a rotation; correlated
  entries (the hydrogens of a methyl about the same bond) move together through the covariance.
- Harmonic: meant for small amplitudes (300 K: ~0.03 A, ~3-4 deg, ~5-7 deg). Directions stiffer than nothing but
  softer than MIN_STIFFNESS get no noise, and every dihedral's standard deviation is capped at
  MAX_DIHEDRAL_STD_DEG: crossing torsion barriers (another conformer) is the model's job (--decoding sample).
"""

from __future__ import annotations

import functools
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import ChemicalForceFields

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zmatrix import coordinate_validity_mask, dihedral, internal_to_cartesian  # noqa: E402

BOLTZMANN_KCAL_PER_MOL_K = 0.0019872043
KCAL_PER_MOL_IN_EV = 0.0433641043
SAGE_OFFXML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forcefields", "openff_unconstrained-2.3.0.offxml")
TERM_KINDS = ("bond", "angle", "proper", "improper")
# Stiffness multipliers per term kind, fitted with `thermal_calibration.py --fit` (research repository, not included) on 1 000
# train-split Hessian QM9 vacuum molecules at 300 K (2026-10-16; test-split report in DESIGN.md §12).
CALIBRATION: Dict[str, float] = {"bond": 1.2224, "angle": 1.3269, "proper": 4.2799, "improper": 0.8779}
MIN_STIFFNESS = 0.05  # kcal/mol/A^2; softer Cartesian modes get no noise (300 K: sqrt(kT / 0.05) ~ 3.5 A)
MAX_DIHEDRAL_STD_DEG = 30.0  # beyond this a harmonic well is no description of a torsion
_LINEAR_SIN = 1e-3  # |sin(angle)| below which an angle term is treated as linear (no defined gradient)
_DEGENERATE = 1e-10

# expected dimensions of the Sage attributes: unit name -> exponent ("kilocalorie_per_mole" = kilocalorie / mole)
_DIMENSIONS = {
    "length": {"angstrom": 1},
    "bond_k": {"kilocalorie": 1, "mole": -1, "angstrom": -2},
    "angle": {"degree": 1},
    "angle_k": {"kilocalorie": 1, "mole": -1, "radian": -2},
    "phase": {"degree": 1},
    "torsion_k": {"kilocalorie": 1, "mole": -1},
}


def parse_quantity(text: str, dimension: str) -> float:
    """Value of a SMIRNOFF quantity such as '457.9 * kilocalorie_per_mole ** 1 * angstrom ** -2'.

    Args:
        text: the attribute string.
        dimension: key of _DIMENSIONS the unit must match (units are checked, never converted).
    Returns:
        the number in the stored unit (A, degree, kcal/mol, kcal/mol/A^2, kcal/mol/rad^2).
    Raises:
        ValueError: unparsable text or a unit other than the expected one.
    """
    parts = [p.strip() for p in text.split(" * ")]
    try:
        value = float(parts[0])
    except ValueError as exc:
        raise ValueError(f"cannot parse quantity {text!r}") from exc
    units: Dict[str, int] = {}
    for factor in parts[1:]:
        name, _, exponent = factor.partition(" ** ")
        exponent_value = int(exponent) if exponent else 1
        for base, sign in ((("kilocalorie", 1), ("mole", -1)) if name == "kilocalorie_per_mole" else ((name, 1),)):
            units[base] = units.get(base, 0) + sign * exponent_value
    units = {k: v for k, v in units.items() if v}
    if units != _DIMENSIONS[dimension]:
        raise ValueError(f"unexpected unit in {text!r} for {dimension}: {units}")
    return value


@functools.lru_cache(maxsize=4)
def load_sage(path: str = SAGE_OFFXML) -> Dict[str, List[Tuple[Chem.Mol, Dict[str, str]]]]:
    """Bonded parameters of a SMIRNOFF force field file, in file order (later entries win).

    Returns:
        {"Bond" | "Angle" | "Proper" | "Improper": [(compiled SMIRKS query, attributes), ...]}.
    Raises:
        ValueError: a section is missing, the aromaticity model is not MDL, or a SMIRKS does not compile.
    """
    root = ET.parse(path).getroot()
    if root.get("aromaticity_model") != "OEAroModel_MDL":
        raise ValueError(f"{path}: aromaticity model {root.get('aromaticity_model')!r}, expected OEAroModel_MDL")
    parameters = {}
    for section, child in (("Bonds", "Bond"), ("Angles", "Angle"), ("ProperTorsions", "Proper"),
                           ("ImproperTorsions", "Improper")):
        node = root.find(section)
        if node is None:
            raise ValueError(f"{path}: no <{section}> section")
        entries = []
        for element in node.findall(child):
            query = Chem.MolFromSmarts(element.get("smirks"))
            if query is None:
                raise ValueError(f"{path}: cannot compile SMIRKS {element.get('smirks')!r}")
            entries.append((query, dict(element.attrib)))
        parameters[child] = entries
    return parameters


@dataclass(frozen=True)
class BondedTerms:
    """Bonded stiffness terms of one molecule (atom indices of the typed molecule).

    Attributes:
        bonds: (m, 2) atom pairs; bond_k (m,) kcal/mol/A^2 (E = k/2 dr^2).
        angles: (m, 3) with the vertex in the middle; angle_k (m,) kcal/mol/rad^2 (E = k/2 dtheta^2).
        dihedrals: (m, 4) torsion atom quadruples; dihedral_is_improper (m,) bool. Impropers are stored as their
            three trefoil torsions (outer, centre, outer, outer), each with k / idivf (3 by default).
        component_dihedral, component_k, component_periodicity, component_phase: one row per Fourier component
            k (1 + cos(n phi - phase)) of a dihedral (index into `dihedrals`); k in kcal/mol, phase in radians.
        n_fallback_bonds, n_fallback_angles: terms typed by UFF because Sage had no match.
        n_untyped_torsions: proper torsions of the graph without a Sage parameter (no term).
    """

    bonds: np.ndarray
    bond_k: np.ndarray
    angles: np.ndarray
    angle_k: np.ndarray
    dihedrals: np.ndarray
    dihedral_is_improper: np.ndarray
    component_dihedral: np.ndarray
    component_k: np.ndarray
    component_periodicity: np.ndarray
    component_phase: np.ndarray
    n_fallback_bonds: int
    n_fallback_angles: int
    n_untyped_torsions: int


def typing_molecule(mol: Chem.Mol) -> Chem.Mol:
    """Copy of `mol` ready for SMIRKS typing: no implicit hydrogens (radicals stay radicals), sanitised, MDL
    aromaticity (Sage's model; RDKit's default would also call furan-like five-membered rings aromatic).

    Raises:
        ValueError: sanitisation or kekulisation fails.
    """
    typed = Chem.RWMol(mol)
    for atom in typed.GetAtoms():
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
    typed = typed.GetMol()
    try:
        Chem.SanitizeMol(typed)
        Chem.Kekulize(typed, clearAromaticFlags=True)
        Chem.SetAromaticity(typed, Chem.AromaticityModel.AROMATICITY_MDL)
    except Exception as exc:  # noqa: BLE001 - RDKit raises several types here
        raise ValueError(f"cannot type molecule for the force field: {exc}") from exc
    return typed


def _match_parameters(typed: Chem.Mol, entries, canonical) -> Dict[tuple, Dict[str, str]]:
    """SMIRNOFF assignment: every match of every pattern, later patterns overwrite earlier ones."""
    assigned = {}
    for query, attributes in entries:
        tagged = sorted((a.GetAtomMapNum(), a.GetIdx()) for a in query.GetAtoms() if a.GetAtomMapNum())
        for match in typed.GetSubstructMatches(query, uniquify=False, useChirality=False, maxMatches=1_000_000):
            assigned[canonical(tuple(match[i] for _, i in tagged))] = attributes
    return assigned


def _chain_key(atoms: tuple) -> tuple:
    return min(atoms, atoms[::-1])


def _improper_key(atoms: tuple) -> tuple:
    """SMIRKS order (outer, centre, outer, outer) -> (centre, sorted outer atoms)."""
    return (atoms[1],) + tuple(sorted((atoms[0], atoms[2], atoms[3])))


def graph_angles(mol: Chem.Mol) -> List[tuple]:
    """Every bonded triple (a, vertex, c), a < c."""
    out = []
    for atom in mol.GetAtoms():
        neighbours = sorted(n.GetIdx() for n in atom.GetNeighbors())
        out += [(a, atom.GetIdx(), c) for i, a in enumerate(neighbours) for c in neighbours[i + 1:]]
    return out


def graph_torsions(mol: Chem.Mol) -> List[tuple]:
    """Every bonded path a-b-c-d with distinct atoms, in canonical direction (one entry per path)."""
    out = set()
    for bond in mol.GetBonds():
        b, c = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for a in (n.GetIdx() for n in mol.GetAtomWithIdx(b).GetNeighbors()):
            for d in (n.GetIdx() for n in mol.GetAtomWithIdx(c).GetNeighbors()):
                if a != c and d != b and a != d:
                    out.add(_chain_key((a, b, c, d)))
    return sorted(out)


def _fourier_components(attributes: Dict[str, str], default_idivf: Optional[float]) -> List[Tuple[float, int, float]]:
    """(k / idivf kcal/mol, periodicity, phase rad) of one torsion parameter."""
    components, n = [], 1
    while f"k{n}" in attributes:
        idivf = attributes.get(f"idivf{n}")
        if idivf is None and default_idivf is None:
            raise ValueError(f"torsion parameter {attributes.get('id')} has no idivf{n}")
        divisor = float(idivf) if idivf is not None else default_idivf
        components.append((parse_quantity(attributes[f"k{n}"], "torsion_k") / divisor,
                           int(attributes[f"periodicity{n}"]),
                           math.radians(parse_quantity(attributes[f"phase{n}"], "phase"))))
        n += 1
    return components


def assign_terms(mol: Chem.Mol, offxml: str = SAGE_OFFXML) -> BondedTerms:
    """Bonded stiffness terms of a molecule with explicit hydrogens (Sage, UFF fallback for bonds and angles).

    Args:
        mol: RDKit molecule, all hydrogens as atoms, bond orders and formal charges set (e.g.
            inference.PredictedGeometry.to_rdkit_mol()); atom indices of the result are those of `mol`.
        offxml: SMIRNOFF file.
    Returns:
        BondedTerms.
    Raises:
        ValueError: the molecule cannot be typed, or a bond or angle has neither a Sage nor a UFF parameter.
    """
    typed = typing_molecule(mol)
    parameters = load_sage(offxml)
    bonds_found = _match_parameters(typed, parameters["Bond"], lambda t: tuple(sorted(t)))
    angles_found = _match_parameters(typed, parameters["Angle"], _chain_key)
    propers_found = _match_parameters(typed, parameters["Proper"], _chain_key)
    impropers_found = _match_parameters(typed, parameters["Improper"], _improper_key)

    uff_ready = None

    def uff_available() -> bool:
        nonlocal uff_ready
        if uff_ready is None:
            uff_ready = bool(ChemicalForceFields.UFFHasAllMoleculeParams(typed))
        return uff_ready

    bonds, bond_k, n_fallback_bonds = [], [], 0
    for bond in typed.GetBonds():
        pair = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        if pair in bonds_found:
            k = parse_quantity(bonds_found[pair]["k"], "bond_k")
        elif uff_available():
            k, _ = ChemicalForceFields.GetUFFBondStretchParams(typed, *pair)  # kcal/mol/A^2, E = k/2 dr^2
            n_fallback_bonds += 1
        else:
            raise ValueError(f"no force-field parameter for bond {pair}")
        bonds.append(pair)
        bond_k.append(k)

    angles, angle_k, n_fallback_angles = [], [], 0
    for triple in graph_angles(typed):
        key = _chain_key(triple)
        if key in angles_found:
            k = parse_quantity(angles_found[key]["k"], "angle_k")
        elif uff_available():
            k, _ = ChemicalForceFields.GetUFFAngleBendParams(typed, *triple)  # kcal/mol/rad^2
            n_fallback_angles += 1
        else:
            raise ValueError(f"no force-field parameter for angle {triple}")
        angles.append(triple)
        angle_k.append(k)

    dihedrals, improper, components = [], [], []
    torsions = graph_torsions(typed)
    for quad in torsions:
        if quad in propers_found:
            for k, n, phase in _fourier_components(propers_found[quad], None):
                components.append((len(dihedrals), k, n, phase))
            dihedrals.append(quad)
            improper.append(False)
    n_untyped = len(torsions) - sum(q in propers_found for q in torsions)
    for (centre, a, b, c), attributes in sorted(impropers_found.items()):
        fourier = _fourier_components(attributes, 3.0)  # SMIRNOFF "auto": spread over the three trefoil terms
        for outer in ((a, b, c), (b, c, a), (c, a, b)):
            for k, n, phase in fourier:
                components.append((len(dihedrals), k, n, phase))
            dihedrals.append((outer[0], centre, outer[1], outer[2]))
            improper.append(True)

    def index_array(rows, width):
        return np.asarray(rows, dtype=np.int64).reshape(-1, width)

    comp = np.asarray(components, dtype=np.float64).reshape(-1, 4)
    return BondedTerms(
        bonds=index_array(bonds, 2), bond_k=np.asarray(bond_k, dtype=np.float64),
        angles=index_array(angles, 3), angle_k=np.asarray(angle_k, dtype=np.float64),
        dihedrals=index_array(dihedrals, 4), dihedral_is_improper=np.asarray(improper, dtype=bool),
        component_dihedral=comp[:, 0].astype(np.int64), component_k=comp[:, 1],
        component_periodicity=comp[:, 2].astype(np.int64), component_phase=comp[:, 3],
        n_fallback_bonds=n_fallback_bonds, n_fallback_angles=n_fallback_angles, n_untyped_torsions=n_untyped,
    )


# --- internal-coordinate derivatives (Wilson B rows) ---

def bond_derivatives(coords: np.ndarray, pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lengths (m,) in A and their gradients (m, 2, 3) with respect to the two atoms."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    delta = coords[pairs[:, 0]] - coords[pairs[:, 1]]
    length = np.linalg.norm(delta, axis=-1)
    unit = delta / np.maximum(length, _DEGENERATE)[:, None]
    return length, np.stack([unit, -unit], axis=1)


def angle_derivatives(coords: np.ndarray, triples: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Angles (m,) in radians (vertex in the middle) and gradients (m, 3, 3); linear angles get zero gradients."""
    triples = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
    u = coords[triples[:, 0]] - coords[triples[:, 1]]
    v = coords[triples[:, 2]] - coords[triples[:, 1]]
    lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    eu, ev = u / np.maximum(lu, _DEGENERATE)[:, None], v / np.maximum(lv, _DEGENERATE)[:, None]
    cos = np.clip(np.sum(eu * ev, axis=-1), -1.0, 1.0)
    sin = np.sqrt(1.0 - cos ** 2)
    linear = sin < _LINEAR_SIN
    safe = np.where(linear, 1.0, sin)
    grad_a = (cos[:, None] * eu - ev) / (lu * safe)[:, None]
    grad_c = (cos[:, None] * ev - eu) / (lv * safe)[:, None]
    grads = np.stack([grad_a, -(grad_a + grad_c), grad_c], axis=1)
    grads[linear] = 0.0
    return np.arccos(cos), grads


def dihedral_derivatives(coords: np.ndarray, quads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dihedrals (m,) in radians (zmatrix.dihedral convention) and gradients (m, 4, 3) (Blondel & Karplus 1996);
    a dihedral with a collinear end (undefined) gets zero gradients."""
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    p1, p2, p3, p4 = (coords[quads[:, k]] for k in range(4))
    f, g, h = p1 - p2, p2 - p3, p4 - p3
    a, b = np.cross(f, g), np.cross(h, g)
    a2, b2 = np.sum(a * a, axis=-1), np.sum(b * b, axis=-1)
    lg = np.linalg.norm(g, axis=-1)
    degenerate = (a2 < _DEGENERATE) | (b2 < _DEGENERATE) | (lg < _DEGENERATE)
    a2s, b2s, lgs = np.where(degenerate, 1.0, a2), np.where(degenerate, 1.0, b2), np.where(degenerate, 1.0, lg)
    fg, hg = np.sum(f * g, axis=-1), np.sum(h * g, axis=-1)
    ta, tb = a / a2s[:, None], b / b2s[:, None]
    grad1 = -lgs[:, None] * ta
    grad4 = lgs[:, None] * tb
    grad2 = lgs[:, None] * ta + (fg / lgs)[:, None] * ta - (hg / lgs)[:, None] * tb
    grad3 = (hg / lgs)[:, None] * tb - (fg / lgs)[:, None] * ta - lgs[:, None] * tb
    grads = -np.stack([grad1, grad2, grad3, grad4], axis=1)  # Blondel & Karplus use the opposite sign convention
    grads[degenerate] = 0.0
    return np.radians(dihedral(p1, p2, p3, p4)), grads


def _jacobian(n_atoms: int, atoms: np.ndarray, grads: np.ndarray) -> np.ndarray:
    """Dense (m, 3n) Jacobian from per-term atom indices (m, s) and gradients (m, s, 3)."""
    jac = np.zeros((len(atoms), 3 * n_atoms))
    rows = np.arange(len(atoms))[:, None]
    for slot in range(atoms.shape[1]):
        np.add.at(jac, (rows, 3 * atoms[:, slot, None] + np.arange(3)), grads[:, slot])
    return jac


def kind_hessians(coords: np.ndarray, terms: BondedTerms) -> Dict[str, np.ndarray]:
    """Gauss-Newton stiffness Hessian (3n, 3n) in kcal/mol/A^2 of each term kind at `coords`."""
    n = len(coords)
    out = {}
    _, grads = bond_derivatives(coords, terms.bonds)
    jac = _jacobian(n, terms.bonds, grads)
    out["bond"] = jac.T @ (terms.bond_k[:, None] * jac)
    _, grads = angle_derivatives(coords, terms.angles)
    jac = _jacobian(n, terms.angles, grads)
    out["angle"] = jac.T @ (terms.angle_k[:, None] * jac)
    phi, grads = dihedral_derivatives(coords, terms.dihedrals)
    curvature = np.zeros(len(terms.dihedrals))  # d2E/dphi2 = -sum k n^2 cos(n phi - phase), clipped at 0
    np.add.at(curvature, terms.component_dihedral, -terms.component_k * terms.component_periodicity ** 2
              * np.cos(terms.component_periodicity * phi[terms.component_dihedral] - terms.component_phase))
    curvature = np.maximum(curvature, 0.0)
    jac = _jacobian(n, terms.dihedrals, grads)
    for kind, selected in (("proper", ~terms.dihedral_is_improper), ("improper", terms.dihedral_is_improper)):
        part = jac[selected]
        out[kind] = part.T @ (curvature[selected][:, None] * part)
    return out


def stiffness_hessian(coords: np.ndarray, terms: BondedTerms, multipliers: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Calibrated stiffness Hessian (3n, 3n) in kcal/mol/A^2: sum over kinds of multiplier * kind Hessian."""
    multipliers = CALIBRATION if multipliers is None else multipliers
    parts = kind_hessians(coords, terms)
    return sum(multipliers[kind] * parts[kind] for kind in TERM_KINDS)


def rigid_body_basis(coords: np.ndarray) -> np.ndarray:
    """Orthonormal (3n, r) basis of rigid translations and rotations (r = 6, 5 for linear, 3 for one atom)."""
    n = len(coords)
    centred = coords - coords.mean(axis=0)
    vectors = []
    for axis in range(3):
        translation = np.zeros((n, 3))
        translation[:, axis] = 1.0
        vectors += [translation.ravel(), np.cross(np.eye(3)[axis], centred).ravel()]
    u, s, _ = np.linalg.svd(np.array(vectors).T, full_matrices=False)
    return u[:, s > 1e-8 * max(s.max(), 1.0)]


def cartesian_covariance(hessian: np.ndarray, coords: np.ndarray, temperature_k: float) -> Tuple[np.ndarray, int]:
    """Classical harmonic covariance kT H^+ (A^2) without rigid-body motion.

    Args:
        hessian: (3n, 3n) in kcal/mol/A^2.
        coords: (n, 3) A, for the rigid-body directions.
        temperature_k: >= 0.
    Returns:
        (covariance (3n, 3n), number of internal directions softer than MIN_STIFFNESS, left without noise).
    """
    if temperature_k < 0:
        raise ValueError(f"temperature_k must be >= 0, got {temperature_k}")
    rigid = rigid_body_basis(coords)
    projector = np.eye(len(hessian)) - rigid @ rigid.T
    eigenvalues, eigenvectors = np.linalg.eigh(projector @ (0.5 * (hessian + hessian.T)) @ projector)
    stiff = eigenvalues > MIN_STIFFNESS  # the rigid-body directions are exact zeros of the projected matrix
    kt = BOLTZMANN_KCAL_PER_MOL_K * temperature_k
    covariance = (eigenvectors[:, stiff] * (kt / eigenvalues[stiff])) @ eigenvectors[:, stiff].T
    return covariance, int(len(hessian) - rigid.shape[1] - stiff.sum())


def zmatrix_jacobian(coords: np.ndarray, references: np.ndarray, coord_mask: np.ndarray) -> np.ndarray:
    """d(Z-matrix entry)/d(Cartesian) (m, 3n) for the defined entries (row-major over coord_mask; r in A,
    theta and phi in degrees, as `zmatrix.cartesian_to_internal`)."""
    n = len(coords)
    blocks = np.zeros((n, 3, 3 * n))
    index = np.arange(n)
    for column, (function, width) in enumerate(((bond_derivatives, 2), (angle_derivatives, 3),
                                                (dihedral_derivatives, 4))):
        rows = index[coord_mask[:, column]]
        if not len(rows):
            continue
        atoms = np.concatenate([rows[:, None], references[rows, : width - 1]], axis=1)
        _, grads = function(coords, atoms)
        scale = 1.0 if column == 0 else 180.0 / math.pi
        blocks[rows, column] = scale * _jacobian(n, atoms, grads)
    return blocks[coord_mask]


def zmatrix_covariance(
    coords: np.ndarray, references: np.ndarray, coord_mask: np.ndarray, hessian: np.ndarray, temperature_k: float,
) -> np.ndarray:
    """Covariance (m, m) of the defined Z-matrix entries (row-major over coord_mask; A and degrees) at T for a
    Cartesian Hessian in kcal/mol/A^2; dihedral standard deviations capped at MAX_DIHEDRAL_STD_DEG."""
    covariance, _ = cartesian_covariance(hessian, coords, temperature_k)
    jac = zmatrix_jacobian(coords, references, coord_mask)
    result = jac @ covariance @ jac.T
    std = np.sqrt(np.maximum(np.diag(result), 0.0))
    is_dihedral = np.broadcast_to(np.arange(3) == 2, coord_mask.shape)[coord_mask]
    scale = np.where(is_dihedral & (std > MAX_DIHEDRAL_STD_DEG), MAX_DIHEDRAL_STD_DEG / np.maximum(std, _DEGENERATE), 1.0)
    return scale[:, None] * result * scale[None, :]


def typing_warning(terms: BondedTerms) -> Optional[str]:
    """One line naming the terms without Sage parameters, or None when Sage typed everything."""
    parts = []
    if terms.n_fallback_bonds or terms.n_fallback_angles:
        parts.append(f"UFF stiffness for {terms.n_fallback_bonds} bond(s) and {terms.n_fallback_angles} angle(s)")
    if terms.n_untyped_torsions:
        parts.append(f"{terms.n_untyped_torsions} torsion(s) without parameters (no torsional stiffness)")
    return "; ".join(parts) or None


def check_molecule_matches(mol: Chem.Mol, atomic_numbers: Sequence[int]) -> None:
    """Raise ValueError unless `mol` has exactly these atoms in this order (all hydrogens explicit)."""
    found = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if found != [int(z) for z in atomic_numbers]:
        raise ValueError(f"molecule atoms {found} differ from the geometry's {list(map(int, atomic_numbers))}")


def thermal_zmatrix_samples(
    mol: Chem.Mol,
    internal: np.ndarray,
    references: np.ndarray,
    temperature_k: float,
    n_samples: int,
    rng: np.random.Generator,
    multipliers: Optional[Dict[str, float]] = None,
    terms: Optional[BondedTerms] = None,
) -> np.ndarray:
    """Draw Z-matrices of the classical harmonic ensemble at T around one geometry.

    Args:
        mol: the molecule in the geometry's atom order, all hydrogens explicit, bond orders and charges set
            (inference.PredictedGeometry.to_rdkit_mol()).
        internal: (n, 3) Z-matrix [r A, theta deg, phi deg] of the geometry.
        references: (n, 3) Z-matrix references.
        temperature_k: >= 0; 0 returns copies of `internal`.
        n_samples: >= 1.
        rng: NumPy generator (the only source of randomness).
        multipliers: per-kind stiffness multipliers (default CALIBRATION).
        terms: `assign_terms(mol)` if already computed (it depends on the graph only, not on the geometry).
    Returns:
        (n_samples, n, 3) Z-matrices; undefined entries keep their input value, phi in (-180, 180], theta in (0, 180).
    Raises:
        ValueError: negative temperature, n_samples < 1, a molecule that does not match, or one that cannot be typed.
    """
    if temperature_k < 0 or n_samples < 1:
        raise ValueError(f"need temperature_k >= 0 and n_samples >= 1, got {temperature_k}, {n_samples}")
    internal = np.asarray(internal, dtype=np.float64)
    out = np.repeat(internal[None], n_samples, axis=0)
    if temperature_k == 0 or len(internal) < 2:
        return out
    if mol.GetNumAtoms() != len(internal):
        raise ValueError(f"molecule has {mol.GetNumAtoms()} atoms, the geometry {len(internal)}")
    coords = internal_to_cartesian(internal, references)
    mask = coordinate_validity_mask(internal, coords, references)
    hessian = stiffness_hessian(coords, assign_terms(mol) if terms is None else terms, multipliers)
    covariance = zmatrix_covariance(coords, references, mask, hessian, temperature_k)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    noise = rng.standard_normal((n_samples, len(covariance))) @ factor.T
    perturbed = out[:, mask] + noise
    out[:, mask] = perturbed
    out[..., 0] = np.where(mask[:, 0], np.maximum(out[..., 0], 1e-3), out[..., 0])
    out[..., 1] = np.where(mask[:, 1], np.clip(out[..., 1], 1e-3, 180.0 - 1e-3), out[..., 1])
    out[..., 2] = np.where(mask[:, 2], -((-out[..., 2] + 180.0) % 360.0 - 180.0), out[..., 2])  # (-180, 180]
    return out
