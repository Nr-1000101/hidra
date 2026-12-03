"""Structure checks of 3D geometries against their string, and the RDKit geometries used as fallback or repair.

A geometry is a usable start for a quantum-chemistry optimisation only if it is the molecule the string names: the
bonds perceived from its interatomic distances are the string's bonds (`topology_matches`), and it has the stereo the
string specifies (`stereo_matches`). DFT keeps a wrong configuration or a broken ring, so a failed check means the
optimisation would end in another molecule or stereoisomer without any warning.

The choice of a starting geometry among candidates (`select_start`: the first that passes, as is or repaired by MMFF94,
else ETKDG+MMFF) lives here too, so it runs without torch on stored geometries (`evaluate.py starts`).
Used by `inference.py --start` (DFT starting geometries) and by study B (`benchmark_dft/`, which imports this module;
the decoder never imports benchmark_dft). RDKit and NumPy only: no torch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdDistGeom

MMFF_MAX_ITERS = 2000  # the 2026-10-09 audit setting (ETKDG+MMFF baseline, closure-gated refine, study B)


def charge_and_multiplicity(mol: Chem.Mol) -> Tuple[int, int]:
    """Net formal charge and spin multiplicity (1 + unpaired electrons, all radicals high-spin) of a molecule."""
    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    unpaired = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    return charge, unpaired + 1


def with_coordinates(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    """Copy of `mol` with one conformer at `xyz` (n, 3) Angstrom, replacing any conformers."""
    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    conformer = Chem.Conformer(out.GetNumAtoms())
    for i, position in enumerate(np.asarray(xyz, dtype=np.float64)):
        conformer.SetAtomPosition(i, position.tolist())
    conformer.Set3D(True)
    out.AddConformer(conformer, assignId=True)
    return out


def coordinates(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)


def bond_set(mol: Chem.Mol) -> Set[Tuple[int, int]]:
    return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}


def topology_matches(mol: Chem.Mol, xyz: Optional[np.ndarray] = None) -> bool:
    """True if the bonds perceived from the 3D distances (`rdDetermineBonds.DetermineConnectivity`, covalent radii)
    are exactly the bonds of `mol`'s graph. `xyz` defaults to the molecule's own conformer."""
    xyz = coordinates(mol) if xyz is None else np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(xyz).all():
        return False
    block = f"{mol.GetNumAtoms()}\n\n" + "".join(
        f"{atom.GetSymbol()} {x:.6f} {y:.6f} {z:.6f}\n" for atom, (x, y, z) in zip(mol.GetAtoms(), xyz))
    perceived = Chem.MolFromXYZBlock(block)
    if perceived is None:
        return False
    rdDetermineBonds.DetermineConnectivity(perceived)
    return bond_set(perceived) == bond_set(mol)


def _heavy_count(mol: Chem.Mol) -> int:
    return sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())


def _template(string: str) -> Chem.Mol:
    template = Chem.MolFromSmiles(string)
    if template is None:
        raise ValueError(f"unparsable SMILES {string!r}")
    return template


def stereo_matches(mol: Chem.Mol, string: str, xyz: Optional[np.ndarray] = None) -> bool:
    """True if the 3D geometry has the stereo the SMILES `string` specifies (tetrahedral centres and double bonds).

    The string's own molecule (its heavy atoms and any hydrogen it writes, e.g. "[H]/N=C") is given the 3D coordinates
    of the matching atoms through a substructure match and its stereo is re-perceived from them
    (`AssignStereochemistryFrom3D`); atom and bond order then equal the string's, so chiral tags and double-bond labels
    compare directly. A molecule RDKit cannot sanitize fails. Stereo the string leaves unspecified is ignored. Every match is tried
    (symmetric molecules: equivalent atoms may carry opposite labels, e.g. a meso compound), True if one agrees.
    """
    xyz = coordinates(mol) if xyz is None else np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(xyz).all():
        return False
    template = _template(string)
    atoms = [a.GetIdx() for a in template.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]
    bonds = [b.GetIdx() for b in template.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE]
    # All hydrogens stay in the probe: the template keeps a hydrogen that defines a double bond's stereo (e.g. the
    # "[H]/N=C" imines of the 2026-10-07 repair), which a heavy-atom probe could not match (2026-10-26 fix).
    probe = with_coordinates(mol, xyz)
    try:
        Chem.SanitizeMol(probe)
    except Exception:  # noqa: BLE001 - not a valid molecule, so not the string's
        return False
    if _heavy_count(probe) != _heavy_count(template):
        return False
    matches = probe.GetSubstructMatches(template, useChirality=False, uniquify=False, maxMatches=1000)
    if not matches:
        return False
    if not atoms and not bonds:
        return True
    probe_xyz = coordinates(probe)
    for match in matches:
        perceived = with_coordinates(template, probe_xyz[list(match)])
        Chem.AssignStereochemistryFrom3D(perceived)
        if all(perceived.GetAtomWithIdx(i).GetChiralTag() == template.GetAtomWithIdx(i).GetChiralTag() for i in atoms) \
                and all(perceived.GetBondWithIdx(i).GetStereo() == template.GetBondWithIdx(i).GetStereo() for i in bonds):
            return True
    return False


def graph_matches_string(mol: Chem.Mol, string: str) -> bool:
    """True if the molecule (hydrogens explicit) is the string's molecule, ignoring stereo and bond-order spelling."""
    probe = Chem.RemoveHs(Chem.Mol(mol), sanitize=True)
    template = _template(string)
    for m in (probe, template):
        Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(probe) == Chem.MolToSmiles(template)


def etkdg_mmff_mol(string: str, seed: int) -> Tuple[Optional[Chem.Mol], bool]:
    """ETKDGv3 conformer with every hydrogen, MMFF94-optimised when MMFF has parameters (as `evaluate.py baseline`).

    Returns:
        (molecule or None if embedding failed even from random coordinates, MMFF applied).
    """
    mol = Chem.AddHs(Chem.MolFromSmiles(string))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, 1, params))
    if not ids:
        params.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(mol, 1, params))
    if not ids:
        return None, False
    mmff = AllChem.MMFFHasAllMoleculeParams(mol)
    if mmff:
        AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=MMFF_MAX_ITERS)
    return with_coordinates(mol, mol.GetConformer(ids[0]).GetPositions()), mmff


# ------------------------------------------------------------------------- extended geometry checks (rl.py rewards)


@dataclass(frozen=True)
class GeometryLimits:
    """Thresholds of `geometry_measures` (PoseBusters-like defaults; `rl.py calibrate` sets them from DFT references so
    that almost no reference fails).

    Attributes:
        bond_tolerance: bonded (1-2) distances within [(1 - t) lower, (1 + t) upper] of RDKit's distance bounds.
        angle_tolerance: the same for 1-3 distances (bond angles).
        nonbonded_factor: pairs >= 3 bonds apart (hydrogens included) at >= this fraction of the sum of their van der
            Waals radii: two branches folded into each other fail (RDKit's bounds put ordinary 1-4 / 1-5 H...H and
            C...H contacts at 3.3-3.8 A, so they are not used here).
        ring_planarity: A, largest RMS distance of an aromatic ring's atoms from their best plane.
        sp2_planarity: A, largest distance of a three-connected carbon with a double or aromatic bond from the plane of
            its neighbours (twisted alkenes, carbonyls, imines); other elements are not tested (S=O is pyramidal, and
            DFT gives some aromatic nitrogens out of plane).
        max_threading: bonds allowed to pass through a ring (0: none).
    """

    bond_tolerance: float = 0.25
    angle_tolerance: float = 0.25
    nonbonded_factor: float = 0.6
    ring_planarity: float = 0.1
    sp2_planarity: float = 0.1
    max_threading: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GeometryLimits":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


MEASURES = ("bond_excess", "angle_excess", "nonbonded_ratio", "ring_planarity", "sp2_planarity", "threading")


def _bound_excess(distance: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Largest relative violation max(1 - d / lower, d / upper - 1) over pairs (<= 0 inside the bounds; -inf if none)."""
    if len(distance) == 0:
        return float("-inf")
    return float(np.max(np.maximum(1.0 - distance / lower, distance / upper - 1.0)))


def _plane_distances(points: np.ndarray) -> np.ndarray:
    """Distances of points (k, 3) from their least-squares plane."""
    centred = points - points.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    return np.abs(centred @ normal)


def threading_count(mol: Chem.Mol, xyz: np.ndarray) -> int:
    """Bonds passing through a ring: each ring of RDKit's ring info is spanned by a fan of triangles (centroid, a_k,
    a_k+1) and every bond without a ring atom is tested against them (Moller-Trumbore segment-triangle intersection).
    A chain threaded through a macrocycle keeps every distance plausible, so only this test sees it."""
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], dtype=np.int64).reshape(-1, 2)
    count = 0
    for ring in mol.GetRingInfo().AtomRings():
        ring = list(ring)
        keep = ~np.isin(bonds, ring).any(axis=1)
        if not keep.any():
            continue
        p, q = xyz[bonds[keep, 0]], xyz[bonds[keep, 1]]  # (B, 3) segments
        centroid = xyz[ring].mean(axis=0)
        a, b = xyz[ring], xyz[np.roll(ring, -1)]  # (T, 3) fan triangles (centroid, a, b)
        e1, e2 = a - centroid, b - centroid
        direction = q - p
        h = np.cross(direction[:, None], e2[None])  # (B, T, 3)
        det = np.einsum("tk,btk->bt", e1, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            s = p[:, None] - centroid[None]
            u = inv * np.einsum("btk,btk->bt", s, h)
            qv = np.cross(s, e1[None])
            v = inv * np.einsum("bk,btk->bt", direction, qv)
            t = inv * np.einsum("tk,btk->bt", e2, qv)
        hit = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
        count += int(hit.any(axis=1).sum())
    return count


def geometry_measures(mol: Chem.Mol, xyz: Optional[np.ndarray] = None) -> dict:
    """Geometric measures behind the extended checks (`geometry_problems`), all atoms incl. hydrogens.

    Args:
        mol: molecule with explicit hydrogens (e.g. `PredictedGeometry.to_rdkit_mol`); `xyz` defaults to its conformer.
    Returns:
        {name: value for name in MEASURES}: bond_excess / angle_excess (largest relative violation of the 1-2 / 1-3
        distance bounds, <= 0 inside), nonbonded_ratio (smallest distance / van der Waals sum over pairs >= 3 bonds apart,
        inf if none), ring_planarity / sp2_planarity (A, 0 if none), threading (count); all NaN for non-finite
        coordinates or a molecule RDKit cannot bound.
    """
    xyz = coordinates(mol) if xyz is None else np.asarray(xyz, dtype=np.float64)
    nan = {name: float("nan") for name in MEASURES}
    if not np.isfinite(xyz).all():
        return nan
    try:
        bounds = rdDistGeom.GetMoleculeBoundsMatrix(mol)
    except Exception:  # noqa: BLE001 - RDKit raises several types for odd valences
        return nan
    n = len(xyz)
    topological = Chem.GetDistanceMatrix(mol)
    i, j = np.triu_indices(n, k=1)
    distance = np.linalg.norm(xyz[i] - xyz[j], axis=-1)
    upper, lower = bounds[i, j], np.maximum(bounds[j, i], 1e-3)
    hops = topological[i, j]
    far = hops >= 3
    table = Chem.GetPeriodicTable()
    radius = np.array([table.GetRvdw(atom.GetAtomicNum()) for atom in mol.GetAtoms()])
    ring_rms = [float(np.sqrt(np.mean(_plane_distances(xyz[list(ring)]) ** 2)))
                for ring in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring)]
    sp2 = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6 and atom.GetDegree() == 3 and any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC) for b in atom.GetBonds()):
            neighbours = [n.GetIdx() for n in atom.GetNeighbors()]
            plane = xyz[neighbours] - xyz[neighbours].mean(axis=0)
            normal = np.cross(plane[1] - plane[0], plane[2] - plane[0])
            norm = np.linalg.norm(normal)
            if norm > 1e-8:
                sp2.append(abs(float((xyz[atom.GetIdx()] - xyz[neighbours].mean(axis=0)) @ normal / norm)))
    return {
        "bond_excess": _bound_excess(distance[hops == 1], lower[hops == 1], upper[hops == 1]),
        "angle_excess": _bound_excess(distance[hops == 2], lower[hops == 2], upper[hops == 2]),
        "nonbonded_ratio": float(np.min(distance[far] / (radius[i] + radius[j])[far])) if far.any() else float("inf"),
        "ring_planarity": max(ring_rms, default=0.0),
        "sp2_planarity": max(sp2, default=0.0),
        "threading": float(threading_count(mol, xyz)),
    }


def geometry_problems(measures: dict, limits: GeometryLimits) -> dict:
    """Severity in [0, 1] of each extended check (0 = passes), from `geometry_measures`; NaN measures count as 1.

    A failing check scores by how far it is past its limit (one limit width past = 1), so the reward can rank broken
    geometries (rl.py).
    """
    def past(value: float, limit: float, scale: float) -> float:
        if np.isnan(value) or value == float("inf"):  # -inf (nothing to test) passes
            return 1.0
        return float(min(1.0, max(0.0, (value - limit) / scale)))

    return {
        "bond_excess": past(measures["bond_excess"], limits.bond_tolerance, limits.bond_tolerance),
        "angle_excess": past(measures["angle_excess"], limits.angle_tolerance, limits.angle_tolerance),
        "nonbonded_ratio": (1.0 if np.isnan(measures["nonbonded_ratio"])
                            else float(min(1.0, max(0.0, (limits.nonbonded_factor - measures["nonbonded_ratio"]) / limits.nonbonded_factor)))),
        "ring_planarity": past(measures["ring_planarity"], limits.ring_planarity, limits.ring_planarity),
        "sp2_planarity": past(measures["sp2_planarity"], limits.sp2_planarity, limits.sp2_planarity),
        "threading": 1.0 if np.isnan(measures["threading"]) else float(measures["threading"] > limits.max_threading),
    }


def mmff_relaxed(mol: Chem.Mol) -> Optional[Chem.Mol]:
    """Copy of `mol` (explicit hydrogens, one conformer) relaxed with MMFF94 for MMFF_MAX_ITERS iterations from its own
    coordinates, its hydrogens included; None without MMFF parameters (e.g. radicals) or with non-finite coordinates.

    The bonds come from the molecule's graph, so an open ring or a stretched bond is pulled to its bonded length;
    a wrong configuration at a stereocentre is a local minimum of the force field too and stays wrong.
    """
    if not np.isfinite(coordinates(mol)).all():
        return None
    out = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(out)
    except Exception:  # noqa: BLE001 - an unsanitizable molecule has no MMFF typing either
        return None
    if not AllChem.MMFFHasAllMoleculeParams(out):
        return None
    AllChem.MMFFOptimizeMolecule(out, maxIters=MMFF_MAX_ITERS)
    return out


# ------------------------------------------------------------------------- starting geometries (inference.py --start)

START_FALLBACK_SEED = 42  # ETKDG+MMFF seed of the fallback, as the evaluate.py baseline


@dataclass
class StartGeometry:
    """One starting geometry for a quantum-chemistry optimisation (`select_start`, `inference.predict_starts`).

    `mol`: explicit hydrogens, one conformer (None: nothing could be built). `source`: "point", "sample <k>" (the k-th
    model sample), either with "+mmff" (repaired by MMFF94 from that geometry), "etkdg_mmff" (RDKit fallback) or "none".
    `topology_ok` / `stereo_ok`: the checks of this module against the string; both True unless even the fallback failed.
    """

    string: str
    mol: Optional[Chem.Mol]
    source: str
    topology_ok: bool
    stereo_ok: bool

    def charge_and_multiplicity(self) -> Tuple[int, int]:
        return charge_and_multiplicity(self.mol) if self.mol is not None else (0, 1)

    def to_xyz(self) -> str:
        """XYZ block; the comment line carries the charge and multiplicity a QC input needs, the source and checks."""
        charge, multiplicity = self.charge_and_multiplicity()
        positions = self.mol.GetConformer().GetPositions()
        lines = [str(self.mol.GetNumAtoms()),
                 f"charge {charge} multiplicity {multiplicity} source {self.source} topology_ok {int(self.topology_ok)} "
                 f"stereo_ok {int(self.stereo_ok)} {self.string}"]
        lines += [f"{a.GetSymbol()} {x:.6f} {y:.6f} {z:.6f}" for a, (x, y, z) in zip(self.mol.GetAtoms(), positions)]
        return "\n".join(lines) + "\n"

    def to_sdf_mol(self) -> Chem.Mol:
        """The molecule with SDF properties `start_source`, `charge`, `multiplicity`, `topology_ok`, `stereo_ok`, `string`."""
        mol = Chem.Mol(self.mol)
        charge, multiplicity = self.charge_and_multiplicity()
        mol.SetProp("_Name", self.string)
        mol.SetProp("start_source", self.source)
        mol.SetIntProp("charge", charge)
        mol.SetIntProp("multiplicity", multiplicity)
        mol.SetIntProp("topology_ok", int(self.topology_ok))
        mol.SetIntProp("stereo_ok", int(self.stereo_ok))
        mol.SetProp("string", self.string)
        return mol


def first_valid_start(string: str, smiles: str, candidates: Sequence[Tuple[str, Chem.Mol]]) -> Optional[StartGeometry]:
    """The first candidate that passes both structure checks, as is or after an MMFF94 repair from its own geometry.

    Args:
        string: the model string; smiles: the string's SMILES with its stereo (`inference.reference_smiles`).
        candidates: (label, molecule with explicit H and one conformer) in order of preference.
    Returns:
        the start, or None if no candidate passes.
    """
    for label, mol in candidates:
        if topology_matches(mol) and stereo_matches(mol, smiles):
            return StartGeometry(string, mol, label, True, True)
        relaxed = mmff_relaxed(mol)
        if relaxed is not None and topology_matches(relaxed) and stereo_matches(relaxed, smiles):
            return StartGeometry(string, relaxed, f"{label}+mmff", True, True)
    return None


def select_start(string: str, smiles: str, candidates: Sequence[Tuple[str, Chem.Mol]],
                 fallback_seed: int = START_FALLBACK_SEED) -> StartGeometry:
    """`first_valid_start`, else the ETKDG+MMFF geometry of `smiles` (checked too), else source "none".

    No torch: the candidates are built by the caller (`inference.predict_starts`), so this rule can also be applied to stored
    generations.
    """
    start = first_valid_start(string, smiles, candidates)
    if start is not None:
        return start
    mol, _ = etkdg_mmff_mol(smiles, fallback_seed)
    if mol is None:
        return StartGeometry(string, None, "none", False, False)
    return StartGeometry(string, mol, "etkdg_mmff", topology_matches(mol), stereo_matches(mol, smiles))


def write_start(path: str, file_format: str, start: StartGeometry) -> None:
    """Write one starting geometry as XYZ (charge / multiplicity on the comment line) or SDF (properties)."""
    if file_format == "xyz":
        with open(path, "w") as f:
            f.write(start.to_xyz())
    elif file_format == "sdf":
        writer = Chem.SDWriter(path)
        writer.write(start.to_sdf_mol())
        writer.close()
    else:
        raise ValueError(f"starting geometries are written as xyz or sdf, not {file_format!r}")
