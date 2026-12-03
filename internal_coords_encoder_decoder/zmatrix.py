"""Cartesian <-> internal coordinate (Z-matrix) conversion in NumPy.

Conventions
    internal[i] = [r, theta, phi]
        r     : distance(i, ref1)                       in Angstrom, defined for i >= 1
        theta : angle(i, ref1, ref2)                     in degrees (0, 180), i >= 2
        phi   : dihedral(i, ref1, ref2, ref3)            in degrees (-180, 180], i >= 3
    Undefined entries are stored as 0. References use UNDEFINED_REFERENCE (-1) for
    missing entries; `references[i] = [ref1, ref2, ref3]` must all be < i.

The reconstruction (`internal_to_cartesian`) is the NeRF placement: atom 0 at the
origin, atom 1 on +x, atom 2 in the xy half-plane with y >= 0, everything after by
its dihedral. `dihedral()` and the placement use the same sign convention, verified by
the round-trip tests.
"""

from __future__ import annotations

import numpy as np

UNDEFINED_REFERENCE = -1
_EPS = 1e-8
_COLLINEAR_RELATIVE = 1e-9  # |sin| of the ref1-ref2-ref3 angle below which _place_atom treats the references as collinear


def distance(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Euclidean distance between points (broadcasts over leading dims)."""
    return np.linalg.norm(p1 - p2, axis=-1)


def angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Angle p1-p2-p3 at vertex p2 in degrees, in [0, 180]."""
    v1, v2 = p1 - p2, p3 - p2
    cos_angle = np.sum(v1 * v2, axis=-1) / np.maximum(
        np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), _EPS
    )
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


def dihedral(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> np.ndarray:
    """Dihedral p1-p2-p3-p4 in degrees, in (-180, 180] (IUPAC sign convention)."""
    b1, b2, b3 = p2 - p1, p3 - p2, p4 - p3
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    b2_unit = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), _EPS)
    m1 = np.cross(n1, b2_unit)
    x = np.sum(n1 * n2, axis=-1)
    y = np.sum(m1 * n2, axis=-1)
    return np.degrees(np.arctan2(y, x))


def cartesian_to_internal(coords: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Compute the Z-matrix of `coords` (n, 3) using `references` (n, 3).

    Returns:
        internal (n, 3) float64 with [r, theta, phi]; undefined entries are 0.
    """
    n = len(coords)
    internal = np.zeros((n, 3), dtype=np.float64)
    if n > 1:
        idx = np.arange(1, n)
        internal[idx, 0] = distance(coords[idx], coords[references[idx, 0]])
    if n > 2:
        idx = np.arange(2, n)
        internal[idx, 1] = angle(coords[idx], coords[references[idx, 0]], coords[references[idx, 1]])
    if n > 3:
        idx = np.arange(3, n)
        internal[idx, 2] = dihedral(
            coords[idx], coords[references[idx, 0]], coords[references[idx, 1]], coords[references[idx, 2]]
        )
    return internal


def _place_atom(ref1: np.ndarray, ref2: np.ndarray, ref3: np.ndarray, r: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    """NeRF placement of a point at distance r from ref1, angle theta at ref1 w.r.t. ref2
    and dihedral phi w.r.t. ref3 (consistent with `dihedral(point, ref1, ref2, ref3)`)."""
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    bc = ref1 - ref2
    bc /= max(np.linalg.norm(bc), _EPS)
    normal = np.cross(ref2 - ref3, bc)
    if np.linalg.norm(normal) <= _COLLINEAR_RELATIVE * max(np.linalg.norm(ref2 - ref3), _EPS):
        # ref1, ref2, ref3 collinear: the dihedral plane is undefined (coord_mask excludes phi), but r and theta
        # still are; any normal perpendicular to bc keeps them (a zero normal put the atom on the axis, losing
        # theta: O=C=C(S)S, 2.05 A reconstruction error). If every earlier atom lies on the axis, phi is a
        # rotation of the whole molecule and the result is exact.
        helper = np.eye(3)[int(np.argmin(np.abs(bc)))]
        normal = np.cross(bc, helper)
    normal /= max(np.linalg.norm(normal), _EPS)
    frame = np.stack([bc, np.cross(normal, bc), normal], axis=1)  # columns
    local = np.array([-r * np.cos(theta), r * np.sin(theta) * np.cos(phi), -r * np.sin(theta) * np.sin(phi)])
    return ref1 + frame @ local


def internal_to_cartesian(internal: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Reconstruct Cartesian coordinates (n, 3) from a Z-matrix; inverse of
    `cartesian_to_internal` up to a rigid-body transform."""
    n = len(internal)
    coords = np.zeros((n, 3), dtype=np.float64)
    if n > 1:
        coords[1] = coords[references[1, 0]] + np.array([internal[1, 0], 0.0, 0.0])
    if n > 2:
        ref1, ref2 = coords[references[2, 0]], coords[references[2, 1]]
        # a virtual third reference below the x axis puts atom 2 in the y >= 0 half-plane
        virtual_ref3 = ref2 + np.array([0.0, -1.0, 0.0])
        coords[2] = _place_atom(ref1, ref2, virtual_ref3, internal[2, 0], internal[2, 1], 180.0)
    for i in range(3, n):
        r1, r2, r3 = references[i]
        coords[i] = _place_atom(coords[r1], coords[r2], coords[r3], internal[i, 0], internal[i, 1], internal[i, 2])
    return coords


def coordinate_validity_mask(
    internal: np.ndarray, coords: np.ndarray, references: np.ndarray, collinear_tolerance_deg: float = 2.0
) -> np.ndarray:
    """Boolean (n, 3) mask of which Z-matrix entries carry a well-defined value.

    Positional rule: r from atom 1, theta from atom 2, phi from atom 3. Additionally phi
    is undefined when atom-ref1-ref2 or ref1-ref2-ref3 is (nearly) collinear, because
    the dihedral plane degenerates; such entries must be excluded from the loss.
    """
    n = len(internal)
    mask = np.zeros((n, 3), dtype=bool)
    mask[1:, 0] = True
    mask[2:, 1] = True
    if n > 3:
        idx = np.arange(3, n)
        theta_atom = internal[idx, 1]
        theta_refs = angle(coords[references[idx, 0]], coords[references[idx, 1]], coords[references[idx, 2]])
        tol = collinear_tolerance_deg
        defined = (theta_atom > tol) & (theta_atom < 180 - tol) & (theta_refs > tol) & (theta_refs < 180 - tol)
        mask[idx, 2] = defined
    return mask


def kabsch_rmsd_matrix(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(S, R) RMSD between every point set p[s] (S, n, 3) and every q[r] (R, n, 3) after optimal superposition (Kabsch,
    proper rotations only), with batched SVDs. The rotation is applied explicitly (no |p|^2 + |q|^2 - 2 tr shortcut,
    which cancels catastrophically for near-identical sets)."""
    p_centered = p - p.mean(axis=1, keepdims=True)
    q_centered = q - q.mean(axis=1, keepdims=True)
    h = np.einsum("sni,rnj->srij", p_centered, q_centered)
    u, _, vt = np.linalg.svd(h)
    v = np.swapaxes(vt, -1, -2)
    sign = np.sign(np.linalg.det(v @ np.swapaxes(u, -1, -2)))
    d = np.zeros_like(h)
    d[..., 0, 0] = d[..., 1, 1] = 1.0
    d[..., 2, 2] = sign
    rotation = v @ d @ np.swapaxes(u, -1, -2)  # (S, R, 3, 3), maps p onto q
    aligned = np.einsum("srij,snj->srni", rotation, p_centered)
    return np.sqrt(np.mean(np.sum((aligned - q_centered[None]) ** 2, axis=-1), axis=-1))


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """RMSD between point sets p, q (n, 3) after optimal superposition (Kabsch)."""
    return float(kabsch_rmsd_matrix(p[None], q[None])[0, 0])


def max_pairwise_distance_error(p: np.ndarray, q: np.ndarray) -> float:
    """Largest absolute difference between the pairwise distance matrices of p and q
    (a rigid-motion-invariant reconstruction check)."""
    dp = np.linalg.norm(p[:, None] - p[None], axis=-1)
    dq = np.linalg.norm(q[:, None] - q[None], axis=-1)
    return float(np.abs(dp - dq).max()) if len(p) > 1 else 0.0
