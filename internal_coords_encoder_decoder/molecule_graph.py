"""Graph-only molecular logic shared by preprocessing and inference.

Everything here is derived from the SMILES/SELFIES string alone (no coordinates), so
that the atom ordering and the Z-matrix reference atoms are *identical* at training
time and at inference time:

  1. `parse_molecule`: RDKit molecule whose atom index equals the order in which atoms
     appear in the string, plus the token position that introduces each atom.
  2. `build_atom_sequence`: the generation sequence
        [heavy atoms in placement order] + [hydrogens grouped by parent heavy atom]
     where the placement order (`ATOM_ORDERS`, `heavy_atom_order`) is the string order, a longest-chain-first
     depth-first order, or a breadth-first order of the heavy-atom graph (ties broken by string position),
     with bonded neighbours and deterministic Z-matrix references
        ref1 (bond length), ref2 (bond angle), ref3 (dihedral)
     chosen from *earlier* atoms via the bond graph (bonded when possible, with
     sp-hybridised centres avoided as the angle vertex to keep dihedrals defined).

Hydrogens of one parent are interchangeable at the graph level; the preprocessing
fixes their order with a coordinate-based rule (see atom_mapping.order_hydrogens).
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import selfies as sf
from rdkit import Chem
from rdkit import RDLogger

from tokenizers import is_smiles_atom_token, tokenize_selfies, tokenize_smiles

RDLogger.DisableLog("rdApp.*")

UNDEFINED_REFERENCE = -1
ATOM_ORDERS = ("string", "dfs", "bfs")  # heavy-atom placement orders (heavy_atom_order)

# SELFIES semantic constraints (maximum bonds per atom type) used to build every SELFIES of the project
# (mol3d files, dataset/scripts/data_mine.ipynb; external files; re-encoding). selfies' constraints are
# process-global and change how strings are encoded *and decoded* (bond orders are capped by them), so
# they are applied when this module is imported: parse_molecule and smiles_to_selfies always use them.
# A charged main-group atom forms at most as many bonds as it has valence electrons (C+1 3, P+1 4, P-1 6 as in
# PF6-, S+1 5, Se+1 5; selfies' defaults). Before 2026-10-07 C+1 5, P+1 6, P-1 4, S+1 7, Se+1 7 were set; no
# molecule of the data reaches either set's limit, so no stored string depends on the change.
SELFIES_CONSTRAINTS = {
    "H": 1,
    "F": 1,
    "Cl": 1,
    "Br": 1,
    "I": 1,
    "B": 3,
    "B+1": 2,
    "B-1": 4,
    "O": 2,
    "O+1": 3,
    "O-1": 1,
    "N": 3,
    "N+1": 4,
    "N-1": 2,
    "C": 4,
    "C+1": 3,
    "C-1": 3,
    "P": 5,
    "P+1": 4,
    "P-1": 6,
    "S": 6,
    "S+1": 5,
    "S-1": 5,
    "?": 8,
    "Li": 1,
    "Na": 1,
    "K": 1,
    "Be": 2,
    "Be+1": 3,
    "Mg": 2,
    "Ca": 2,
    "Al": 3,
    "Ga": 3,
    "Si": 4,
    "Si-4": 4,
    "Ge": 4,
    "Ge+2": 2,
    "As": 3,
    "As+3": 6,
    "As+5": 6,
    "As-3": 3,
    "Se": 6,
    "Se+1": 5,
    "Se-1": 5,
    "Se+4": 4,
    "Se+6": 6,
    "Se-2": 2,
    "Sc": 3,
    "Ti": 4,
    "Ti+2": 6,
    "Ti+3": 6,
    "V": 5,
    "V+2": 6,
    "V+3": 6,
    "V+4": 6,
    "Cr": 6,
    "Cr+2": 6,
    "Cr+3": 6,
    "Mn": 7,
    "Mn+2": 6,
    "Mn+3": 6,
    "Mn+4": 6,
    "Fe": 6,
    "Fe+2": 6,
    "Fe+3": 6,
    "Co": 6,
    "Co+2": 6,
    "Co+3": 6,
    "Ni": 4,
    "Ni+2": 6,
    "Cu": 4,
    "Cu+1": 4,
    "Cu+2": 6,
    "Zn": 4,
    "Zn+2": 6,
}


def configure_selfies() -> None:
    """Apply SELFIES_CONSTRAINTS in this process (on top of selfies' defaults)."""
    constraints = sf.get_semantic_constraints()
    constraints.update(SELFIES_CONSTRAINTS)
    sf.set_semantic_constraints(constraints)


configure_selfies()


@dataclass
class ParsedMolecule:
    """RDKit molecule aligned with the tokens of the string it came from.

    Attributes:
        string: the input SMILES/SELFIES.
        mode: "smiles" or "selfies".
        mol: sanitized RDKit mol; atom `k` is the k-th atom written in the string.
            Explicit bracket hydrogens (e.g. "[H]/N=") are kept as atoms.
        tokens: `tokenize(string, mode)`.
        atom_token_positions: (mol.GetNumAtoms(),) index into `tokens` of the token
            that introduces each atom (0-based, without <bos>).
    """

    string: str
    mode: str
    mol: Chem.Mol
    tokens: List[str]
    atom_token_positions: np.ndarray


def _mol_from_smiles_keep_explicit_h(smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False  # keep "[H]" atoms so atom index == atom-token index
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    return mol


def parse_molecule(string: str, mode: str) -> ParsedMolecule:
    """Parse a SMILES or SELFIES string into a token-aligned RDKit molecule.

    For SELFIES the string is decoded to SMILES with symbol attribution, so each atom
    is traced back to the SELFIES symbol that created it (index symbols following
    [Branch]/[Ring] are never atoms).

    Raises:
        ValueError: unparsable string, several fragments ("."), or atom/token count mismatch.
    """
    # One molecule per string: no training string contains ".", neither vocabulary has it, and selfies'
    # attribution indices skip "." symbols (token positions would be wrong for every later fragment).
    if "." in string:
        raise ValueError(f"multi-fragment input ('.') is not supported: {string!r}")
    if mode == "smiles":
        tokens = tokenize_smiles(string)
        atom_token_positions = [k for k, tok in enumerate(tokens) if is_smiles_atom_token(tok)]
        mol = _mol_from_smiles_keep_explicit_h(string)
    elif mode == "selfies":
        tokens = tokenize_selfies(string)
        decoded_smiles, attributions = sf.decoder(string, attribute=True)
        atom_token_positions = [
            entry.attribution[-1].index
            for entry in attributions
            if entry.token[0].isalpha() or entry.token[0] == "["
        ]
        mol = _mol_from_smiles_keep_explicit_h(decoded_smiles)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    if mol.GetNumAtoms() != len(atom_token_positions):
        raise ValueError(
            f"Atom/token mismatch for {string!r}: {mol.GetNumAtoms()} atoms vs "
            f"{len(atom_token_positions)} atom tokens"
        )
    return ParsedMolecule(string, mode, mol, tokens, np.asarray(atom_token_positions, dtype=np.int64))


# Non-tetrahedral stereo classes inside bracket atoms ("[P@TB6]", "[S@OH18]", "[S@SP3H]"); RDKit assigns them
# from 3D to 5- and 6-coordinate P/S. selfies cannot parse them.
NON_TETRAHEDRAL_STEREO = re.compile(r"@(?:TB|OH|SP)\d*")
SELFIES_EXACT, SELFIES_REROOTED, SELFIES_NON_TETRAHEDRAL_REMOVED = "exact", "rerooted", "non_tetrahedral_removed"


def _canonical_isomeric(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=True)


def _selfies_if_faithful(smiles: str, target: str) -> Optional[str]:
    """SELFIES of `smiles` if decoding it gives the canonical isomeric SMILES `target`, else None."""
    try:
        selfies = sf.encoder(smiles)
        return selfies if _canonical_isomeric(sf.decoder(selfies)) == target else None
    except Exception:  # noqa: BLE001 - selfies raises its own error types
        return None


def smiles_to_selfies(smiles: str, max_roots: int = 32) -> Tuple[str, str]:
    """Isomeric SELFIES that decodes to exactly the molecule of `smiles`, stereo included.

    selfies 2.x encodes tetrahedral (@, @@) and double-bond (/, \\) stereo, but (a) it cannot parse
    non-tetrahedral classes (@TB, @OH, @SP) and (b) it occasionally inverts a ring-closure chirality at
    spiro/bridged centres (26 of 4.33 M molecules in the 2026-10-04 audit). Every candidate is therefore
    checked by a decode round trip:
      1. the SMILES as given;
      2. kekulized SMILES of the same molecule rooted at other atoms (works around (b));
      3. only if the SMILES has non-tetrahedral classes: steps 1-2 with those classes removed (the
         molecule is unchanged otherwise; such tags cannot be expressed in SELFIES at all).
    The SELFIES atom order may differ from the SMILES atom order in steps 2-3; SELFIES datasets are
    aligned with the 3D data independently (atom_mapping), so this is harmless.

    Args:
        smiles: SMILES (isomeric) of one molecule.
        max_roots: atoms tried as SMILES root in step 2.
    Returns:
        (selfies, how) with how in {SELFIES_EXACT, SELFIES_REROOTED, SELFIES_NON_TETRAHEDRAL_REMOVED}.
    Raises:
        ValueError: unparsable SMILES or no faithful SELFIES found.
    """
    attempts = [(smiles, SELFIES_EXACT)]
    if NON_TETRAHEDRAL_STEREO.search(smiles):
        attempts.append((NON_TETRAHEDRAL_STEREO.sub("", smiles), SELFIES_NON_TETRAHEDRAL_REMOVED))
    for candidate, how in attempts:
        target = _canonical_isomeric(candidate)
        if target is None:
            raise ValueError(f"RDKit could not parse SMILES {candidate!r}")
        selfies = _selfies_if_faithful(candidate, target)
        if selfies is not None:
            return selfies, how
        mol = Chem.MolFromSmiles(candidate)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        for root in range(min(mol.GetNumAtoms(), max_roots)):
            rooted = Chem.MolToSmiles(mol, isomericSmiles=True, kekuleSmiles=True, canonical=False, rootedAtAtom=root)
            selfies = _selfies_if_faithful(rooted, target)
            if selfies is not None:
                return selfies, SELFIES_REROOTED if how == SELFIES_EXACT else how
    raise ValueError(f"No SELFIES reproduces {smiles!r} including stereo")


@dataclass
class AtomSequence:
    """The ordered atom sequence the decoder generates, with graph-derived metadata.

    All arrays are indexed by sequence position `i` (0 .. n_atoms-1).

    Attributes:
        atomic_numbers: (n,) int.
        symbols: element symbols.
        token_positions: (n,) token index (no <bos>) of the atom; hydrogens use the
            token of their parent heavy atom.
        parent: (n,) sequence index of the parent heavy atom for hydrogens, -1 for
            heavy atoms.
        neighbors: bonded neighbours (sequence indices), sorted ascending.
        references: (n, 3) int [ref1, ref2, ref3]; UNDEFINED_REFERENCE (-1) where the
            Z-matrix has no such entry (atom 0: none, atom 1: ref1 only, atom 2: no ref3).
        reference_is_bonded: (n, 3) bool; False marks a fallback to a non-bonded atom
            (only happens for degenerate graphs) so the preprocessing can report it.
        n_heavy: number of heavy atoms (they occupy positions 0 .. n_heavy-1).
        mol_atom_index: (n,) index of the atom in `ParsedMolecule.mol` for heavy atoms
            and explicit hydrogens; -1 for hydrogens that are implicit in the string.
        atom_order: heavy-atom placement order used (ATOM_ORDERS).
    """

    atomic_numbers: np.ndarray
    symbols: List[str]
    token_positions: np.ndarray
    parent: np.ndarray
    neighbors: List[List[int]]
    references: np.ndarray
    reference_is_bonded: np.ndarray
    n_heavy: int
    mol_atom_index: np.ndarray
    atom_order: str = "string"

    @property
    def n_atoms(self) -> int:
        return len(self.atomic_numbers)

    @property
    def is_hydrogen(self) -> np.ndarray:
        return self.atomic_numbers == 1

    @property
    def hydrogen_count(self) -> np.ndarray:
        """(n,) hydrogens attached to each heavy atom; for a hydrogen, the count of its parent."""
        per_heavy = np.bincount(self.parent[self.n_heavy :], minlength=self.n_heavy)
        return np.concatenate([per_heavy, per_heavy[self.parent[self.n_heavy :]]]).astype(np.int64)


def _farthest_path(neighbors: Sequence[Sequence[int]], start: int, blocked: Sequence[bool]) -> List[int]:
    """Shortest path from `start` to the atom farthest from it (in bonds) among unblocked atoms.

    Breadth-first search visiting neighbours in index order; the farthest atom with the lowest index wins ties,
    so the result is deterministic.
    """
    parent = {start: -1}
    distance = {start: 0}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in sorted(neighbors[u]):
            if not blocked[v] and v not in distance:
                distance[v] = distance[u] + 1
                parent[v] = u
                queue.append(v)
    far = max(distance, key=lambda a: (distance[a], -a))
    path = [far]
    while parent[path[-1]] != -1:
        path.append(parent[path[-1]])
    return path[::-1]


def heavy_atom_order(neighbors: Sequence[Sequence[int]], order: str) -> List[int]:
    """Placement order of the heavy atoms of a molecule graph.

    Args:
        neighbors: heavy-atom adjacency, atoms indexed in string order (0 = first atom written).
        order: "string": string order.
               "dfs": longest chain first. The first atom is one end of the longest chain (a graph diameter
               end: the atom farthest from the first atom of the string, then the chain to the atom farthest
               from it); the whole chain is placed, then the branches of each chain atom in chain order,
               longest branch first, each branch again chain first (recursively). In rings the "chain" is the
               longest shortest path, so a ring is entered along one side and closed by a branch.
               "bfs": breadth-first from the same first atom, neighbours in string order.
    Returns:
        string-order atom indices in placement order; every atom after the first of its connected component
        has a bonded predecessor, so graph-based Z-matrix references always exist.
    Raises:
        ValueError: unknown order.
    """
    n = len(neighbors)
    if order == "string":
        return list(range(n))
    if order not in ATOM_ORDERS:
        raise ValueError(f"atom order must be one of {ATOM_ORDERS}, got {order!r}")
    placed: List[int] = []
    visited = [False] * n

    def place_chain(start: int) -> None:
        chain = _farthest_path(neighbors, start, visited)
        for atom in chain:
            visited[atom] = True
            placed.append(atom)
        for atom in chain:
            while True:
                branches = [v for v in neighbors[atom] if not visited[v]]
                if not branches:
                    break
                longest = max(branches, key=lambda v: (len(_farthest_path(neighbors, v, visited)), -v))
                place_chain(longest)

    for first in range(n):  # one pass per connected component, in string order
        if visited[first]:
            continue
        root = _farthest_path(neighbors, first, visited)[-1]
        if order == "dfs":
            place_chain(root)
        else:
            visited[root] = True
            queue = deque([root])
            while queue:
                u = queue.popleft()
                placed.append(u)
                for v in sorted(neighbors[u]):
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)
    return placed


def build_atom_sequence(
    parsed: ParsedMolecule, hydrogen_counts: Optional[Sequence[int]] = None, order: str = "string"
) -> AtomSequence:
    """Build the generation sequence from a parsed molecule.

    Args:
        parsed: output of `parse_molecule`.
        hydrogen_counts: number of hydrogens attached to each *heavy* atom, heavy atoms in
            string order (independent of `order`). Defaults to the count implied by the string
            (implicit + explicit); preprocessing passes the count found in the 3D data instead.
        order: heavy-atom placement order (ATOM_ORDERS, see heavy_atom_order).

    Returns:
        AtomSequence with heavy atoms first (placement order) and hydrogens grouped by
        parent, in parent order.
    Raises:
        ValueError: no heavy atoms, unknown order, wrong hydrogen_counts length, explicit H
            without a unique heavy neighbour.
    """
    mol = parsed.mol
    string_heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    n_heavy = len(string_heavy)
    if n_heavy == 0:
        raise ValueError(f"Molecule {parsed.string!r} has no heavy atoms")
    if hydrogen_counts is not None and len(hydrogen_counts) != n_heavy:
        raise ValueError(f"hydrogen_counts has {len(hydrogen_counts)} entries, expected {n_heavy}")
    string_rank = {mol_idx: k for k, mol_idx in enumerate(string_heavy)}
    heavy_graph: List[List[int]] = [[] for _ in range(n_heavy)]
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in string_rank and b in string_rank:
            heavy_graph[string_rank[a]].append(string_rank[b])
            heavy_graph[string_rank[b]].append(string_rank[a])
    placement = heavy_atom_order(heavy_graph, order)
    heavy_mol_indices = [string_heavy[k] for k in placement]
    if hydrogen_counts is not None:
        hydrogen_counts = [int(hydrogen_counts[k]) for k in placement]
    mol_to_seq = {mol_idx: seq_idx for seq_idx, mol_idx in enumerate(heavy_mol_indices)}

    # Explicit hydrogen atoms present in the string, keyed by their heavy neighbour.
    explicit_h_by_parent: dict[int, List[int]] = {i: [] for i in range(n_heavy)}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            heavy_neighbors = [n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
            if len(heavy_neighbors) != 1:
                raise ValueError(f"Explicit hydrogen without a unique heavy neighbour in {parsed.string!r}")
            explicit_h_by_parent[mol_to_seq[heavy_neighbors[0].GetIdx()]].append(atom.GetIdx())

    if hydrogen_counts is None:
        hydrogen_counts = [
            mol.GetAtomWithIdx(mol_idx).GetTotalNumHs(includeNeighbors=True) for mol_idx in heavy_mol_indices
        ]

    atomic_numbers = [mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy_mol_indices]
    symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in heavy_mol_indices]
    token_positions = [int(parsed.atom_token_positions[i]) for i in heavy_mol_indices]
    parent = [-1] * n_heavy
    mol_atom_index = list(heavy_mol_indices)
    neighbors: List[set] = [set() for _ in range(n_heavy)]
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() > 1 and b.GetAtomicNum() > 1:
            i, j = mol_to_seq[a.GetIdx()], mol_to_seq[b.GetIdx()]
            neighbors[i].add(j)
            neighbors[j].add(i)

    # --- hydrogen block: grouped by parent, parent order ---
    for heavy_seq_idx in range(n_heavy):
        explicit = explicit_h_by_parent[heavy_seq_idx]
        for h_slot in range(int(hydrogen_counts[heavy_seq_idx])):
            h_seq_idx = len(atomic_numbers)
            atomic_numbers.append(1)
            symbols.append("H")
            token_positions.append(token_positions[heavy_seq_idx])
            parent.append(heavy_seq_idx)
            mol_atom_index.append(explicit[h_slot] if h_slot < len(explicit) else -1)
            neighbors.append({heavy_seq_idx})
            neighbors[heavy_seq_idx].add(h_seq_idx)

    neighbor_lists = [sorted(s) for s in neighbors]
    is_sp_center = [
        mol.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP for i in heavy_mol_indices
    ] + [False] * (len(atomic_numbers) - n_heavy)
    is_hydrogen = [z == 1 for z in atomic_numbers]
    references, reference_is_bonded = select_zmatrix_references(neighbor_lists, is_sp_center, is_hydrogen)

    return AtomSequence(
        atomic_numbers=np.asarray(atomic_numbers, dtype=np.int64),
        symbols=symbols,
        token_positions=np.asarray(token_positions, dtype=np.int64),
        parent=np.asarray(parent, dtype=np.int64),
        neighbors=neighbor_lists,
        references=references,
        reference_is_bonded=reference_is_bonded,
        n_heavy=n_heavy,
        mol_atom_index=np.asarray(mol_atom_index, dtype=np.int64),
        atom_order=order,
    )


def string_ranks(parsed: ParsedMolecule, sequence: AtomSequence) -> np.ndarray:
    """(n_heavy,) string-order rank of each heavy atom of `sequence` (its placement permutation): heavy atom
    `i` of the sequence is the `string_ranks[i]`-th heavy atom written in the string."""
    rank = {}
    for atom in parsed.mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            rank[atom.GetIdx()] = len(rank)
    return np.array([rank[int(m)] for m in sequence.mol_atom_index[: sequence.n_heavy]], dtype=np.int64)


def heavy_atom_automorphisms(string: str, mode: str, atom_order: str = "string", max_matches: int = 256) -> np.ndarray:
    """Permutations of the heavy atoms (in sequence order) that map the heavy-atom graph onto itself.

    For a symmetry-aware RMSD between two geometries of the molecule in sequence order: compare p[k] with q[perm[k]]
    and take the best permutation. Chirality is ignored, as in RDKit's GetBestRMS.

    Args:
        string, mode: the molecule.
        atom_order: heavy-atom placement order of the geometries (ATOM_ORDERS).
        max_matches: cap on the permutations (highly symmetric molecules have thousands).
    Returns:
        (P, n_heavy) int64 permutations, the identity first.
    Raises:
        ValueError: unparsable string.
    """
    parsed = parse_molecule(string, mode)
    rank = string_ranks(parsed, build_atom_sequence(parsed, order=atom_order))  # sequence position -> heavy mol atom
    inverse = np.empty_like(rank)
    inverse[rank] = np.arange(len(rank))
    mol = heavy_atom_mol(parsed)
    matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False, maxMatches=max_matches)
    identity = np.arange(len(rank), dtype=np.int64)
    permutations = [inverse[np.asarray(match, dtype=np.int64)[rank]] for match in matches]
    others = [p for p in permutations if not np.array_equal(p, identity)]
    return np.stack([identity, *others]) if len(rank) else identity[None]


def _largest_earlier(candidates: Sequence[int], limit: int, exclude: Sequence[int]) -> Optional[int]:
    """Largest index among `candidates` that is < limit and not excluded, else None."""
    allowed = [c for c in candidates if c < limit and c not in exclude]
    return max(allowed) if allowed else None


def select_zmatrix_references(
    neighbors: Sequence[Sequence[int]], is_sp_center: Sequence[bool], is_hydrogen: Sequence[bool]
) -> tuple[np.ndarray, np.ndarray]:
    """Choose Z-matrix reference atoms for every sequence position from the bond graph.

    Rules (all references must precede the atom in the sequence):
        ref1: the latest earlier bonded neighbour (the atom this one "hangs off").
        ref2: an earlier neighbour of ref1, preferring heavy over hydrogen (so that all
              hydrogens of one parent share a frame), non-sp over sp (so the angle vertex
              is not the middle of a linear unit), then the latest.
        ref3: an earlier neighbour of ref2 with the same preference (a proper dihedral);
              if ref2 is sp-hybridised an earlier neighbour of ref1 is used instead.
        Fallback for degenerate graphs: the latest earlier atom not already used.

    Args:
        neighbors: bonded neighbours per sequence position.
        is_sp_center: per position, whether the atom is sp-hybridised (linear).
        is_hydrogen: per position, whether the atom is a hydrogen.

    Returns:
        references (n, 3) int with UNDEFINED_REFERENCE where not applicable, and
        reference_is_bonded (n, 3) bool marking which entries are chemically bonded.
    """
    n = len(neighbors)
    references = np.full((n, 3), UNDEFINED_REFERENCE, dtype=np.int64)
    bonded = np.zeros((n, 3), dtype=bool)

    def best(candidates: Sequence[int], limit: int, exclude: Sequence[int]) -> Optional[int]:
        """Preferred candidate < limit: heavy before hydrogen, non-sp before sp, then latest."""
        allowed = [c for c in candidates if c < limit and c not in exclude]
        if not allowed:
            return None
        return max(allowed, key=lambda c: (not is_hydrogen[c], not is_sp_center[c], c))

    for i in range(1, n):
        ref1 = _largest_earlier(neighbors[i], i, exclude=())
        bonded[i, 0] = ref1 is not None
        if ref1 is None:  # disconnected from all earlier atoms (should not happen for SMILES)
            ref1 = i - 1
        references[i, 0] = ref1
        if i == 1:
            continue

        ref2 = best(neighbors[ref1], i, exclude=(ref1,))
        bonded[i, 1] = ref2 is not None
        if ref2 is None:
            ref2 = _largest_earlier(range(i), i, exclude=(ref1,))
        references[i, 1] = ref2
        if i == 2:
            continue

        # A dihedral needs ref1-ref2-ref3 non-collinear: if ref2 is sp (linear), branch
        # from ref1 instead of continuing the chain through ref2.
        first, second = (neighbors[ref1], neighbors[ref2]) if is_sp_center[ref2] else (neighbors[ref2], neighbors[ref1])
        ref3 = best(first, i, exclude=(ref1, ref2))
        if ref3 is None:
            ref3 = best(second, i, exclude=(ref1, ref2))
        bonded[i, 2] = ref3 is not None
        if ref3 is None:
            ref3 = _largest_earlier(range(i), i, exclude=(ref1, ref2))
        references[i, 2] = ref3

    return references, bonded


def heavy_atom_mol(parsed: ParsedMolecule) -> Chem.Mol:
    """Copy of `parsed.mol` with every explicit hydrogen removed (heavy atom order preserved).

    Uses Chem.RemoveHs rather than deleting atoms by hand: deleting an H that defines
    double-bond stereo (e.g. "[H]/N=C(/N)C") with RWMol.RemoveAtom leaves the bond's
    stereo atoms pointing at a deleted index, and later RDKit calls (conformer embedding,
    stereo perception) can segfault on it. Such stereo cannot be expressed without its H,
    so `removeDefiningBondStereo` drops it cleanly.

    Raises:
        ValueError: if a hydrogen could not be removed (e.g. H2, bridging H).
    """
    params = Chem.RemoveHsParameters()
    params.removeDefiningBondStereo = True
    params.removeWithWedgedBond = True
    params.removeIsotopes = True
    params.removeMapped = True
    params.removeHydrides = True
    params.removeNonimplicit = True
    params.updateExplicitCount = True
    params.showWarnings = False
    mol = Chem.RemoveHs(parsed.mol, params, sanitize=True)
    if any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
        raise ValueError(f"Could not remove all explicit hydrogens from {parsed.string!r}")
    return mol


MAX_RING_BONDS_LEFT = 16  # ring_closure_targets clamps the bond count here (model embedding size - 1)


def ring_closure_targets(parsed: ParsedMolecule, sequence: AtomSequence) -> Tuple[np.ndarray, np.ndarray]:
    """For every atom, the earlier-placed ring atom its ring has to close onto, and how many bonds are left (round 20).

    The Z-matrix places each heavy atom from one bonded reference (ref1), so a ring is built as an open chain and its
    last bond is never placed directly. For heavy atom i with ref1 = p, every ring R of the symmetrized SSSR that holds
    i is walked from i in both directions through atoms placed after i until the first atom placed before i, a; the
    walk gives (number of bonds from i to a, a) unless a == p (the bond the atom is placed from). The target is the
    shortest such walk over all rings and directions: bonds_left 1 means i itself closes a ring onto a. Graph-only, so
    identical at training and inference (decoder_inputs = 3 feeds the target's position in i's frame to the decoder).

    Args:
        parsed: the molecule; sequence: its atom sequence (any atom order).
    Returns:
        (anchor (n_atoms,) int64 sequence index or -1, bonds_left (n_atoms,) int64 in 1..MAX_RING_BONDS_LEFT or 0);
        hydrogens, atoms outside rings and atoms whose ring has nothing placed yet besides ref1 get (-1, 0).
    """
    n = sequence.n_atoms
    anchor = np.full(n, -1, dtype=np.int64)
    bonds_left = np.zeros(n, dtype=np.int64)
    position = {int(m): i for i, m in enumerate(sequence.mol_atom_index[: sequence.n_heavy])}
    rings = [[position[a] for a in ring] for ring in Chem.GetSymmSSSR(parsed.mol)]  # atoms in ring order
    for i in range(1, sequence.n_heavy):
        parent = int(sequence.references[i, 0])
        best = (np.iinfo(np.int64).max, -1)
        for ring in rings:
            if i not in ring:
                continue
            k, size = ring.index(i), len(ring)
            for direction in (1, -1):
                for step in range(1, size):
                    atom = ring[(k + direction * step) % size]
                    if atom < i:
                        if atom != parent and (step, atom) < best:
                            best = (step, atom)
                        break
        if best[1] >= 0:
            bonds_left[i], anchor[i] = min(best[0], MAX_RING_BONDS_LEFT), best[1]
    return anchor, bonds_left


def largest_ring_size(string: str, mode: str) -> int:
    """Atoms in the largest ring of the symmetrized SSSR of the molecule's heavy atoms (0: acyclic; round 20).

    Raises:
        ValueError: unparsable string.
    """
    return max((len(ring) for ring in Chem.GetSymmSSSR(parse_molecule(string, mode).mol)), default=0)


def _largest_ring_job(job: Tuple[str, str]) -> int:
    return largest_ring_size(*job)


def largest_ring_sizes(strings: Sequence[str], mode: str, workers: int = 1) -> np.ndarray:
    """`largest_ring_size` of every string, (n,) int64, with `workers` processes."""
    jobs = [(s, mode) for s in strings]
    if workers > 1:
        import multiprocessing
        with multiprocessing.Pool(workers) as pool:
            return np.array(pool.map(_largest_ring_job, jobs, chunksize=2048), dtype=np.int64)
    return np.array([_largest_ring_job(job) for job in jobs], dtype=np.int64)
