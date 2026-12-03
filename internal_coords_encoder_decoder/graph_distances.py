"""Hop-distance matrices of molecular graphs, for graph-aware attention biases.

A hop matrix holds, for every atom pair (i, j), the shortest-path distance in bonds, capped:

    0                 i == j
    1 .. max_hop      shortest path of that many bonds (1: bonded, 2: angle, 3: dihedral partners)
    max_hop + 1       connected, but farther than max_hop bonds
    HOP_DISCONNECTED  different fragments (e.g. "[Na+].[Cl-]") or a graph without bonds
    HOP_NOT_ATOM      row or column is not an atom: non-atom tokens (<bos>, "(", "=", ring digits,
                      [Branch1], ...) at the token level, and padding in batched matrices

The entries are mutually exclusive classes (one bucket per pair), so a model can learn one bias per
class. Raw adjacency powers do not have this property: A^k counts walks, which includes back-and-forth
walks (A^2 has the degree on its diagonal, A^3 is nonzero for every bonded pair) and ring walks (in
cyclopropane every bonded pair is also connected by a 2-walk).

`hop_matrix_bfs` computes one molecule's matrix by depth-limited breadth-first search (NumPy/CPU). A batched
construction from thresholded adjacency powers gave identical matrices and was removed on 2026-10-12: precomputed
int8 matrices cost ~0.1 % of a training step to copy, on-the-fly GPU powers ~5 % (job 22590536, CHANGELOG).

Graphs (neighbour lists, indices 0..n-1):
    string_graph(parsed)   atoms of the SMILES/SELFIES string (atom tokens, explicit [H] included);
                           index k is the k-th atom token, at token position parsed.atom_token_positions[k].
    AtomSequence.neighbors decoder atom sequence (heavy atoms + all hydrogens, generation order).

`token_hop_matrix` scatters atom-level matrices into the (padded) token grid of the encoder;
`molecule_hop_matrices` gives both matrices of one molecule as the dataset and inference feed them to
the model (model.GraphAttentionBias).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from molecule_graph import AtomSequence, ParsedMolecule
from tokenizers import SequenceTokenizer

HOP_DISCONNECTED = -1
HOP_NOT_ATOM = -2
DEFAULT_MAX_HOP = 5
_MAX_SUPPORTED_HOP = 126  # max_hop + 1 must fit into int8

Neighbors = Sequence[Sequence[int]]


def _check_max_hop(max_hop: int) -> None:
    if not 1 <= int(max_hop) <= _MAX_SUPPORTED_HOP:
        raise ValueError(f"max_hop must be in 1..{_MAX_SUPPORTED_HOP}, got {max_hop}")


def validate_neighbors(neighbors: Neighbors) -> None:
    """Check that neighbour lists describe a simple undirected graph.

    Raises:
        ValueError: index out of range, self-loop, or an edge listed in one direction only.
    """
    n = len(neighbors)
    for i, adjacent in enumerate(neighbors):
        for j in adjacent:
            if not 0 <= j < n:
                raise ValueError(f"neighbour {j} of atom {i} out of range 0..{n - 1}")
            if j == i:
                raise ValueError(f"self-loop at atom {i}")
            if i not in neighbors[j]:
                raise ValueError(f"edge {i}-{j} listed in one direction only")


def string_graph(parsed: ParsedMolecule) -> List[List[int]]:
    """Bond graph over the atoms written in the string (one node per atom token).

    Node k is RDKit atom k, i.e. the k-th atom token; explicit "[H]" atoms are nodes, implicit and
    bracket hydrogens ("[NH2+]") are not. Derived from the string alone.
    """
    neighbors: List[List[int]] = [[] for _ in range(parsed.mol.GetNumAtoms())]
    for bond in parsed.mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        neighbors[a].append(b)
        neighbors[b].append(a)
    return [sorted(adjacent) for adjacent in neighbors]


def _component_labels(neighbors: Neighbors) -> np.ndarray:
    """Connected-component label of every node (iterative depth-first search)."""
    n = len(neighbors)
    labels = np.full(n, -1, dtype=np.int64)
    for start in range(n):
        if labels[start] >= 0:
            continue
        labels[start] = start
        stack = [start]
        while stack:
            u = stack.pop()
            for v in neighbors[u]:
                if labels[v] < 0:
                    labels[v] = start
                    stack.append(v)
    return labels


def hop_matrix_bfs(neighbors: Neighbors, max_hop: int = DEFAULT_MAX_HOP) -> np.ndarray:
    """Capped hop-distance matrix of one graph by depth-limited breadth-first search.

    Every node starts a search that stops after `max_hop` levels; connected pairs not reached by then
    get `max_hop + 1` (connectivity from one component labelling), the rest HOP_DISCONNECTED.
    Cost O(n * edges within max_hop), independent of the graph diameter.

    Args:
        neighbors: bonded neighbours per node.
        max_hop: largest distance kept exactly (1..126).
    Returns:
        (n, n) int8 matrix, codes in the module docstring.
    Raises:
        ValueError: invalid graph or max_hop.
    """
    _check_max_hop(max_hop)
    validate_neighbors(neighbors)
    n = len(neighbors)
    labels = _component_labels(neighbors)
    hops = np.where(labels[:, None] == labels[None, :], max_hop + 1, HOP_DISCONNECTED).astype(np.int8)
    for source in range(n):
        row = hops[source]
        row[source] = 0
        seen = {source}
        frontier = [source]
        for depth in range(1, max_hop + 1):
            next_frontier = []
            for u in frontier:
                for v in neighbors[u]:
                    if v not in seen:
                        seen.add(v)
                        row[v] = depth
                        next_frontier.append(v)
            if not next_frontier:
                break
            frontier = next_frontier
    return hops


def token_hop_matrix(atom_hops: torch.Tensor, atom_token_index: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Scatter atom-level hop matrices into the token grid; all other entries are HOP_NOT_ATOM.

    Args:
        atom_hops: (B, n, n) int8 atom-level matrices (HOP_NOT_ATOM at padded atoms).
        atom_token_index: (B, n) int64 token position of each atom in the encoder input (callers add
            the <bos> offset), -1 at padded atoms.
        n_tokens: padded token length L.
    Returns:
        (B, L, L) int8.
    Raises:
        ValueError: shape mismatch, or a token index >= n_tokens.
    """
    batch, n = atom_token_index.shape
    if atom_hops.shape != (batch, n, n):
        raise ValueError(f"atom_hops must be {(batch, n, n)}, got {tuple(atom_hops.shape)}")
    if atom_token_index.numel() and int(atom_token_index.max()) >= n_tokens:
        raise ValueError(f"token index {int(atom_token_index.max())} >= n_tokens={n_tokens}")
    tokens = torch.full((batch, n_tokens, n_tokens), HOP_NOT_ATOM, dtype=torch.int8, device=atom_hops.device)
    valid = atom_token_index >= 0
    b, i, j = torch.nonzero(valid[:, :, None] & valid[:, None, :], as_tuple=True)
    tokens[b, atom_token_index[b, i], atom_token_index[b, j]] = atom_hops[b, i, j]
    return tokens


def molecule_hop_matrices(
    parsed: ParsedMolecule, sequence: AtomSequence, max_hop: int, n_atoms: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Encoder and decoder hop matrices of one molecule (BFS).

    Args:
        parsed: the string, parsed (`molecule_graph.parse_molecule`).
        sequence: the decoder atom sequence of the same molecule.
        max_hop: largest distance kept exactly.
        n_atoms: keep only the first n_atoms sequence atoms (the heavy-atom prefix with
            --exclude_hydrogens; exact, since hydrogens are leaves and never lie on a heavy-heavy path).
    Returns:
        token_hops (T + 2, T + 2) int8, indexed like the encoded ids `<bos> tokens <eos>`;
        atom_hops (n_atoms, n_atoms) int8.
    """
    string_hops = torch.from_numpy(hop_matrix_bfs(string_graph(parsed), max_hop))[None]
    index = torch.from_numpy(parsed.atom_token_positions + SequenceTokenizer.BOS_OFFSET)[None]
    token_hops = token_hop_matrix(string_hops, index, len(parsed.tokens) + 2)[0].numpy()
    n = sequence.n_atoms if n_atoms is None else n_atoms
    return token_hops, hop_matrix_bfs(sequence.neighbors, max_hop)[:n, :n]
