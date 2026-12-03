"""Ensemble metrics for fine-tuning on conformer data (DESIGN_finetuning.md §3.5, ideas/10 risks 4-5).

For a fixed set of molecules per data set (validation during training, `evaluate.py ensembles` on the test split),
the model samples 2 x (number of weighted reference conformers) geometries per (molecule, medium) under that medium's
condition (the same count in both media of a pair), and the samples are compared with the reference conformers by
symmetry-aware heavy-atom RMSD (Kabsch, best over the heavy-atom graph automorphisms, `heavy_atom_automorphisms`):

    COV@delta  recall: fraction of weighted reference conformers with a sample within delta (GEOM convention);
               cov_p, precision: fraction of samples within delta of a weighted reference conformer
    MAT        recall: mean over weighted reference conformers of the RMSD to the closest sample; mat_p, precision:
               mean over samples of the RMSD to the closest weighted reference conformer
    TV         total variation between the sampled population (each sample assigned to its closest reference
               conformer of the molecule, if within delta) and the reference Boltzmann weights in the medium;
               COV / MAT cannot see weights (the same conformers exist in every ConfSolv medium), TV can. Even a
               perfect sampler scores ~0.17 at 2 samples per conformer (sampling noise; ~0.085 at 8)
    shift      for molecules evaluated in two media (the pair whose reference populations differ most, among pairs that
               reweight shared conformers, i.e. ConfSolv): TV(sampled population in a, in b) next to TV(reference a,
               reference b). Sampling noise alone gives a medium-blind sampler ~half the reference shift (0.22-0.25 vs
               0.49 on 300 ConfSolv test molecules, round 12), so it cannot show whether the medium is used:
    discrimination  D = TV(s_a, w_b) + TV(s_b, w_a) - TV(s_a, w_a) - TV(s_b, w_b): ~0 for a medium-blind sampler
               (equal sample counts), > 0 when each medium's samples match their own medium's weights better
               (perfect sampler 0.74 on the same molecules). Hessian QM9 has one re-optimised structure per medium
               (no shared conformers): one random medium per molecule, no shift / D
    swap likelihood  sampling-free (round 28): with l_m = teacher-forced log p(conformer | medium m) of each reference
               conformer (`losses.row_log_prob`, all coordinates) and w_m its weight renormalised over the evaluated
               conformers, swap_ll = sum_rows (w_a - w_b)(l_a - l_b): exactly 0 for a medium-blind model, and for a model
               whose density at each conformer is proportional to its weight equal to the Jeffreys divergence
               swap_jeffreys = sum_rows (w_a - w_b)(log w_a - log w_b) (rows with weight in both media). swap_ratio =
               mean swap_ll / mean swap_jeffreys over the molecules (0 blind, 1 perfect; simulated 0.10 at a quarter of the
               log-weight shift, round 28 creator): no sampling noise, so a 64-molecule epoch value resolves effects that
               D (s.d. ~0.015) cannot

One row per molecule (metrics averaged over its media); data-set values are means over molecules. delta = 0.75 A for
drug-like sets (GEOM-drugs, ConfSolv), 0.5 A otherwise (QM9-sized molecules), as in GEOM.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np
import torch

from dataset import InternalCoordsDataset, RaggedInternalCoords, collate_batch
from molecule_graph import heavy_atom_automorphisms
from losses import row_log_prob
from zmatrix import internal_to_cartesian, kabsch_rmsd_matrix

COVERAGE_THRESHOLDS = {"geom_drugs": 0.75, "confsolv": 0.75}  # A; other data sets DEFAULT_COVERAGE_THRESHOLD
DEFAULT_COVERAGE_THRESHOLD = 0.5
MAX_REFERENCES = 32  # reference conformers per (molecule, medium), the largest weights (converters keep <= 30-32)
MAX_AUTOMORPHISMS = 256  # heavy-atom symmetry permutations per molecule (RMSD cost grows linearly)


@dataclass
class EnsembleCase:
    """One validation molecule: its conformer rows and the media it is evaluated in.

    Attributes:
        positions: (R,) positions in the evaluation dataset of the molecule's conformers.
        weights: (R, len(media)) reference weights of those conformers in each evaluated medium.
        media: indices into `RaggedInternalCoords.media_names()` (one or two).
        permutations: (P, n_heavy) heavy-atom automorphisms in sequence order, the identity first.
    """

    positions: np.ndarray
    weights: np.ndarray
    media: List[int]
    permutations: np.ndarray


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """0.5 * sum |p - q| of two vectors normalised to sum 1 (an all-zero vector counts as maximally different)."""
    p_sum, q_sum = p.sum(), q.sum()
    if p_sum <= 0 or q_sum <= 0:
        return 1.0
    return 0.5 * float(np.abs(p / p_sum - q / q_sum).sum())


def select_cases(data: RaggedInternalCoords, rows: np.ndarray, label: str, n_molecules: int, seed: int) -> List[np.ndarray]:
    """Rows of up to `n_molecules` random molecules (fixed by `seed`) of data set `label`, among `rows`.

    Returns:
        one array of data rows (all conformers among `rows`) per molecule; empty for single-structure data sets.
    """
    molecules: List[np.ndarray] = []
    for table in data.tables:
        if table.label != label or not table.is_ensemble:
            continue
        order, starts = table.molecule_groups(rows)
        molecules += [rows[part] for part in np.split(order, starts[1:])] if len(starts) else []
    if not molecules:
        return []
    chosen = np.random.default_rng(seed).permutation(len(molecules))[:n_molecules]
    return [molecules[i] for i in sorted(chosen)]


def main_string_rows(data: RaggedInternalCoords, rows: np.ndarray, position_of: Dict[int, int]) -> np.ndarray:
    """The rows of one molecule that the evaluation dataset kept and that carry its most frequent string.

    A molecule_key (InChIKey) group can hold tautomers or differently perceived bond orders, whose atom orders differ;
    samples are generated from one string and compared in its atom order.

    Args:
        data: loaded data.
        rows: data rows of the molecule (`select_cases`).
        position_of: data row -> dataset position (rows the dataset dropped, e.g. by max_atoms, are absent).
    Returns:
        the kept rows (empty when the dataset kept none); ties between strings go to the first one.
    """
    rows = np.array([r for r in rows if int(r) in position_of], dtype=np.int64)
    if len(rows) == 0:
        return rows
    strings = [data.strings[int(r)] for r in rows]
    most_common = max(dict.fromkeys(strings), key=strings.count)
    return rows[[s == most_common for s in strings]]


def build_cases(data: RaggedInternalCoords, molecules: Sequence[np.ndarray], dataset_rows: np.ndarray,
                seed: int = 0, excluded_media: Sequence[str] = ()) -> List[EnsembleCase]:
    """EnsembleCase per molecule: the two media whose reference populations differ most among the pairs that share a
    weighted conformer, else one medium drawn at random (fixed by `seed`).

    Only the rows with the molecule's most frequent string are kept (`main_string_rows`; 9 352 external groups held
    more than one string, 2026-10-16).

    Args:
        data: loaded data (weights per file).
        molecules: data rows of each molecule (`select_cases`).
        dataset_rows: `InternalCoordsDataset.indices` of the evaluation dataset (rows -> positions).
        seed: medium choice for molecules without such a pair.
        excluded_media: media never chosen (`train.py --holdout_media`: they have no id, so a pair with one would compare
            the null condition, and two would compare null with itself); a molecule weighted only there is skipped.
    """
    rng = np.random.default_rng(seed)
    row_table = data.row_table()
    names = data.media_names()
    position_of = {int(r): p for p, r in enumerate(dataset_rows)}
    cases = []
    for rows in molecules:
        rows = main_string_rows(data, rows, position_of)
        if len(rows) == 0:
            continue
        most_common = data.strings[int(rows[0])]
        table = data.tables[row_table[rows[0]]]
        weights = table.weights[rows - table.start].astype(np.float64)
        valid = np.flatnonzero((weights.sum(axis=0) > 0) & ~np.isin(np.array(table.media), list(excluded_media)))
        if len(valid) == 0:
            continue
        support = weights > 0
        pairs = [ab for ab in combinations(valid.tolist(), 2) if (support[:, ab[0]] & support[:, ab[1]]).any()]
        if pairs:
            chosen = list(max(pairs, key=lambda ab: total_variation(weights[:, ab[0]], weights[:, ab[1]])))
        else:
            chosen = [int(rng.choice(valid))]
        permutations = heavy_atom_automorphisms(most_common, data.mode, data.atom_order, MAX_AUTOMORPHISMS)
        cases.append(EnsembleCase(np.array([position_of[int(r)] for r in rows]), weights[:, chosen],
                                  [names.index(table.media[c]) for c in chosen], permutations))
    return cases


def heavy_cartesian(item: Dict[str, np.ndarray], internal: np.ndarray) -> np.ndarray:
    """Heavy-atom Cartesian coordinates of a Z-matrix in the item's atom order."""
    references = np.where(item["reference_mask"], item["references"], -1)
    return internal_to_cartesian(internal.astype(np.float64), references)[item["atomic_numbers"] != 1]


def symmetric_rmsd_matrix(samples: np.ndarray, references: np.ndarray, permutations: np.ndarray) -> np.ndarray:
    """(S, R) heavy-atom RMSD after superposition, best over the molecule's automorphisms (`EnsembleCase.permutations`)."""
    best = kabsch_rmsd_matrix(samples, references)
    for permutation in permutations[1:]:
        best = np.minimum(best, kabsch_rmsd_matrix(samples, references[:, permutation]))
    return best


def case_metrics(rmsd: np.ndarray, weights: np.ndarray, delta: float) -> Dict[str, object]:
    """COV / MAT (recall and precision) over the references with weight, and the sampled population for TV.

    Args:
        rmsd: (S, R) sample-to-reference RMSD.
        weights: (R,) reference weights in the medium.
        delta: coverage threshold, A.
    Returns:
        {"cov", "mat", "cov_p", "mat_p", "tv", "population" (R,) sampled counts per reference}.
    """
    weighted = weights > 0
    closest = rmsd[:, weighted].min(axis=0)  # per reference
    nearest = rmsd[:, weighted].min(axis=1)  # per sample
    assigned = rmsd.argmin(axis=1)
    within = rmsd[np.arange(len(assigned)), assigned] < delta
    population = np.bincount(assigned[within], minlength=len(weights)).astype(np.float64)
    return {"cov": float((closest < delta).mean()), "mat": float(closest.mean()), "cov_p": float((nearest < delta).mean()),
            "mat_p": float(nearest.mean()), "tv": total_variation(population, weights), "population": population}


def discrimination(populations: Sequence[np.ndarray], weights: np.ndarray) -> float:
    """D = TV(s_a, w_b) + TV(s_b, w_a) - TV(s_a, w_a) - TV(s_b, w_b) for two media (module docstring)."""
    (s_a, s_b), (w_a, w_b) = populations, (weights[:, 0], weights[:, 1])
    return (total_variation(s_a, w_b) + total_variation(s_b, w_a)
            - total_variation(s_a, w_a) - total_variation(s_b, w_b))


def swap_likelihood(log_likelihoods: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """(swap_ll, swap_jeffreys) of one molecule in two media (module docstring).

    Args:
        log_likelihoods: (R, 2) teacher-forced log p(conformer | medium) under each medium.
        weights: (R, 2) reference weights, renormalised here per medium (the evaluated conformers can be a subset).
    """
    w = weights / weights.sum(axis=0, keepdims=True)
    difference = w[:, 0] - w[:, 1]
    both = (w > 0).all(axis=1)
    return (float((difference * (log_likelihoods[:, 0] - log_likelihoods[:, 1])).sum()),
            float((difference[both] * np.log(w[both, 0] / w[both, 1])).sum()))


@torch.no_grad()
def conformer_log_likelihoods(model, items: Sequence[Dict[str, np.ndarray]], pad_id: int, device: torch.device, bf16: bool,
                              max_rows: int = 256) -> np.ndarray:
    """(len(items),) teacher-forced log p(conformer | the item's condition), `losses.row_log_prob`."""
    out = []
    for start in range(0, len(items), max_rows):
        batch = {k: v.to(device) for k, v in collate_batch(list(items[start:start + max_rows]), pad_id).items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            prediction = model(batch)
        out.append(row_log_prob(prediction, batch["internal_coords"], batch["coord_mask"]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


@torch.no_grad()
def sample_heavy_geometries(model, template: Dict[str, np.ndarray], n_samples: int, pad_id: int, device: torch.device,
                            bf16: bool, generator: torch.Generator, temperature: float = 1.0, max_rows: int = 256) -> np.ndarray:
    """(n_samples, heavy atoms, 3) Cartesian heavy-atom geometries sampled from one dataset item (its string and condition).

    Args:
        model: the plain model (with `generate`).
        template: dataset item; only its inputs (string, graph, condition) matter.
        n_samples: geometries to draw (> 0).
        pad_id: tokenizer padding id.
        device, bf16: generation device and autocast.
        generator: torch generator on `device` (consumed in order, so a fixed seed gives fixed samples).
        temperature: sampling temperature (`model.generate`).
        max_rows: generated rows per `generate` call.
    """
    samples = []
    for start in range(0, n_samples, max_rows):
        n = min(max_rows, n_samples - start)
        batch = {k: v.to(device) for k, v in collate_batch([template] * n, pad_id).items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            generated = model.generate(batch, decoding="sample", temperature=temperature, generator=generator).float().cpu().numpy()
        samples += [heavy_cartesian(template, z[: len(template["atomic_numbers"])]) for z in generated]
    return np.stack(samples)


ENSEMBLE_METRICS = ("cov", "mat", "cov_p", "mat_p", "tv", "shift_sampled", "shift_reference", "discrimination",
                    "swap_ll", "swap_jeffreys")
HIGHER_IS_BETTER = ("cov", "cov_p", "discrimination", "swap_ll")
NO_DIRECTION = ("shift_sampled", "shift_reference", "swap_jeffreys")  # judged against each other, not "lower is better"


@torch.no_grad()
def ensemble_rows(model, dataset: InternalCoordsDataset, cases: Sequence[EnsembleCase], delta: float, device: torch.device,
                  bf16: bool, seed: int, rank: int = 0, world_size: int = 1, max_rows: int = 256,
                  temperature: float = 1.0) -> List[Dict[str, object]]:
    """One row of metrics per case of this rank's share (cases[rank::world_size]).

    Each case samples with its own generator (seed + case index), so the result does not depend on the number of
    ranks. An unconditioned model (dataset without `condition`) samples the same distribution in every medium.

    Args:
        model: the plain model (with `generate`).
        dataset: evaluation dataset; with `condition`, items carry the case's medium and their file's source.
        cases: from `build_cases` (positions into `dataset`).
        delta: coverage threshold, A.
        device, bf16: generation device and autocast.
        seed: base sampling seed (same every epoch, so epochs are comparable).
        rank, world_size: share of the cases.
        max_rows: generated rows per `generate` call.
        temperature: sampling temperature (`model.generate`; 1.0 in training).
    Returns:
        rows {"index" (data row of the first conformer), "string", "media", "n_references", ENSEMBLE_METRICS present}.
    """
    model.eval()  # deterministic dropout-free sampling whatever state the caller left the model in
    names = dataset.data.media_names()
    rows = []
    for index in range(rank, len(cases), world_size):
        case = cases[index]
        generator = torch.Generator(device=device).manual_seed(seed + index)
        if len(case.positions) > MAX_REFERENCES:  # keep the most populated conformers
            top = np.argsort(-case.weights.max(axis=1), kind="stable")[:MAX_REFERENCES]
            case = EnsembleCase(case.positions[top], case.weights[top], case.media, case.permutations)
        items = [dataset[int(p)] for p in case.positions]
        references = np.stack([heavy_cartesian(it, it["internal_coords"]) for it in items])
        n_samples = 2 * int((case.weights > 0).sum(axis=0).max())  # equal in both media (discrimination)
        per_medium, populations = [], []
        for column, medium in enumerate(case.media):
            template = dataset[(int(case.positions[0]), medium)]
            samples = sample_heavy_geometries(model, template, n_samples, dataset.tokenizer.pad_id, device, bf16, generator,
                                              temperature, max_rows)
            rmsd = symmetric_rmsd_matrix(samples, references, case.permutations)
            metrics = case_metrics(rmsd, case.weights[:, column], delta)
            populations.append(metrics.pop("population"))
            per_medium.append(metrics)
        row: Dict[str, object] = {"index": int(dataset.indices[case.positions[0]]), "string": dataset.data.strings[int(dataset.indices[case.positions[0]])],
                                  "media": [names[m] for m in case.media], "n_references": int(len(case.positions))}
        row.update({key: float(np.mean([m[key] for m in per_medium])) for key in per_medium[0]})
        if len(case.media) == 2:
            row["shift_sampled"] = total_variation(*populations)
            row["shift_reference"] = total_variation(case.weights[:, 0], case.weights[:, 1])
            row["discrimination"] = discrimination(populations, case.weights)
            log_likelihoods = np.stack([conformer_log_likelihoods(model, [dataset[(int(p), medium)] for p in case.positions],
                                                                  dataset.tokenizer.pad_id, device, bf16, max_rows)
                                        for medium in case.media], axis=1)
            if (case.weights.sum(axis=0) > 0).all():  # both media keep weight among the evaluated conformers
                row["swap_ll"], row["swap_jeffreys"] = swap_likelihood(log_likelihoods, case.weights)
        rows.append(row)
    return rows


def sum_rows(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """{"<metric>_sum", "<metric>_n"} over rows (for an all-reduce across ranks) and "n_molecules"."""
    sums = {f"{m}_{part}": 0.0 for m in ENSEMBLE_METRICS for part in ("sum", "n")}
    for row in rows:
        for metric in ENSEMBLE_METRICS:
            if metric in row:
                sums[f"{metric}_sum"] += float(row[metric])
                sums[f"{metric}_n"] += 1.0
    sums["n_molecules"] = float(len(rows))
    return sums


def ensemble_sums(model, dataset: InternalCoordsDataset, cases: Sequence[EnsembleCase], delta: float, device: torch.device,
                  bf16: bool, seed: int, rank: int = 0, world_size: int = 1) -> Dict[str, float]:
    """`sum_rows` of this rank's `ensemble_rows` (training: summed over ranks, then `finalize_ensemble_sums`)."""
    return sum_rows(ensemble_rows(model, dataset, cases, delta, device, bf16, seed, rank, world_size))


def finalize_ensemble_sums(sums: Dict[str, float]) -> Dict[str, float]:
    """Means over molecules of the summed `sum_rows` of all ranks (metrics without any value are left out), and
    swap_ratio = mean swap_ll / mean swap_jeffreys."""
    result = {m: sums[f"{m}_sum"] / sums[f"{m}_n"] for m in ENSEMBLE_METRICS if sums[f"{m}_n"] > 0}
    if result.get("swap_jeffreys", 0.0) > 0:
        result["swap_ratio"] = result["swap_ll"] / result["swap_jeffreys"]
    result["n_molecules"] = sums["n_molecules"]
    return result


def coverage_threshold(label: str) -> float:
    """COV threshold delta (A) of a data set label."""
    return COVERAGE_THRESHOLDS.get(label, DEFAULT_COVERAGE_THRESHOLD)


def ensemble_eval_sets(data: RaggedInternalCoords, val_rows: np.ndarray, n_molecules: int, seed: int,
                       make_dataset, excluded_media: Sequence[str] = ()) -> Dict[str, tuple]:
    """Per ensemble data set: (evaluation dataset, cases, delta) for `ensemble_rows`.

    Args:
        data: loaded data.
        val_rows: data rows to pick molecules from (training: validation split; evaluate.py: test split).
        n_molecules: molecules per data set (0: none).
        seed: molecule selection seed.
        make_dataset: rows -> InternalCoordsDataset with the model's condition (train.py's factory).
        excluded_media: media no case is evaluated in (`build_cases`).
    """
    sets: Dict[str, tuple] = {}
    if n_molecules <= 0:
        return sets
    for label in data.dataset_labels():
        molecules = select_cases(data, val_rows, label, n_molecules, seed)
        if not molecules:
            continue
        dataset = make_dataset(np.concatenate(molecules))
        cases = build_cases(data, molecules, dataset.indices, seed, excluded_media)
        if cases:
            sets[label] = (dataset, cases, coverage_threshold(label))
    return sets


def ensemble_record(results: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Flat training-log keys `ens_<label>_<metric>`."""
    return {f"ens_{label}_{key}": value for label, metrics in results.items() for key, value in metrics.items()}
