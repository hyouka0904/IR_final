"""Retrieval metrics. Values follow trec_eval conventions; nan marks a query
without relevant documents, which trec_eval would skip."""
import math
from collections.abc import Sequence

import numpy as np


def semantic_gains(query_cats: set[int], gallery_cats: list[set[int]]) -> np.ndarray:
    """gain_i = share of the query's categories that gallery image i also has."""
    if not query_cats:
        return np.zeros(len(gallery_cats), dtype=np.float64)
    n = len(query_cats)
    return np.array([len(query_cats & g) / n for g in gallery_cats], dtype=np.float64)


def _dcg(gains: Sequence[float]) -> float:
    return float(sum(g / math.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked_gains: Sequence[float], all_gains: Sequence[float], k: int) -> float:
    ideal = _dcg(sorted(all_gains, reverse=True)[:k])
    if ideal == 0:
        return float("nan")
    return _dcg(list(ranked_gains)[:k]) / ideal


def average_precision(ranked_rel: Sequence[bool], n_relevant: int) -> float:
    if n_relevant == 0:
        return float("nan")
    hits, total = 0, 0.0
    for i, rel in enumerate(ranked_rel):
        if rel:
            hits += 1
            total += hits / (i + 1)
    return total / n_relevant


def capped_average_precision(ranked_rel: Sequence[bool], n_relevant: int, k: int) -> float:
    """AP over the top k ranks divided by min(n_relevant, k), so a perfect top k scores 1.0 even
    when n_relevant > k. Unlike trec_eval's map, which divides by n_relevant even with `-M k`.
    Ranks missing from a short ranking are misses; nan when there is no relevant image."""
    if n_relevant == 0:
        return float("nan")
    hits, total = 0, 0.0
    for i, rel in enumerate(list(ranked_rel)[:k]):
        if rel:
            hits += 1
            total += hits / (i + 1)
    return total / min(n_relevant, k)


def precision_at_k(ranked_rel: Sequence[bool], k: int) -> float:
    """Share of the top k ranks that are relevant; a short ranking still divides by k
    (trec_eval's P_k)."""
    return sum(1 for rel in list(ranked_rel)[:k] if rel) / k


def recall_at_k(ranked_ids: Sequence[int], target_id: int, k: int) -> float:
    return 1.0 if target_id in list(ranked_ids)[:k] else 0.0


def reciprocal_rank(ranked_ids: Sequence[int], target_id: int) -> float:
    for i, d in enumerate(ranked_ids):
        if d == target_id:
            return 1.0 / (i + 1)
    return 0.0


def mean_ignore_nan(values: Sequence[float]) -> tuple[float, int]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    skipped = int(arr.size - finite.size)
    return (float(finite.mean()) if finite.size else float("nan")), skipped


def cohen_kappa(a: Sequence, b: Sequence, weights: str | None = None) -> float:
    """Agreement of two judges beyond chance. weights=None is Cohen's kappa; "linear" weights
    disagreements by distance (suits the 0/1/2 grades)."""
    a, b = np.asarray(a), np.asarray(b)
    labels = np.union1d(a, b)
    n = len(labels)
    pos = {v: i for i, v in enumerate(labels)}
    obs = np.zeros((n, n))
    for x, y in zip(a, b):
        obs[pos[x], pos[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    if weights is None:
        w = 1 - np.eye(n)
    elif weights == "linear":
        idx = np.arange(n)
        w = np.abs(idx[:, None] - idx[None, :]) / max(n - 1, 1)
    else:
        raise ValueError(f"weights must be None or 'linear', got {weights!r}")
    denom = (w * exp).sum()
    return 1.0 if denom == 0 else float(1 - (w * obs).sum() / denom)
