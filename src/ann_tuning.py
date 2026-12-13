"""IVF-PQ tuning: sweep nprobe / m / refine k_factor on the real gallery and pick one setting.

The index is built once per (m, refine) and nprobe / k_factor are changed at search time, so one
build serves a whole row group. Latency is one query per search call at the evaluation depth, on
whatever thread count the caller set (scripts/tune_ivfpq.py: one thread, as 05_evaluate.py).
"""
import tempfile
import time
from pathlib import Path

import numpy as np

from src.evaluate import recall_loss
from src.index import FaissANNIndex, index_size_bytes


def sweep_grid(cfg: dict, refine: bool) -> list[dict]:
    """Every (m, nprobe) without refine, plus every (m, nprobe, k_factor) when refine is asked."""
    sec = cfg["ann_tuning"]
    rows = [{"m": m, "nprobe": p, "refine_k_factor": None}
            for m in sec["m"] for p in sec["nprobe"]]
    if refine:
        rows += [{"m": m, "nprobe": p, "refine_k_factor": k}
                 for m in sec["m"] for p in sec["nprobe"] for k in sec["refine_k_factor"]]
    return rows


def build_setting(vectors: np.ndarray, ids: np.ndarray, params: dict) -> tuple[FaissANNIndex, float, float]:
    """(IVF-PQ index, build seconds, size in MiB when saved)."""
    t0 = time.perf_counter()
    index = FaissANNIndex.build(vectors, ids, "ivfpq", params)
    build_s = time.perf_counter() - t0
    return index, build_s, saved_mb(index)


def saved_mb(index) -> float:
    """Size on disk of a saved index (a temp folder; FAISS cannot write to non-ASCII paths)."""
    with tempfile.TemporaryDirectory() as tmp:
        index.save(Path(tmp))
        return index_size_bytes(Path(tmp)) / 2**20


def measure(index, queries: np.ndarray, exact_top10, depth: int) -> dict:
    """recall_loss@10 against exact_top10 (one id list per query) and per-query latency."""
    losses, times = [], []
    for q, exact in zip(queries, exact_top10):
        t0 = time.perf_counter()
        _, ids = index.search(q[None], depth)
        times.append((time.perf_counter() - t0) * 1e3)
        losses.append(recall_loss([int(i) for i in ids[0][:10]], [int(i) for i in exact[:10]]))
    return {"recall_loss@10": float(np.mean(losses)),
            "latency_median_ms": float(np.median(times)),
            "latency_p95_ms": float(np.percentile(times, 95))}


def evaluate_setting(vectors, ids, queries, exact_top10, params: dict, depth: int) -> dict:
    """Build one IVF-PQ setting and measure it: recall_loss@10, latency median / p95 (ms), index
    size (MiB), build time (s)."""
    index, build_s, index_mb = build_setting(vectors, ids, params)
    return {**measure(index, queries, exact_top10, depth), "index_mb": index_mb,
            "build_s": build_s}


def set_search_params(index: FaissANNIndex, nprobe: int, k_factor: int | None = None) -> None:
    """Change nprobe (and the refine k_factor of a refined index) without rebuilding."""
    index.params["nprobe"] = int(nprobe)
    if k_factor:
        index.params["refine_k_factor"] = k_factor
    index._apply_search_params()


def choose_setting(rows: list[dict], bar: float, flat_median_ms: float) -> tuple[dict, str]:
    """Rows within the recall bar and faster than flat; unrefined first (lowest median latency),
    else the smallest refine k_factor (ties by latency); nothing qualifies: the lowest loss."""
    ok = [r for r in rows if r["recall_loss@10"] <= bar and r["latency_median_ms"] < flat_median_ms]
    plain = [r for r in ok if not r.get("refine_k_factor")]
    if plain:
        return (min(plain, key=lambda r: r["latency_median_ms"]),
                f"fastest unrefined setting with recall_loss@10 <= bar {bar} and faster than flat")
    if ok:
        return (min(ok, key=lambda r: (r["refine_k_factor"], r["latency_median_ms"])),
                f"smallest refine k_factor with recall_loss@10 <= bar {bar} and faster than flat")
    return min(rows, key=lambda r: r["recall_loss@10"]), "no setting met the bar"
