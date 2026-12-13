"""IVF-PQ sweep on the real gallery (nprobe x m, optionally refine k_factor).

    python scripts/tune_ivfpq.py --models clip siglip dinov2
    python scripts/tune_ivfpq.py --models clip --refine     # also the refine k_factor rows
    python scripts/tune_ivfpq.py --models clip --limit 20 --out /tmp/dry.csv

Queries are the 05_evaluate.py sets (semantic for clip / siglip, edited gallery images for
dinov2; ann_tuning.models), embedded once per model exactly as SearchEngine.search does. Flat top
10 and flat latency are measured once. Writes ann_tuning.out, merged by row key, and prints the
chosen setting per model. Search runs on one CPU thread.
"""
import argparse
import csv
from pathlib import Path

import _bootstrap  # noqa: F401
import faiss
import numpy as np

from src.ann_tuning import (build_setting, choose_setting, measure, saved_mb, set_search_params,
                            sweep_grid)
from src.config import ROOT, load_config, resolve_path
from src.data import read_manifest
from src.evaluate import semantic_items, similar_items
from src.index import FlatIndex, index_params
from src.pipeline import SearchEngine
from src.preprocess import preprocess

COLUMNS = ["model", "m", "nbits", "nlist", "nprobe", "refine_k_factor", "recall_loss@10",
           "latency_median_ms", "latency_p95_ms", "index_mb", "build_s", "n_queries"]
KEY = ("model", "m", "nbits", "nlist", "nprobe", "refine_k_factor")


def query_items(cfg: dict, task: str):
    root = resolve_path(cfg, "data")
    gallery = read_manifest(root / "gallery.json")
    if task == "semantic":
        queries = read_manifest(root / "queries_semantic.json")
        return semantic_items(queries, gallery, root / "val2017",
                              cfg["eval"]["semantic_binary_threshold"])
    return similar_items(gallery, root / "train2017", cfg, cfg["data"]["similar_queries"])[0]


def embed_queries(engine, rep: str, items, max_side: int) -> np.ndarray:
    encoder = engine.encoder(rep)  # model load before anything is timed
    return np.concatenate([encoder.encode([preprocess(q.image(), max_side, None)])
                           for q in items]).astype(np.float32)


def fmt(v) -> str:
    if v is None:
        return ""
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def merge_csv(path, rows: list[dict]) -> None:
    old = []
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            old = list(csv.DictReader(f))
    new = [{c: fmt(r.get(c)) for c in COLUMNS} for r in rows]
    fresh = {tuple(r[k] for k in KEY) for r in new}
    kept = [r for r in old if tuple(r.get(k, "") for k in KEY) not in fresh]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(kept + new)


def tune_model(cfg, engine, rep: str, task: str, refine: bool, limit: int | None) -> list[dict]:
    depth = cfg["search"]["eval_depth"]
    cache = resolve_path(cfg, "cache") / rep
    vectors, ids = np.load(cache / "vectors.npy"), np.load(cache / "ids.npy")
    items = query_items(cfg, task)[:limit]
    queries = embed_queries(engine, rep, items, cfg["preprocess"]["max_side"])
    flat = FlatIndex.build(vectors, ids, "ip")
    exact = [list(map(int, r)) for r in flat.search(queries, 10)[1]]
    n = len(queries)
    out = [{"model": rep, **measure(flat, queries, exact, depth), "index_mb": saved_mb(flat),
            "n_queries": n}]
    flat_ms = out[0]["latency_median_ms"]
    print(f"{rep}: flat median {flat_ms:.2f} ms over {n} queries", flush=True)
    base = index_params(cfg, "ivfpq", rep)
    built = {}  # (m, refined) -> (index, build_s, index_mb)
    for g in sweep_grid(cfg, refine):
        refined = bool(g["refine_k_factor"])
        if (g["m"], refined) not in built:
            params = {**base, "m": g["m"], "nprobe": g["nprobe"],
                      "refine_k_factor": cfg["ann_tuning"]["refine_k_factor"][0] if refined
                      else None}
            built[(g["m"], refined)] = build_setting(vectors, ids, params)
        index, build_s, mb = built[(g["m"], refined)]
        set_search_params(index, g["nprobe"], g["refine_k_factor"])
        row = {"model": rep, "m": g["m"], "nbits": index.params["nbits"],
               "nlist": index.params["nlist"], "nprobe": g["nprobe"],
               "refine_k_factor": g["refine_k_factor"], **measure(index, queries, exact, depth),
               "index_mb": mb, "build_s": build_s, "n_queries": n}
        out.append(row)
        print(f"  m={g['m']} nprobe={g['nprobe']} k={g['refine_k_factor']}: "
              f"loss {row['recall_loss@10']:.3f}, median {row['latency_median_ms']:.2f} ms",
              flush=True)
    return out


def main():
    cfg = load_config()
    sec = cfg["ann_tuning"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(sec["models"]), choices=list(sec["models"]))
    ap.add_argument("--refine", action="store_true", help="also sweep the refine k_factor")
    ap.add_argument("--limit", type=int, help="use only the first N queries (default: all)")
    ap.add_argument("--out", default=None, help=f"CSV path (default {sec['out']})")
    args = ap.parse_args()
    faiss.omp_set_num_threads(1)  # latency on one CPU thread, as 05_evaluate.py
    out = Path(args.out) if args.out else ROOT / sec["out"]
    engine = SearchEngine.from_cache(cfg, args.models)
    for rep in args.models:
        rows = tune_model(cfg, engine, rep, sec["models"][rep], args.refine, args.limit)
        merge_csv(out, rows)
        best, reason = choose_setting(rows[1:], sec["bar"], rows[0]["latency_median_ms"])
        print(f"{rep}: choice m={best['m']} nprobe={best['nprobe']} "
              f"refine_k_factor={best['refine_k_factor']} "
              f"(loss {best['recall_loss@10']:.3f}, {best['latency_median_ms']:.2f} ms): {reason}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
