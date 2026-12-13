"""Diagnosis of hard semantic queries: per-query traits, per-category scores, trait comparison."""
import math
from collections import defaultdict

import numpy as np
from PIL import Image

from src.metrics import capped_average_precision, ndcg_at_k, precision_at_k

NAN = float("nan")


def _category_fracs(rec: dict) -> dict[int, float]:
    """Per category: its largest non-crowd box (w*h) as a share of the image area."""
    area = rec["width"] * rec["height"]
    best: dict[int, float] = {}
    for cat, _x, _y, w, h, _seg in rec["boxes"]:
        best[cat] = max(best.get(cat, 0.0), w * h / area)
    return best


def box_traits(rec: dict, query_cats: set[int]) -> dict:
    fracs = _category_fracs(rec)
    area = rec["width"] * rec["height"]
    largest = max((w * h / area for _c, _x, _y, w, h, _s in rec["boxes"]), default=NAN)
    mine = [fracs[c] for c in query_cats if c in fracs]
    return {"largest_box_frac": largest, "smallest_class_frac": min(mine) if mine else NAN,
            "n_objects": len(rec["boxes"])}


def target_box_frac(rec: dict, category: int) -> float:
    return _category_fracs(rec).get(category, NAN)


def is_grayscale(img: Image.Image) -> bool:
    if img.mode in ("L", "LA"):
        return True
    if img.mode != "RGB":
        img = img.convert("RGB")
    a = np.asarray(img)
    return bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())


def tag_hit(tags: list[str], category_names: set[str]) -> bool:
    def norm(t: str) -> str:
        return t.lower().replace("_", " ")
    names = {norm(n) for n in category_names}
    return any(norm(t) in names for t in tags)


def category_freq(gallery: list[dict]) -> dict[int, float]:
    """Share of all gallery records (Holidays included in the denominator) with the category."""
    counts: dict[int, int] = defaultdict(int)
    for r in gallery:
        for c in r.get("categories", []):
            counts[c] += 1
    n = len(gallery)
    return {c: k / n for c, k in counts.items()}


def _mean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.mean(xs)) if xs else NAN


def category_table(rows: list[dict], query_cats: dict[str, set[int]],
                   names: dict[int, str], ap_col: str = "ap@100_capped") -> list[dict]:
    """Per category: queries whose only category it is (single) and every query containing it.
    ap_col is the capped-AP column, f"ap@{eval.capped_ap_k}_capped"."""
    out = []
    for cat in sorted({c for cs in query_cats.values() for c in cs}):
        every = [r for r in rows if cat in query_cats.get(str(r["qid"]), ())]
        single = [r for r in every if len(query_cats[str(r["qid"])]) == 1]
        out.append({"category": cat, "name": names.get(cat, str(cat)),
                    "n_single": len(single),
                    "capped_ap_single": _mean([float(r[ap_col]) for r in single]),
                    "ndcg_single": _mean([float(r["ndcg@10"]) for r in single]),
                    "n_all": len(every),
                    "capped_ap_all": _mean([float(r[ap_col]) for r in every]),
                    "ndcg_all": _mean([float(r["ndcg@10"]) for r in every])})
    return out


def _median(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.median(xs)) if xs else NAN


def compare_traits(rows: list[dict], hard_qids: set[str], columns: list[str]) -> list[dict]:
    out = []
    for col in columns:
        hard = [float(r[col]) for r in rows if str(r["qid"]) in hard_qids]
        allv = [float(r[col]) for r in rows]
        out.append({"trait": col, "hard_mean": _mean(hard), "all_mean": _mean(allv),
                    "hard_median": _median(hard), "all_median": _median(allv)})
    return out


def bottom_qids(rows: list[dict], n: int, ap_col: str = "ap@100_capped") -> set[str]:
    """qids of the n lowest rows by the capped-AP column ap_col (nan sorts last)."""
    def key(r):
        v = float(r[ap_col])
        return (math.isnan(v), v)
    return {str(r["qid"]) for r in sorted(rows, key=key)[:n]}


def probe_scores(ranked_ids: list[int], gallery_cats: dict[int, set[int]], category: int,
                 k: int) -> dict:
    """Scores of one probe photo: binary gain, a gallery image is relevant when it has the
    probe's COCO category. Keys: ap@{k}_capped, p@10, ndcg@10."""
    rel = [category in gallery_cats.get(i, ()) for i in ranked_ids]
    n_rel = sum(category in c for c in gallery_cats.values())
    all_gains = [1.0] * n_rel
    return {f"ap@{k}_capped": capped_average_precision(rel, n_rel, k),
            "p@10": precision_at_k(rel, 10),
            "ndcg@10": ndcg_at_k([float(r) for r in rel], all_gains, 10)}

