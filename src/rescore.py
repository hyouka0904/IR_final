"""Re-score saved TREC runs with the capped AP and P@10 columns, without searching again.

Also holds the summary / CSV helpers that 05_evaluate.py and the re-scorer share.
"""
import csv
import math
from pathlib import Path

from src.evaluate import check_capped_depth, per_query_sort_key
from src.metrics import capped_average_precision, mean_ignore_nan, precision_at_k
from src.trec import TREC_REL_LEVEL, read_relevant, read_run

SETS = ("semantic", "box", "box_full", "similar", "holidays", "phone")
NAN = float("nan")


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def update_summary(path, new_rows):
    """Merge rows into summary.csv by (task, config); the other rows are kept."""
    path = Path(path)
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    for r in rows:  # rows written before configurations existed
        r.setdefault("config", r["representation"])
        r["config"] = r["config"] or r["representation"]
    keys = {(r["task"], r["config"]) for r in new_rows}
    rows = [r for r in rows if (r["task"], r["config"]) not in keys] + new_rows
    rows.sort(key=lambda r: (SETS.index(r["task"]) if r["task"] in SETS else 99, r["config"]))
    write_csv(path, rows)


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else str(v)


def rescore_rows(rows: list[dict], run: dict[str, list[int]], relevant: dict[str, set[int]],
                 k: int) -> list[dict]:
    """Copies of rows with ap@k_capped and p@10 set from the saved run; nothing else changes.
    A query without relevant documents (absent from relevant) gets nan AP, as in evaluation."""
    out = []
    for r in rows:
        qid = str(r["qid"])
        rel_docs = relevant.get(qid, set())
        rel = [d in rel_docs for d in run.get(qid, [])]
        # same as evaluation: capped AP is nan without relevant documents, P@10 is then 0
        ap = capped_average_precision(rel, len(rel_docs), k)
        p10 = precision_at_k(rel, 10)
        out.append({**r, f"ap@{k}_capped": ap, "p@10": p10})
    return out


def _qrels_for(results: Path, task: str) -> tuple[Path, int]:
    if task == "semantic":
        return results / "runs" / "semantic.qrels", TREC_REL_LEVEL
    if task in ("box", "box_full"):
        return results / "runs" / "box.qrels", 1
    return results / "phone" / "qrels.txt", 1  # evaluate_phone: grade >= 1 is relevant


def rescore_results(results: Path, cfg: dict, gallery_ids: set[int] | None = None) -> list[str]:
    """Fill map@K_capped and p@10 in results/summary.csv (and per-query CSVs) for the graded
    sets from results/runs, leaving every other value as it was. Phone judgments of photos
    outside gallery_ids (when given) are dropped, as evaluate_phone ignores them."""
    results = Path(results)
    k = check_capped_depth(cfg)
    with open(results / "summary.csv", newline="", encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    log, updated, runs_cache = [], [], {}
    for row in summary:
        task = row["task"]
        if task not in ("semantic", "box", "box_full", "phone"):
            continue
        config = row.get("config") or row["representation"]
        name = f"{task} {config}"
        run_path = results / "runs" / f"{task}_{config}.run"
        qrels_path, min_grade = _qrels_for(results, task)
        pq_path = results / "per_query" / f"{task}_{config}.csv"
        missing = [what for what, p in (("run file", run_path), ("qrels", qrels_path),
                                        ("per-query csv", pq_path)) if not p.exists()]
        if missing:
            log.append(f"skip {name}: no {missing[0]}")
            continue
        if (qrels_path, min_grade) not in runs_cache:
            relevant = read_relevant(qrels_path, min_grade)
            if task == "phone" and gallery_ids is not None:
                relevant = {q: docs & gallery_ids for q, docs in relevant.items()}
            runs_cache[(qrels_path, min_grade)] = relevant
        with open(pq_path, newline="", encoding="utf-8") as f:
            pq_rows = list(csv.DictReader(f))
        scored = rescore_rows(pq_rows, read_run(run_path), runs_cache[(qrels_path, min_grade)], k)
        scored.sort(key=per_query_sort_key)
        write_csv(pq_path, scored)
        map_capped, _ = mean_ignore_nan([r[f"ap@{k}_capped"] for r in scored])
        p10, _ = mean_ignore_nan([r["p@10"] for r in scored])
        updated.append({**row, f"map@{k}_capped": fmt(map_capped), "p@10": fmt(p10)})
        log.append(f"rescored {name}: map@{k}_capped={fmt(map_capped)} p@10={fmt(p10)}")
    if updated:
        update_summary(results / "summary.csv", updated)
    return log
