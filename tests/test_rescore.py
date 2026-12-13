import csv
import math

import pytest

from src.rescore import read_relevant, read_run, rescore_results, rescore_rows
from src.trec import write_qrels, write_run
from tests.test_evaluate import GALLERY, _query, setup  # noqa: F401  (setup is a fixture)
from src.config import load_config
from src.evaluate import evaluate_semantic, write_semantic_qrels


def test_read_run_orders_by_rank(tmp_path):
    p = tmp_path / "a.run"
    p.write_text("q1 Q0 30 3 0.1 t\nq1 Q0 10 1 0.9 t\nq2 Q0 5 1 0.5 t\nq1 Q0 20 2 0.5 t\n",
                 encoding="utf-8")
    assert read_run(p) == {"q1": [10, 20, 30], "q2": [5]}


def test_read_relevant_applies_min_grade(tmp_path):
    p = tmp_path / "a.qrels"
    write_qrels(p, [("q1", 1, 3), ("q1", 2, 1), ("q1", 3, 2), ("q2", 4, 0)])
    assert read_relevant(p, 2) == {"q1": {1, 3}}
    assert read_relevant(p, 1) == {"q1": {1, 2, 3}}


def test_rescore_rows_adds_columns_and_keeps_others():
    rows = [{"qid": "1", "ap": 0.04, "ndcg@10": 0.7}]
    run = {"1": list(range(100))}
    out = rescore_rows(rows, run, {"1": set(range(1711))}, 100)
    assert out[0]["ap@100_capped"] == pytest.approx(1.0)
    assert out[0]["p@10"] == pytest.approx(1.0)
    assert out[0]["ap"] == 0.04 and out[0]["ndcg@10"] == 0.7
    assert "ap@100_capped" not in rows[0]
    nan_row = rescore_rows([{"qid": "9"}], run, {}, 100)[0]
    assert math.isnan(nan_row["ap@100_capped"]) and nan_row["p@10"] == 0.0


def test_rescore_matches_native_evaluation(setup, tmp_path):  # noqa: F811
    cfg, engine, _, qdir = setup
    queries = [_query(qdir, 100, (250, 0, 0), [1]), _query(qdir, 101, (0, 250, 0), [99])]
    runs = tmp_path / "runs"
    _, rows = evaluate_semantic(engine, queries, GALLERY, qdir, "clip", cfg, runs_dir=runs)
    write_semantic_qrels(runs / "semantic.qrels", queries, GALLERY,
                         cfg["eval"]["semantic_binary_threshold"])
    blank = [{k: v for k, v in r.items() if k not in ("ap@100_capped", "p@10")} for r in rows]
    out = rescore_rows(blank, read_run(runs / "semantic_clip.run"),
                       read_relevant(runs / "semantic.qrels", 2), 100)
    for a, b in zip(rows, out):
        for key in ("ap@100_capped", "p@10"):
            assert a[key] == pytest.approx(b[key], nan_ok=True)


def _csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_rescore_results_skips_rows_without_run_files(setup, tmp_path):  # noqa: F811
    cfg, engine, _, qdir = setup
    queries = [_query(qdir, 100, (250, 0, 0), [1])]
    results = tmp_path / "results"
    summ, rows = evaluate_semantic(engine, queries, GALLERY, qdir, "clip", cfg,
                                   runs_dir=results / "runs")
    write_semantic_qrels(results / "runs" / "semantic.qrels", queries, GALLERY,
                         cfg["eval"]["semantic_binary_threshold"])
    pq = results / "per_query"
    pq.mkdir()
    with open(pq / "semantic_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "ap", "ndcg@10"])
        w.writeheader()
        w.writerow({k: rows[0][k] for k in ("qid", "ap", "ndcg@10")})
    head = "task,representation,n_queries,n_skipped,ndcg@10,map,config\n"
    sem = "semantic,clip,1,0,0.1234,0.5678,clip\n"
    phone = "phone,clip,3,0,0.2,0.3,clip\n"
    sim = "similar,clip,5,0,0.9,0.9,clip\n"
    (results / "summary.csv").write_text(head + sem + phone + sim, encoding="utf-8")
    log = rescore_results(results, cfg)
    by = {(r["task"], r["config"]): r for r in _csv_rows(results / "summary.csv")}
    s = by[("semantic", "clip")]
    assert s["map"] == "0.5678" and s["ndcg@10"] == "0.1234"
    assert float(s["map@100_capped"]) == pytest.approx(summ["map@100_capped"], abs=1e-4)
    assert float(s["p@10"]) == pytest.approx(summ["p@10"], abs=1e-4)
    assert not by[("phone", "clip")].get("p@10")
    assert not by[("similar", "clip")].get("p@10")
    assert any("skip phone" in line for line in log)
    assert any(line.startswith("rescored semantic") for line in log)
    pqrows = _csv_rows(pq / "semantic_clip.csv")
    assert "ap@100_capped" in pqrows[0] and "p@10" in pqrows[0]


def test_rescore_drops_phone_judgments_outside_the_gallery(tmp_path):
    results = tmp_path / "results"
    (results / "runs").mkdir(parents=True)
    (results / "phone").mkdir()
    (results / "per_query").mkdir()
    write_qrels(results / "phone" / "qrels.txt", [("p1", 1, 2), ("p1", 2, 1), ("p1", 99, 2)])
    (results / "runs" / "phone_clip.run").write_text(
        "p1 Q0 1 1 0.9 clip\np1 Q0 3 2 0.8 clip\np1 Q0 2 3 0.7 clip\n", encoding="utf-8")
    (results / "per_query" / "phone_clip.csv").write_text("qid,ap\np1,0.5\n", encoding="utf-8")
    (results / "summary.csv").write_text(
        "task,representation,n_queries,n_skipped,ndcg@10,map,config\nphone,clip,1,0,0.5,0.5,clip\n",
        encoding="utf-8")
    cfg = {"eval": {"capped_ap_k": 100}, "search": {"eval_depth": 100}}
    rescore_results(results, cfg, gallery_ids={1, 2, 3})  # photo 99 left the gallery
    row = _csv_rows(results / "per_query" / "phone_clip.csv")[0]
    assert float(row["ap@100_capped"]) == pytest.approx((1 + 2 / 3) / 2)
