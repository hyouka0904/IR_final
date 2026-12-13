import numpy as np

from src.ann_tuning import choose_setting, evaluate_setting, sweep_grid

KEYS = {"recall_loss@10", "latency_median_ms", "latency_p95_ms", "index_mb", "build_s"}


def row(loss, lat, refine=None, m=32, nprobe=8):
    return {"m": m, "nprobe": nprobe, "refine_k_factor": refine, "recall_loss@10": loss,
            "latency_median_ms": lat}


def test_choose_prefers_unrefined_fastest_under_bar():
    rows = [row(0.05, 3.0), row(0.08, 2.0, nprobe=16), row(0.02, 1.0, refine=2),
            row(0.30, 0.5, nprobe=4)]
    best, reason = choose_setting(rows, 0.10, 10.0)
    assert best["latency_median_ms"] == 2.0 and best["refine_k_factor"] is None
    assert "bar" in reason


def test_choose_falls_back_to_smallest_k_factor():
    rows = [row(0.30, 1.0), row(0.09, 5.0, refine=8), row(0.08, 6.0, refine=4),
            row(0.07, 4.0, refine=4, nprobe=16)]
    best, _ = choose_setting(rows, 0.10, 10.0)
    assert best["refine_k_factor"] == 4 and best["latency_median_ms"] == 4.0


def test_choose_reports_when_nothing_meets_bar():
    best, reason = choose_setting([row(0.4, 1.0), row(0.2, 2.0)], 0.10, 10.0)
    assert best["recall_loss@10"] == 0.2
    assert reason == "no setting met the bar"


def test_choose_ignores_rows_slower_than_flat():
    rows = [row(0.01, 20.0), row(0.09, 5.0, nprobe=16)]
    best, _ = choose_setting(rows, 0.10, 10.0)
    assert best["latency_median_ms"] == 5.0


def test_evaluate_setting_on_random_vectors():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 32)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = np.arange(600) + 1000
    q = x[:12]
    exact = [list(ids[np.argsort(-(x @ v))[:10]]) for v in q]
    out = evaluate_setting(x, ids, q, exact,
                           {"m": 4, "nbits": 4, "nlist": 8, "nprobe": 2}, depth=20)
    assert KEYS <= set(out)
    assert 0 <= out["recall_loss@10"] <= 1
    assert out["latency_p95_ms"] >= out["latency_median_ms"]
    assert out["index_mb"] > 0 and out["build_s"] >= 0


def test_sweep_grid_adds_refine_rows_only_when_asked():
    cfg = {"ann_tuning": {"nprobe": [8, 16], "m": [32, 64], "refine_k_factor": [2, 4]}}
    plain, refined = sweep_grid(cfg, False), sweep_grid(cfg, True)
    assert len(plain) == 4 and all(not g["refine_k_factor"] for g in plain)
    assert len(refined) == 4 + 8
    assert {g["refine_k_factor"] for g in refined} == {None, 2, 4}
