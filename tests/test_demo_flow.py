"""Demo additions: both tasks from one search, adding photos to the gallery, and the
re-ranking rank-flow chart (src/demo.py, src/demo_flow.py)."""
from pathlib import Path

import pytest

from src.demo import Truth, add_photos, after_upload, compare_both, compare_search, user_photos
from src.demo_flow import base_label, file_url, rank_flow_html, rank_moves
from tests.fakes import COLORS, solid
from tests.test_demo import cfg, state  # noqa: F401  (fixtures)
from tests.test_demo_compare import data  # noqa: F401  (fixture)


# ---- 1. both tasks at once ---------------------------------------------------------------

def test_one_search_fills_both_tasks(state):  # noqa: F811
    out = compare_both(state, solid(COLORS[1]), ["clip", "fusion"], ["dinov2"], 3)
    assert [r["label"] for r in out["semantic"]] == ["clip", "fusion"]
    assert [r["label"] for r in out["similar"]] == ["dinov2"]
    assert all(len(r["items"]) == 3 for rows in out.values() for r in rows)


def test_the_answer_judges_only_rows_of_its_own_task(state):  # noqa: F811
    truth = Truth("similar", targets=(1,))
    out = compare_both(state, solid(COLORS[1]), ["clip"], ["dinov2"], 3, truth)
    assert "target at #1" in out["similar"][0]["header"]
    assert "target" not in out["semantic"][0]["header"]
    assert not out["semantic"][0]["items"][0][1].startswith("★")


# ---- 2. adding photos to the gallery ------------------------------------------------------

def test_add_photos_adds_each_readable_file(state, tmp_path):  # noqa: F811
    good = [tmp_path / "a.png", tmp_path / "b.png"]
    solid((10, 200, 10)).save(good[0])
    solid((10, 10, 200)).save(good[1])
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    ids, msg = add_photos(state, [str(good[0]), str(bad), str(good[1])])
    assert len(ids) == 2 and ids[1] == ids[0] + 1
    assert "Added 2" in msg and "broken.png" in msg
    assert all(state.path_of(i) is not None for i in ids)
    shown = user_photos(state, 10)
    assert [c for _, c in shown][:2] == [f"#{ids[1]}", f"#{ids[0]}"]  # newest first


def test_add_photos_with_nothing_selected(state):  # noqa: F811
    assert add_photos(state, []) == ([], "Choose one or more photos first.")
    assert add_photos(state, None)[0] == []


def test_added_photos_become_the_targets_of_the_next_upload():
    t, src = after_upload(110.0, 100.0, 3, None, None, (5, 6))
    assert t.kind == "similar" and t.targets == (5, 6) and src is None


# ---- 3. re-ranking, shown as rank movement ------------------------------------------------

def test_base_label_drops_the_rerankers():
    assert base_label("fusion@hnsw+aqe+mmr") == "fusion@hnsw"
    assert base_label("clip+mmr") == "clip"
    assert base_label("clip@hnsw") is None


def test_rank_moves_against_the_ranking_before_re_ranking():
    before = [10, 11, 12, 13, 14, 15]  # deeper than k = 3
    moves = rank_moves(before, [12, 10, 15], k=3)
    assert [(m["id"], m["was"], m["move"]) for m in moves] == [
        (12, 3, "up"), (10, 1, "down"), (15, 6, "new")]
    assert rank_moves([1, 2], [2, 9], k=2)[1] == {"id": 9, "rank": 2, "was": None,
                                                  "move": "new"}
    assert rank_moves([1, 2], [1, 2], k=2)[0]["move"] == "same"


def test_a_reranked_row_carries_its_rank_flow(state):  # noqa: F811
    [plain, reranked] = compare_search(state, solid(COLORS[1]), "semantic",
                                       ["clip", "clip+aqe"], 3)
    assert plain["flow"] is None
    flow = reranked["flow"]
    assert flow["base"] == "clip" and len(flow["before"]) == 3 and len(flow["after"]) == 3
    assert {"up", "down", "same", "new"} >= {m["move"] for m in flow["moves"]}
    assert "<svg" in flow["html"] and flow["summary"]


def test_rank_flow_html_draws_a_line_per_kept_result_and_badges_new_ones(tmp_path):
    paths = {i: str(tmp_path / f"{i}.jpg") for i in range(1, 6)}
    before = [{"id": i, "path": paths[i], "mark": ""} for i in (1, 2, 3)]
    after = [{"id": i, "path": paths[i], "mark": "✓ "} for i in (3, 1, 5)]
    moves = rank_moves([1, 2, 3, 4, 5], [3, 1, 5], k=3)
    html = rank_flow_html(before, after, moves, "clip", "clip+aqe")
    assert html.count("<line") == 2                  # 3 and 1 were already in the top 3
    assert "was #5" in html and "out" in html        # 5 is new; 2 dropped out
    assert html.count("<img") == 6 and file_url(paths[1]) in html
    assert "clip+aqe" in html and "✓" in html


def test_file_url_points_at_gradios_file_route():
    url = file_url(r"C:\data\a b.jpg")
    assert url.startswith("/gradio_api/file=") and "a%20b.jpg" in url and "\\" not in url


@pytest.mark.parametrize("label", ["clip+mmr", "fusion+aqe"])
def test_rank_flow_summary_counts_moves(state, label):  # noqa: F811
    rows = compare_search(state, solid(COLORS[2]), "semantic", [label], 3)
    s = rows[0]["flow"]["summary"]
    assert "new" in s and "up" in s and "down" in s


def test_paths_in_the_chart_are_the_gallery_files(state):  # noqa: F811
    [row] = compare_search(state, solid(COLORS[1]), "semantic", ["clip+aqe"], 2)
    assert all(Path(it["path"]).exists() for it in row["flow"]["after"])


def test_query_truth_for_a_loaded_evaluation_query(state, data):  # noqa: F811
    import json

    from src.demo import query_truth
    (data / "queries_semantic.json").write_text(json.dumps(
        [{"image_id": 77, "file_name": "q.png", "categories": [1, 3]}]), encoding="utf-8")
    t = query_truth(state, 77)
    assert t.kind == "semantic" and t.categories == (1, 3) and "77" in t.note
    assert query_truth(state, None) is None and query_truth(state, 5) is None


# ---- Rocchio: feedback simulated from the known answer, as in the evaluation ----------------

def test_rocchio_row_uses_feedback_from_the_known_answer(state, data):  # noqa: F811
    truth = Truth("semantic", categories=(1,))
    [row] = compare_search(state, solid(COLORS[1]), "semantic", ["clip+rocchio"], 3, truth)
    assert "feedback" in row["header"] and "1 relevant" in row["header"]
    assert row["items"] and row["flow"] is not None and row["flow"]["base"] == "clip"


def test_rocchio_row_without_an_answer_asks_for_feedback(state):  # noqa: F811
    [row] = compare_search(state, solid(COLORS[1]), "semantic", ["clip+rocchio"], 3)
    assert row["header"].startswith("⚠") and "feedback" in row["header"]
    assert row["items"] == [] and row["score"] is None


def test_given_feedback_is_used_as_is(state):  # noqa: F811
    [row] = compare_search(state, solid(COLORS[1]), "semantic", ["clip+rocchio"], 3,
                           feedback=([2], [1]))
    assert not row["header"].startswith("⚠") and "simulated" not in row["header"]
    assert row["flow"] is not None


def test_rocchio_is_offered_with_the_other_re_rankers(state):  # noqa: F811
    from src.demo import compare_choices
    assert "clip+rocchio" in compare_choices(state, "semantic")
    assert "dinov2+rocchio" in compare_choices(state, "similar")
