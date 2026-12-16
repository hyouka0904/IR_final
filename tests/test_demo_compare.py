"""Compare tab logic (src/demo.py): several configurations side by side, judged when the
photo on screen has a known answer."""
import json
from pathlib import Path

import pytest
from PIL import Image

from src.demo import (Truth, apply_demo_edit, compare_choices, compare_search, load_example,
                      mark_best, preset_configs)
from tests.fakes import COLORS, solid
from tests.test_demo import cfg, state  # noqa: F401  (fixtures)


@pytest.fixture
def data(cfg, tmp_path):  # noqa: F811
    """A data dir whose manifests describe the color gallery: image i has category i."""
    root = tmp_path / "data"
    (root / "val2017").mkdir(parents=True)
    cfg["paths"]["data"] = str(root)
    (root / "gallery.json").write_text(json.dumps(
        [{"image_id": i, "file_name": f"{i}.png", "categories": [i]} for i in COLORS]),
        encoding="utf-8")
    return root


def stems(items):
    return [Path(p).stem for p, _ in items]


def test_one_row_per_configuration_in_order(state):  # noqa: F811
    rows = compare_search(state, solid(COLORS[1]), "semantic", ["clip", "dinov2", "fusion"], 3)
    assert [r["label"] for r in rows] == ["clip", "dinov2", "fusion"]
    assert all(len(r["items"]) == 3 for r in rows)
    assert all("search" in r["header"] and r["label"] in r["header"] for r in rows)


def test_semantic_truth_marks_results_and_counts_relevant(state, data):  # noqa: F811
    truth = Truth("semantic", categories=(1,), note="evaluation query 77")
    [row] = compare_search(state, solid(COLORS[1]), "semantic", ["clip"], 4, truth)
    marks = {Path(p).stem: cap[0] for p, cap in row["items"]}
    assert marks == {"1": "✓", "2": "✗", "3": "✗", "4": "✗"}
    assert "1/4 relevant" in row["header"] and row["score"] == pytest.approx(0.25)


def test_similar_truth_reports_the_target_rank(state):  # noqa: F811
    truth = Truth("similar", targets=(3,))
    [row] = compare_search(state, solid(COLORS[3]), "similar", ["dinov2"], 4, truth)
    assert "target at #1" in row["header"] and row["items"][0][1].startswith("★")
    assert stems(row["items"])[0] == "3"
    [miss] = compare_search(state, solid(COLORS[1]), "similar", ["dinov2"], 1, truth)
    assert "target not in top 1" in miss["header"] and miss["score"] == 0.0


def test_a_bad_configuration_does_not_stop_the_others(state):  # noqa: F811
    rows = compare_search(state, solid(COLORS[1]), "similar",
                          ["clip", "tags", "clip@bogus", "siglip"], 2)
    assert len(rows[0]["items"]) == 2
    for row in rows[1:]:
        assert row["header"].startswith("⚠") and row["items"] == [] and row["score"] is None


def test_best_rows_are_marked():
    rows = [{"header": "a", "score": 0.5}, {"header": "b", "score": 0.8},
            {"header": "c", "score": 0.8}, {"header": "d", "score": None}]
    mark_best(rows)
    assert [r["best"] for r in rows] == [False, True, True, False]
    single = [{"header": "a", "score": 0.5}]
    mark_best(single)
    assert single[0]["best"] is False  # nothing to compare against


def test_presets_keep_only_what_this_gallery_can_run(cfg, state):  # noqa: F811
    cfg["demo"]["compare"]["presets"] = [
        {"name": "reps", "task": "semantic",
         "configs": ["siglip", "clip", "clip@hnsw", "fusion+aqe", "tags"]}]
    task, labels = preset_configs(state, "reps")
    assert task == "semantic" and labels == ["clip", "fusion+aqe", "tags"]
    with pytest.raises(KeyError):
        preset_configs(state, "missing")


def test_choices_follow_the_task(state):  # noqa: F811
    sem = compare_choices(state, "semantic")
    assert {"clip", "dinov2", "tags", "fusion", "clip+aqe", "clip+mmr"} <= set(sem)
    sim = compare_choices(state, "similar")
    assert "tags" not in sim and "fusion" not in sim and "dinov2" in sim


def test_example_semantic_query_carries_its_categories(cfg, state, data):  # noqa: F811
    (data / "queries_semantic.json").write_text(json.dumps(
        [{"image_id": 77, "file_name": "q.png", "categories": [1, 2]}]), encoding="utf-8")
    solid(COLORS[1], size=20).save(data / "val2017" / "q.png")
    img, truth, task, source = load_example(state, {"kind": "semantic_query", "image_id": 77,
                                                    "task": "semantic"})
    assert img.size == (20, 20) and task == "semantic" and source is None
    assert truth.kind == "semantic" and truth.categories == (1, 2) and "77" in truth.note


def test_example_box_query_crops_to_the_object(cfg, state, data):  # noqa: F811
    (data / "queries_box.json").write_text(json.dumps(
        [{"image_id": 78, "file_name": "b.png", "category": 2, "crop": [0, 0, 16, 12]}]),
        encoding="utf-8")
    solid(COLORS[2], size=40).save(data / "val2017" / "b.png")
    full, truth, _, _ = load_example(state, {"kind": "box_query", "image_id": 78,
                                             "task": "semantic"})
    assert full.size == (40, 40) and truth.categories == (2,) and "category 2" in truth.note
    (data / "annotations").mkdir()
    (data / "annotations" / "instances_val2017.json").write_text(json.dumps(
        {"categories": [{"id": 2, "name": "bicycle"}]}), encoding="utf-8")
    state.__dict__.pop("_cat_names", None)
    assert "bicycle" in load_example(state, {"kind": "box_query", "image_id": 78,
                                             "task": "semantic"})[1].note
    cropped, _, _, _ = load_example(state, {"kind": "box_query", "image_id": 78,
                                            "task": "semantic", "crop": True})
    assert cropped.size == (16, 12)


def test_example_gallery_image_with_an_edit(state):  # noqa: F811
    img, truth, task, source = load_example(state, {"kind": "gallery", "image_id": 3,
                                                    "edit": "crop", "task": "similar"})
    assert img.size != (32, 32) and task == "similar" and source == 3
    assert truth.kind == "similar" and truth.targets == (3,)


def test_example_holidays_query_targets_the_rest_of_its_group(cfg, state, data):  # noqa: F811
    recs = [{"image_id": 500100000 + n, "file_name": f"10000{n}.jpg", "source": "holidays",
             "group": "1000", "categories": []} for n in range(3)]
    recs.append({"image_id": 500100100, "file_name": "100100.jpg", "source": "holidays",
                 "group": "1001", "categories": []})
    gallery = json.loads((data / "gallery.json").read_text(encoding="utf-8")) + recs
    (data / "gallery.json").write_text(json.dumps(gallery), encoding="utf-8")
    path = data / "100000.jpg"
    solid(COLORS[1]).save(path)
    state.coco_files[500100000] = path
    img, truth, task, source = load_example(state, {"kind": "holidays_query",
                                                    "image_id": 500100000, "task": "similar"})
    assert truth.targets == (500100001, 500100002) and source == 500100000


def test_unknown_example_kind_is_rejected(state):  # noqa: F811
    with pytest.raises(ValueError):
        load_example(state, {"kind": "nope", "image_id": 1, "task": "semantic"})


def test_edit_button_targets_the_source_image(state):  # noqa: F811
    img, truth, msg = apply_demo_edit(state, solid(COLORS[2]), "rotation", 2)
    assert isinstance(img, Image.Image) and truth.targets == (2,) and "rotation" in msg
    img, truth, msg = apply_demo_edit(state, solid(COLORS[2]), "blur", None)
    assert truth is None and "No target" in msg
    assert apply_demo_edit(state, None, "blur", 2)[0] is None


def test_app_builds_with_the_configured_presets_and_examples(state):  # noqa: F811
    import gradio as gr

    from app.app import build_app
    assert state.cfg["demo"]["examples"] and state.cfg["demo"]["compare"]["presets"]
    assert isinstance(build_app(state), gr.Blocks)



def test_an_upload_right_after_the_demo_set_the_photo_keeps_its_answer():
    from src.demo import after_upload
    truth = Truth("semantic", categories=(1,))
    # Gradio reports an upload when the demo itself fills the editor
    assert after_upload(100.5, 100.0, 3, truth, 7, None) == (truth, 7)
    # later uploads are new photos from the user: nothing is known about them
    assert after_upload(110.0, 100.0, 3, truth, 7, None) == (None, None)
    assert after_upload(110.0, None, 3, truth, 7, None) == (None, None)
    # ... unless a photo was added as the target first
    t, src = after_upload(110.0, 100.0, 3, truth, 7, 42)
    assert t.targets == (42,) and src is None


def test_upload_move_keeps_a_cached_file_instead_of_rewriting_it(tmp_path):
    """Gradio caches uploads under a folder named by their content hash; rewriting a file that
    is already there lets a search read it half-written on Windows."""
    from app.app import move_uploads_keeping_cached
    cached = tmp_path / "hash" / "background.png"
    cached.parent.mkdir()
    cached.write_bytes(b"same bytes")
    before = cached.stat().st_mtime_ns
    dup, new = tmp_path / "up1", tmp_path / "up2"
    dup.write_bytes(b"same bytes")
    new.write_bytes(b"new bytes")
    fresh = tmp_path / "hash2" / "composite.png"
    fresh.parent.mkdir()
    move_uploads_keeping_cached([str(dup), str(new)], [str(cached), str(fresh)])
    assert cached.stat().st_mtime_ns == before and not dup.exists()
    assert fresh.read_bytes() == b"new bytes" and not new.exists()


def test_the_gradio_upload_route_uses_the_safe_move():
    import gradio.routes

    import app.app as app_module
    assert gradio.routes.move_uploaded_files_to_cache is app_module.move_uploads_keeping_cached


def test_examples_are_grouped_by_the_feature_they_show():
    from src.demo import example_groups
    cfg = {"demo": {"examples": [
        {"feature": "Crop", "note": "say which object", "examples": [
            {"label": "Full", "kind": "box_query", "image_id": 1, "task": "semantic"},
            {"label": "Cropped", "kind": "box_query", "image_id": 1, "task": "semantic",
             "crop": True}]},
        {"feature": "Edits", "examples": [
            {"label": "Rotated", "kind": "gallery", "image_id": 2, "task": "similar"}]},
        {"label": "Loose", "kind": "gallery", "image_id": 3, "task": "similar"}]}}
    groups = example_groups(cfg)
    assert [(g["feature"], g["note"], [e["label"] for e in g["examples"]]) for g in groups] == [
        ("Crop", "say which object", ["Full", "Cropped"]),
        ("Edits", "", ["Rotated"]),
        ("Other examples", "", ["Loose"])]
    assert example_groups({"demo": {}}) == []


def test_every_configured_example_names_a_preset_and_a_kind_the_demo_knows():
    from src.config import load_config
    from src.demo import example_groups
    cfg = load_config()
    presets = {p["name"] for p in cfg["demo"]["compare"]["presets"]}
    groups = example_groups(cfg)
    assert groups and all(g["examples"] for g in groups)
    for ex in (ex for g in groups for ex in g["examples"]):
        assert ex["kind"] in {"semantic_query", "box_query", "gallery", "holidays_query"}
        assert ex["task"] in {"semantic", "similar"}
        assert "preset" not in ex or ex["preset"] in presets
