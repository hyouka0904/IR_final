import math

from PIL import Image

from src.diagnose import (bottom_qids, box_traits, category_freq, category_table, compare_traits,
                          is_grayscale, probe_scores, tag_hit,
                          target_box_frac)


def rec(boxes, w=100, h=100):
    return {"width": w, "height": h, "boxes": boxes}


def test_box_traits_uses_box_area_not_segmentation():
    r = rec([[1, 0, 0, 50, 50, 10], [2, 0, 0, 10, 10, 99]])
    t = box_traits(r, {1, 2})
    assert t["largest_box_frac"] == 0.25
    assert t["smallest_class_frac"] == 0.01
    assert t["n_objects"] == 2


def test_smallest_class_frac_takes_each_category_largest_box():
    r = rec([[1, 0, 0, 10, 10, 0], [1, 0, 0, 50, 60, 0], [2, 0, 0, 20, 50, 0]])
    assert box_traits(r, {1, 2})["smallest_class_frac"] == 0.10


def test_box_traits_nan_when_no_boxes():
    t = box_traits(rec([]), {1})
    assert math.isnan(t["largest_box_frac"]) and math.isnan(t["smallest_class_frac"])
    assert t["n_objects"] == 0
    # a query category with no box is ignored; the others still count
    t = box_traits(rec([[2, 0, 0, 10, 10, 0]]), {1, 2})
    assert t["smallest_class_frac"] == 0.01


def test_target_box_frac_matches_smallest_class_definition():
    r = rec([[1, 0, 0, 10, 10, 0], [1, 0, 0, 50, 60, 0], [2, 0, 0, 20, 50, 0]])
    assert target_box_frac(r, 1) == 0.30
    assert target_box_frac(r, 2) == 0.10
    assert math.isnan(target_box_frac(r, 3))


def test_is_grayscale_rgb_with_equal_channels():
    assert is_grayscale(Image.new("L", (4, 4), 5))
    assert is_grayscale(Image.new("RGB", (4, 4), (7, 7, 7)))
    assert not is_grayscale(Image.new("RGB", (4, 4), (7, 7, 8)))


def test_tag_hit_case_insensitive():
    assert tag_hit(["Dog", "grass"], {"dog"})
    assert not tag_hit(["hot dog"], {"dog"})


def test_category_freq():
    g = [{"categories": [1, 2]}, {"categories": [1]}, {"source": "holidays", "categories": []}, {"categories": [3]}]
    f = category_freq(g)
    assert f[1] == 0.5 and f[2] == 0.25


def test_category_table_separates_single_and_all():
    rows = [{"qid": "a", "ap@100_capped": 0.2, "ndcg@10": 0.4},
            {"qid": "b", "ap@100_capped": 0.6, "ndcg@10": 0.8},
            {"qid": "c", "ap@100_capped": 1.0, "ndcg@10": 1.0}]
    qc = {"a": {1}, "b": {1, 2}, "c": {2}}
    t = {r["category"]: r for r in category_table(rows, qc, {1: "x", 2: "y"})}
    assert t[1]["n_single"] == 1 and t[1]["n_all"] == 2
    assert t[1]["capped_ap_single"] == 0.2 and abs(t[1]["capped_ap_all"] - 0.4) < 1e-9
    assert t[1]["name"] == "x"
    assert t[2]["n_single"] == 1 and t[2]["ndcg_single"] == 1.0


def test_compare_traits_ignores_nan():
    rows = [{"qid": "a", "x": 1.0}, {"qid": "b", "x": float("nan")},
            {"qid": "c", "x": 3.0}, {"qid": "d", "x": 5.0}]
    out = {r["trait"]: r for r in compare_traits(rows, {"a", "b"}, ["x"])}
    assert out["x"]["hard_mean"] == 1.0
    assert out["x"]["all_mean"] == 3.0
    assert out["x"]["all_median"] == 3.0


def test_tag_hit_underscore_tags():
    assert tag_hit(["teddy_bear"], {"teddy bear"})
    assert not tag_hit(["hot_dog"], {"dog"})


def test_bottom_qids_puts_nan_last():
    nan = float("nan")
    rows = [{"qid": "a", "ap@100_capped": nan}, {"qid": "b", "ap@100_capped": 0.5},
            {"qid": "c", "ap@100_capped": 0.1}]
    assert bottom_qids(rows, 2) == {"b", "c"}
    assert bottom_qids(rows, 3) == {"a", "b", "c"}


def test_probe_scores_binary_gain():
    cats = {1: {5}, 2: {6}, 3: {5, 7}, 4: {5}}  # image 4 is relevant but never retrieved
    got = probe_scores([1, 2, 3], cats, category=5, k=100)
    assert got["p@10"] == 0.2
    assert math.isclose(got["ap@100_capped"], (1 + 2 / 3) / 3)
    assert math.isclose(got["ndcg@10"], (1 + 1 / 2) / (1 + 1 / math.log2(3) + 1 / 2))


def test_capped_column_name_is_a_parameter():
    rows = [{"qid": "a", "ap@50_capped": 0.9, "ndcg@10": 0.4},
            {"qid": "b", "ap@50_capped": 0.1, "ndcg@10": 0.8}]
    assert bottom_qids(rows, 1, "ap@50_capped") == {"b"}
    t = category_table(rows, {"a": {1}, "b": {1}}, {1: "x"}, "ap@50_capped")
    assert abs(t[0]["capped_ap_all"] - 0.5) < 1e-9
