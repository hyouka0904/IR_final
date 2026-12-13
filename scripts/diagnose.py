"""Diagnosis of hard semantic queries.

    python scripts/diagnose.py traits    # -> results/diagnosis/{query_traits,box_traits,categories,trait_comparison}.csv
    python scripts/diagnose.py candidates --category 17 --commons "Category:Quality images of cats"
                                         # list candidate probe photos (titles + thumbnail URLs)
    python scripts/diagnose.py probes    # download diagnosis.probes, search them -> probes.csv
    python scripts/diagnose.py report    # -> report.html; needs the
                                         # cached embeddings (reruns fusion for the hardest queries)

Probe photos are queries only: they never join the gallery or the demo gallery.
"""
import argparse
import base64
import csv
import hashlib
import html
import io
import json
import sys

import _bootstrap  # noqa: F401
from PIL import Image

from src.commons import category_files, file_infos, get_politely
from src.config import ROOT, load_config, resolve_path
from src.data import gallery_path, load_coco_instances, read_manifest
from src.diagnose import (bottom_qids, box_traits, category_freq, category_table, compare_traits,
                          is_grayscale, probe_scores, tag_hit,
                          target_box_frac)
from src.metrics import semantic_gains
from src.pipeline import SearchEngine
from src.schema import SearchRequest

TRAIT_COLS = ["largest_box_frac", "smallest_class_frac", "n_categories", "n_objects", "R",
              "max_category_freq", "grayscale", "tag_hit"]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def traits_stage(cfg):
    dcfg = cfg["diagnosis"]
    out = ROOT / dcfg["dir"]
    rep, n_hard = dcfg["representation"], dcfg["n_hard"]
    data, results = resolve_path(cfg, "data"), resolve_path(cfg, "results")
    gallery = read_manifest(data / "gallery.json")
    queries = read_manifest(data / "queries_semantic.json")
    boxes = read_manifest(data / "queries_box.json")
    with open(data / "annotations" / "instances_val2017.json", encoding="utf-8") as f:
        names = {c["id"]: c["name"] for c in json.load(f)["categories"]}
    inst = {r["image_id"]: r for r in load_coco_instances(
        data / "annotations" / "instances_val2017.json", with_boxes=True)}
    freq = category_freq(gallery)
    gallery_cats = [set(r.get("categories", [])) for r in gallery]
    threshold = cfg["eval"]["semantic_binary_threshold"]
    ap_col = f"ap@{cfg['eval']['capped_ap_k']}_capped"

    per_query = {r["qid"]: r for r in read_csv(results / "per_query" / f"semantic_{rep}.csv")}
    cross = {c: bottom_qids(read_csv(results / "per_query" / f"semantic_{c}.csv"), n_hard, ap_col)
             for c in dcfg["cross_check"]}

    engine = SearchEngine.from_cache(cfg, [rep])
    rows, query_cats = [], {}
    for i, q in enumerate(queries):
        qid = str(q["image_id"])
        cats = set(q["categories"])
        query_cats[qid] = cats
        img = Image.open(data / "val2017" / q["file_name"])
        t = box_traits(inst[q["image_id"]], cats)
        gray = is_grayscale(img)
        resp = engine.search(SearchRequest(img, "semantic", 10, rep))
        gains = semantic_gains(cats, gallery_cats)
        m = per_query[qid]
        row = {"qid": qid, "ap": m["ap"], ap_col: m[ap_col],
               "ndcg@10": m["ndcg@10"], "p@10": m["p@10"], "coverage@10": m.get("coverage@10", ""),
               **t, "n_categories": len(cats), "R": int((gains >= threshold).sum()),
               "max_category_freq": max(freq.get(c, 0.0) for c in cats),
               "grayscale": int(gray),
               "tag_hit": int(tag_hit(resp.query_tags, {names[c] for c in cats})),
               "categories": " ".join(names[c] for c in sorted(cats)),
               "tags": " ".join(resp.query_tags)}
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  tagged {i + 1}/{len(queries)}", flush=True)
    hard = bottom_qids(rows, n_hard, ap_col)
    for c, s in cross.items():
        for r in rows:
            r[f"hard_for_{c}"] = int(r["qid"] in s)
    for r in rows:
        r["hard"] = int(r["qid"] in hard)
    write_csv(out / "query_traits.csv", rows)

    box_metrics = {r["qid"]: r for r in read_csv(results / "per_query" / f"box_{rep}.csv")}
    brows = []
    for b in boxes:
        qid = f"{b['image_id']}_c{b['category']}"
        r = inst[b["image_id"]]
        m = box_metrics[qid]
        brows.append({"qid": qid, "category": names[b["category"]],
                      "ap": m["ap"], ap_col: m[ap_col],
                      "ndcg@10": m["ndcg@10"], "p@10": m["p@10"],
                      "target_box_frac": target_box_frac(r, b["category"]),
                      **box_traits(r, {b["category"]}),
                      "n_categories": 1, "max_category_freq": freq.get(b["category"], 0.0)})
    write_csv(out / "box_traits.csv", brows)

    cat_rows = category_table(rows, query_cats, names, ap_col)
    write_csv(out / "categories.csv", cat_rows)

    comp = compare_traits(rows, hard, TRAIT_COLS)
    write_csv(out / "trait_comparison.csv", comp)
    print(f"\n{n_hard} hardest {rep} queries vs all {len(rows)}:")
    print(f"{'trait':22s}{'hard_mean':>12s}{'all_mean':>12s}{'hard_med':>12s}{'all_med':>12s}")
    for c in comp:
        print(f"{c['trait']:22s}{c['hard_mean']:12.4f}{c['all_mean']:12.4f}"
              f"{c['hard_median']:12.4f}{c['all_median']:12.4f}")
    worst = sorted((c for c in cat_rows if c["n_single"] >= 5),
                   key=lambda c: c["capped_ap_single"])[:5]
    print("\n5 worst categories (n_single >= 5, by capped_ap_single):")
    for c in worst:
        print(f"  {c['name']} (id {c['category']}): n_single={c['n_single']} "
              f"capped_ap_single={c['capped_ap_single']:.4f}")
    print(f"\nrows: query_traits={len(rows)} box_traits={len(brows)} categories={len(cat_rows)} "
          f"trait_comparison={len(comp)} -> {out}")


def candidates_stage(cfg, category, commons):
    dcfg = cfg["diagnosis"]
    pages = category_files(dcfg["commons_api"], commons, dcfg["width"])
    n = 0
    for p in sorted(pages, key=lambda p: p["title"]):
        info = (p.get("imageinfo") or [{}])[0]
        if info.get("mime") != "image/jpeg" or info.get("width", 0) <= dcfg["width"]:
            continue
        n += 1
        print(f"{p['title']}\t{info['thumburl']}")
    print(f"{n} candidate JPEGs wider than {dcfg['width']}px in {commons} (COCO category {category})")


def probes_stage(cfg):
    dcfg = cfg["diagnosis"]
    out, pdir = ROOT / dcfg["dir"], ROOT / dcfg["probe_dir"]
    depth = cfg["search"]["eval_depth"]  # probes are searched this deep ...
    k_cap = cfg["eval"]["capped_ap_k"]   # ... but scored with the evaluation's cap
    rep = dcfg["representation"]
    reps = [rep] + [r for r in dcfg["cross_check"] if r != rep]
    manifest = []
    for probe in dcfg["probes"]:
        recs = file_infos(probe["titles"], dcfg["commons_api"], dcfg["width"])
        for rec in recs:
            name = f"images/{probe['coco']}_{hashlib.sha1(rec['title'].encode()).hexdigest()[:12]}.jpg"
            path = pdir / name
            if not path.exists():
                r = get_politely(rec["url"])
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(r.content)).convert("RGB").save(path, "JPEG", quality=92)
            manifest.append({"coco": probe["coco"], "name": probe["name"],
                             "commons": probe.get("commons", []), "file_name": name, **rec})
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"{len(manifest)} probe photos -> {pdir}")

    gallery = read_manifest(resolve_path(cfg, "data") / "gallery.json")
    gcats = {r["image_id"]: set(r.get("categories", [])) for r in gallery}
    engine = SearchEngine.from_cache(cfg, reps)
    rows = []
    for m in manifest:
        with Image.open(pdir / m["file_name"]) as img:
            img = img.convert("RGB")
            for search_rep in reps:
                resp = engine.search(SearchRequest(img, "semantic", depth, search_rep))
                ids = [r.image_id for r in resp.results]
                rows.append({"coco": m["coco"], "category": m["name"], "title": m["title"],
                             "rep": search_rep, **probe_scores(ids, gcats, m["coco"], k_cap)})
    write_csv(out / "probes.csv", rows)
    cats = {int(r["category"]): r for r in read_csv(out / "categories.csv")}
    print(f"\n{'category':12s}{'rep':8s}{'probe_ap':>10s}{'probe_ndcg':>12s}{'coco_ap':>10s}"
          f"{'coco_ndcg':>11s}  (coco = single-category queries, {rep} only)")
    for probe in dcfg["probes"]:
        for r_ in reps:
            sel = [r for r in rows if r["coco"] == probe["coco"] and r["rep"] == r_]
            ap = sum(r[f"ap@{k_cap}_capped"] for r in sel) / len(sel)
            nd = sum(r["ndcg@10"] for r in sel) / len(sel)
            c = cats[probe["coco"]]
            coco = (f"{float(c['capped_ap_single']):10.4f}{float(c['ndcg_single']):11.4f}"
                    if r_ == rep else "")
            print(f"{probe['name']:12s}{r_:8s}{ap:10.4f}{nd:12.4f}{coco}")
    print(f"\n{len(rows)} rows -> {out / 'probes.csv'}")


def thumb(path, side=150):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def table(rows, cols, fmt=None):
    fmt = fmt or {}
    def cell(r, c):
        v = r[c]
        if v == "":
            return ""
        try:
            return fmt.get(c, "{:.3f}").format(float(v))
        except (TypeError, ValueError):
            return html.escape(str(v))
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{cell(r, c)}</td>" for c in cols) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def report_stage(cfg):
    dcfg = cfg["diagnosis"]
    out, pdir = ROOT / dcfg["dir"], ROOT / dcfg["probe_dir"]
    rep, k_cap = dcfg["representation"], cfg["eval"]["capped_ap_k"]
    ap_col = f"ap@{k_cap}_capped"
    data = resolve_path(cfg, "data")
    gallery = {r["image_id"]: r for r in read_manifest(data / "gallery.json")}
    qrows = read_csv(out / "query_traits.csv")
    parts = ["""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Why are some queries hard?</title>
<style>body{font:14px system-ui,sans-serif;margin:24px;color:#222}h2{margin:32px 0 8px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}
td:first-child,th:first-child{text-align:left}.row{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:4px 0}
img{width:110px;height:110px;object-fit:cover;border:4px solid #ccc;border-radius:4px}
img.q{border-color:#222;width:150px;height:150px}img.hit{border-color:#1a9e55}small{color:#666}
</style></head><body><h1>Why are some semantic queries hard?</h1>"""]

    parts.append(f"<h2>Trait comparison</h2><p>The {dcfg['n_hard']} hardest {rep} queries vs all.</p>"
                 + table(read_csv(out / "trait_comparison.csv"),
                         ["trait", "hard_mean", "all_mean", "hard_median", "all_median"]))

    cats = read_csv(out / "categories.csv")
    probe_ids = {str(p["coco"]) for p in dcfg["probes"]}
    ranked = sorted((c for c in cats if int(c["n_single"]) >= 5),
                    key=lambda c: float(c["capped_ap_single"]))
    show = ranked[:10] + [c for c in cats if c["category"] in probe_ids and c not in ranked[:10]]
    parts.append("<h2>Categories</h2><p>The 10 worst categories with at least 5 single-category "
                 "queries, plus the probe categories.</p>"
                 + table(show, ["name", "n_single", "capped_ap_single", "ndcg_single", "n_all",
                                "capped_ap_all", "ndcg_all"],
                         {"n_single": "{:.0f}", "n_all": "{:.0f}"}))

    probes = read_csv(out / "probes.csv")
    cat_row = {c["category"]: c for c in cats}
    summ = []
    for p in dcfg["probes"]:
        for r in ("fusion", "clip", "siglip", "dinov2"):
            sel = [x for x in probes if x["coco"] == str(p["coco"]) and x["rep"] == r]
            row = {"category": p["name"], "rep": r, "n_photos": len(sel),
                   "probe_ap": sum(float(x[ap_col]) for x in sel) / len(sel),
                   "probe_ndcg": sum(float(x["ndcg@10"]) for x in sel) / len(sel),
                   "probe_p@10": sum(float(x["p@10"]) for x in sel) / len(sel)}
            if r == rep:
                c = cat_row[str(p["coco"])]
                row.update(coco_ap=float(c["capped_ap_single"]), coco_ndcg=float(c["ndcg_single"]))
            else:
                row.update(coco_ap="", coco_ndcg="")
            summ.append(row)
    parts.append("<h2>Probe photos</h2><p>Hand-picked Wikimedia Commons photos with one clear "
                 "instance of the category, searched as queries (never added to the gallery). "
                 f"coco_* are the means of the COCO single-category queries ({rep}).</p>"
                 + table(summ, ["category", "rep", "n_photos", "probe_ap", "probe_ndcg",
                                "probe_p@10", "coco_ap", "coco_ndcg"], {"n_photos": "{:.0f}"}))
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    for p in dcfg["probes"]:
        parts.append(f"<h3>{html.escape(p['name'])}</h3><div class=row>" + "".join(
            f'<img src="{thumb(pdir / m["file_name"])}" title="{html.escape(m["title"])}">'
            for m in manifest if m["coco"] == p["coco"]) + "</div>")

    # the 6 hardest fusion queries with their top 10
    worst = bottom_qids(qrows, 6, ap_col)  # nan-safe: queries without relevant images never count
    hardest = sorted((r for r in qrows if r["qid"] in worst),
                     key=lambda r: float(r[ap_col]))
    engine = SearchEngine.from_cache(cfg, [rep])
    parts.append(f"<h2>The 6 hardest {rep} queries</h2><p>Green border: the result shares a "
                 "category with the query.</p>")
    qdir = data / "val2017"
    queries = {str(q["image_id"]): q for q in read_manifest(data / "queries_semantic.json")}
    for r in hardest:
        qpath = qdir / queries[r["qid"]]["file_name"]
        with Image.open(qpath) as img:
            resp = engine.search(SearchRequest(img.convert("RGB"), "semantic", 10, rep))
        qcats = set(queries[r["qid"]]["categories"])
        cells = []
        for res in resp.results[:10]:
            g = gallery[res.image_id]
            hit = "hit" if qcats & set(g.get("categories", [])) else ""
            cells.append(f'<img class="{hit}" src="{thumb(gallery_path(cfg, g))}" '
                         f'title="{res.image_id}">')
        parts.append(f"<h3>{html.escape(r['categories'])} <small>query {r['qid']} · AP@{k_cap} "
                     f"{float(r[ap_col]):.4f} · tags: {html.escape(r['tags'])}</small></h3>"
                     f'<div class=row><img class=q src="{thumb(qpath, 200)}">' + "".join(cells)
                     + "</div>")

    parts.append("<h2>Probe photo credits</h2><small>Wikimedia Commons; " + "; ".join(
        f'<a href="{html.escape(m["source"])}">{html.escape(m["title"][5:])}</a> by '
        f'{html.escape(m["author"] or "unknown")} ({html.escape(m["license"])})'
        for m in manifest) + "</small></body></html>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"report -> {out / 'report.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["traits", "candidates", "probes", "report"])
    ap.add_argument("--category", type=int, help="candidates: COCO category id")
    ap.add_argument("--commons", help='candidates: e.g. "Category:Quality images of cats"')
    args = ap.parse_args()
    cfg = load_config()
    if args.stage == "traits":
        traits_stage(cfg)
    elif args.stage == "candidates":
        candidates_stage(cfg, args.category, args.commons)
    elif args.stage == "probes":
        probes_stage(cfg)
    else:
        report_stage(cfg)


if __name__ == "__main__":
    main()
