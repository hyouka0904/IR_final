"""Demo logic without UI code: user gallery, search/add handlers, hard-queries panel.
app/app.py wires these into Gradio; every search goes through SearchEngine.search."""
import csv
import json
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.config import ROOT, resolve_path
from src.data import read_manifest
from src.startup import gallery_files, warm_default
from src.edits import EDIT_TYPES, apply_edit  # noqa: F401  (EDIT_TYPES: the edit buttons)
from src.demo_flow import move_summary, rank_flow_html, rank_moves
from src.evaluate import parse_config
from src.pipeline import SearchEngine, vector_line
from src.preprocess import preprocess
from src.schema import SearchRequest
from src.user_vectors import restore_photo

log = logging.getLogger(__name__)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class UserGallery:
    """Photos added from the demo: <root>/images/<id>.jpg listed in <root>/gallery.json."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = self.root / "gallery.json"

    def records(self) -> list[dict]:
        if not self.manifest.exists():
            return []
        return json.loads(self.manifest.read_text(encoding="utf-8"))

    def path(self, record: dict) -> Path:
        return self.root / record["file_name"]

    def write_image(self, img: Image.Image, image_id: int) -> tuple[dict, Path]:
        """Write images/<id>.jpg (not yet listed in the manifest)."""
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        rec = {"image_id": int(image_id), "file_name": f"images/{int(image_id)}.jpg"}
        path = self.path(rec)
        img.convert("RGB").save(path, "JPEG", quality=95)
        return rec, path

    def save(self, img: Image.Image, image_id: int) -> Path:
        rec, path = self.write_image(img, image_id)
        self.append(rec)
        return path

    def append(self, rec: dict) -> None:
        records = self.records() + [rec]
        tmp = self.manifest.with_suffix(".json.tmp")
        tmp.write_bytes(json.dumps(records, indent=1).encode("utf-8"))
        os.replace(tmp, self.manifest)


class DemoState:
    def __init__(self, engine: SearchEngine, cfg: dict, coco_files: dict[int, Path],
                 user: UserGallery):
        self.engine, self.cfg, self.coco_files, self.user = engine, cfg, coco_files, user
        self._user_files: dict[int, Path] = {r["image_id"]: user.path(r) for r in user.records()}
        # Gradio runs Search and Add in parallel threads; both touch the same in-memory indexes
        self.lock = threading.Lock()
        self._last_id = None
        self.warm_status = ""
        self.restore_failed = False
        self.skipped: list[int] = []  # user photos that could not be re-added at startup

    @classmethod
    def create(cls, cfg: dict, engine: SearchEngine | None = None, *, background=False) -> "DemoState":
        """Load the cached gallery, then re-add every user photo under its saved id."""
        warm = background and engine is None and cfg["demo"].get("warmup", True)
        engine = engine or SearchEngine.from_cache(cfg, lazy_flat=background, lazy_tags=background)
        state = cls(engine, cfg, {}, UserGallery(_abs(cfg["user"]["dir"])))
        if background:
            state.lock.acquire()
            threading.Thread(target=state._restore_locked, args=(warm,), daemon=True).start()
        else:
            state.coco_files = gallery_files(cfg)
            state._restore()
        return state

    def _restore_locked(self, warm):
        try:
            # Only this thread mutates FAISS, tag indexes and model state.
            with ThreadPoolExecutor(max_workers=1) as pool:
                files = pool.submit(gallery_files, self.cfg)
                if warm:
                    self.warm_status = warm_default(self.engine)
                try:
                    self._restore()
                finally:
                    self.coco_files = files.result()
        except Exception:
            self.restore_failed = True
            log.exception("Could not finish restoring gallery")
        finally:
            self.lock.release()

    def _restore(self):
        batch = []
        existing = self.engine.all_ids() if self._user_files else set()
        for image_id, path in list(self._user_files.items()):
            try:
                if image_id in existing:
                    raise ValueError("duplicate gallery ID")
                restore_photo(self.engine, path, image_id, batch)
            except (OSError, ValueError) as e:
                log.warning("skipping user photo %s (%s): %s", image_id, path, e)
                self.skipped.append(image_id)
                self._user_files.pop(image_id, None)
            if len(batch) == 64:
                self.engine.add_batch(batch)
                batch.clear()
        self.engine.add_batch(batch)

    def gallery_status(self):
        with self.lock:
            if self.restore_failed:
                return "Gallery restoration failed. Check the server log."
            return (f"Gallery ready · {len(self._user_files)} user photos · "
                    f"{len(self.skipped)} skipped{self.warm_status}")

    def manifest(self, name: str) -> list[dict]:
        """A manifest under the data dir (gallery.json, queries_*.json), read once; [] if absent."""
        cache = self.__dict__.setdefault("_manifests", {})
        if name not in cache:
            path = resolve_path(self.cfg, "data") / name
            cache[name] = read_manifest(path) if path.exists() else []
        return cache[name]

    def category_name(self, cat: int) -> str:
        """COCO category name from the val2017 annotations, or 'category <id>' without them."""
        if "_cat_names" not in self.__dict__:
            path = resolve_path(self.cfg, "data") / "annotations" / "instances_val2017.json"
            names = {}
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    names = {c["id"]: c["name"] for c in json.load(f)["categories"]}
            self._cat_names = names
        return self._cat_names.get(int(cat), f"category {cat}")

    def gains_for(self, categories) -> dict[int, float]:
        """Graded semantic gain of every gallery image for a set of query categories."""
        from src.metrics import semantic_gains
        qc = frozenset(categories)
        if not qc:
            return {}
        cache = self.__dict__.setdefault("_gains", {})  # the Compare tab judges every row
        if qc not in cache:
            gallery = self.manifest("gallery.json")
            gains = semantic_gains(set(qc), [set(r["categories"]) for r in gallery])
            cache[qc] = dict(zip((r["image_id"] for r in gallery), gains.tolist()))
        return cache[qc]

    def query_gains(self, qid: int) -> dict[int, float]:
        """Graded semantic gain of every gallery image for one evaluation query (as evaluated)."""
        cats = {q["image_id"]: q["categories"] for q in self.manifest("queries_semantic.json")}
        return self.gains_for(cats.get(int(qid), ()))

    def path_of(self, image_id: int) -> Path | None:
        """The image file for an id, or None if the demo doesn't know one."""
        image_id = int(image_id)
        return self._user_files.get(image_id) or self.coco_files.get(image_id)

    def _next_id(self) -> int:
        """Above every user id in the engine and the manifest, so a skipped photo's id is
        never handed out again."""
        if self._last_id is None:
            first = int(self.cfg["user"]["first_id"])
            self._last_id = max(first - 1, max(self.engine.all_ids(), default=-1),
                                max(self._user_files, default=-1), max(self.skipped, default=-1))
        return self._last_id + 1

    def add(self, img: Image.Image) -> int:
        """Write the file, add it to the engine, then list it in the manifest: a failure at
        any step leaves the engine and the manifest as they were."""
        # save exactly what the engine embeds (EXIF-upright, RGB on white), so a restart
        # re-adds the same pixels
        img = preprocess(img, self.cfg["preprocess"]["max_side"])
        with self.lock:
            image_id = self._next_id()
            rec, path = self.user.write_image(img, image_id)
            try:
                restore_photo(self.engine, path, image_id)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self._last_id = image_id
            self._user_files[image_id] = path
            self.user.append(rec)
        return image_id


def run_search(state: DemoState, image, task: str, rep: str, k: int, index: str = "flat",
               rerank=(), feedback=None, query_qid: int | None = None):
    """(gallery items (path, caption), query tags, timings or a ⚠ message, result choices).
    result choices = [(label, image id)] for marking results (Rocchio). query_qid: the semantic
    evaluation query on screen (loaded from the hard-queries panel); its results are marked
    ✓ (relevant under the evaluation's threshold) or ✗."""
    if image is None:
        return [], "", "Upload a photo first.", []
    try:
        with state.lock:
            resp = state.engine.search(SearchRequest(image, task, int(k), rep, index=index or "flat",
                                                     rerank=tuple(rerank or ()), feedback=feedback))
    except ValueError as e:
        return [], "", f"⚠ {e}", []
    except Exception as e:  # keep the UI alive; show what went wrong
        return [], "", f"⚠ search failed ({type(e).__name__}): {e}", []
    gains = state.query_gains(query_qid) if query_qid is not None else None
    threshold = state.cfg["eval"]["semantic_binary_threshold"]
    items, choices, missing = [], [], 0
    for r in resp.results:
        path = state.path_of(r.image_id)
        if path is None:
            missing += 1
            continue
        caption = f"#{r.rank} · {r.score:.3f}"
        if r.shared_tags:
            caption += " · " + ", ".join(r.shared_tags)
        if gains is not None:
            caption = ("✓ " if gains.get(r.image_id, 0.0) >= threshold else "✗ ") + caption
        items.append((str(path), caption))
        choices.append((f"#{r.rank} · {r.image_id}", r.image_id))
    t = resp.timings_ms
    label = resp.representation + (f" @{resp.index}" if resp.index != "flat" else "") \
        + "".join(f" +{x}" for x in resp.rerank)
    timings = (f"{label}: embed {t['embed']:.0f} ms · search {t['search']:.1f} ms"
               f" · rerank {t['rerank']:.1f} ms")
    if missing:
        timings += (f" · ⚠ {missing} result{'s' if missing > 1 else ''} without an image file"
                    f" (is data/coco/gallery.json missing?)")
    for note in resp.notes:
        timings += f" · {note}"
    if gains is not None:
        timings += f" · evaluation query {query_qid}: ✓ relevant / ✗ not relevant"
    return items, ", ".join(resp.query_tags), timings, choices


def search_handler(state: DemoState, image, task: str, rep: str, k: int, index: str = "flat",
                   rerank=(), feedback=None,
                   query_qid: int | None = None) -> tuple[list[tuple[str, str]], str, str]:
    """(gallery items (path, caption), query tags, timings or a ⚠ message)."""
    return run_search(state, image, task, rep, k, index, rerank, feedback, query_qid)[:3]


def add_handler(state: DemoState, image) -> str:
    if image is None:
        return "Upload a photo first."
    try:
        return f"Added as #{state.add(image)}"
    except Exception as e:  # nothing was added; say why
        return f"⚠ could not add the photo ({type(e).__name__}): {e}"


def reps_for_task(cfg: dict, available: list[str], task: str) -> list[str]:
    return [r for r in cfg["tasks"][task]["allowed"] if r in available]


def _ap_column(cfg: dict, rep: str) -> str | None:
    """The AP column of the per-query CSV: the capped one when present (older CSVs only have
    ap); None if `rep` has not been evaluated yet."""
    path = resolve_path(cfg, "results") / "per_query" / f"semantic_{rep}.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    capped = f"ap@{cfg['eval']['capped_ap_k']}_capped"
    return capped if capped in header else "ap"


def hard_queries(cfg: dict, rep: str) -> list[list]:
    """[qid, AP@K capped (AP in older CSVs)] for the hardest semantic queries of `rep`
    (empty if not evaluated yet)."""
    col = _ap_column(cfg, rep)
    if col is None:
        return []
    path = resolve_path(cfg, "results") / "per_query" / f"semantic_{rep}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = [(int(r["qid"]), float(r[col])) for r in csv.DictReader(f)]
    rows = sorted((r for r in rows if not math.isnan(r[1])), key=lambda r: (r[1], r[0]))
    return [[qid, round(ap, 4)] for qid, ap in rows[:cfg["demo"]["hard_queries"]]]


def hard_queries_header(cfg: dict, rep: str) -> list[str]:
    """Dataframe headers for hard_queries: the AP column is named like hard_queries_label does."""
    col = _ap_column(cfg, rep)
    return ["qid", f"AP@{cfg['eval']['capped_ap_k']} (capped)" if col not in (None, "ap") else "AP"]


def hard_queries_label(task: str, rep: str, cfg: dict | None = None) -> str:
    col = _ap_column(cfg, rep) if cfg is not None else None
    what = f"AP@{cfg['eval']['capped_ap_k']} (capped)" if col not in (None, "ap") else "AP"
    label = f"Hard semantic queries for {rep} (lowest {what}); click a row to load it"
    if task != "semantic":
        label += ". AP comes from the semantic evaluation, not the similar task"
    return label


def query_image_path(cfg: dict, qid: int) -> Path:
    root = resolve_path(cfg, "data")
    files = {r["image_id"]: r["file_name"] for r in read_manifest(root / "queries_semantic.json")}
    return root / "val2017" / files[int(qid)]


# ---- Compare tab: several configurations side by side ----------------------------------------

@dataclass(frozen=True)
class Truth:
    """What counts as a right answer for the photo on screen, when the demo knows it.
    semantic: results graded by category overlap (as in the evaluation);
    similar: `targets` are the original / same-scene gallery images."""
    kind: str
    categories: tuple[int, ...] = ()
    targets: tuple[int, ...] = ()
    note: str = ""


def _judge(state: DemoState, truth: Truth | None, results) -> tuple[list[str], str, float | None]:
    """(caption prefix per result, summary, score: share relevant or 1 / target rank)."""
    if truth is None or not results:
        return [""] * len(results), "", None
    if truth.kind == "semantic":
        gains = state.gains_for(truth.categories)
        threshold = state.cfg["eval"]["semantic_binary_threshold"]
        ok = [gains.get(r.image_id, 0.0) >= threshold for r in results]
        return ["✓ " if o else "✗ " for o in ok], f"{sum(ok)}/{len(ok)} relevant", \
            sum(ok) / len(ok)
    targets = set(truth.targets)
    hits = [r.rank for r in results if r.image_id in targets]
    summary = f"target at #{hits[0]}" if hits else f"target not in top {len(results)}"
    return ["★ " if r.image_id in targets else "" for r in results], summary, \
        1.0 / hits[0] if hits else 0.0


def _compare_row(state: DemoState, image, task: str, label: str, k: int,
                 truth: Truth | None, feedback=None) -> dict:
    note = None
    try:
        rep, index, rerank = parse_config(label)
        if "rocchio" in rerank and feedback is None:
            if truth is None:
                return {"label": label, "items": [], "score": None, "flow": None,
                        "header": f"⚠ **{label}**: Rocchio needs feedback. Pick an example with "
                                  f"a known answer (the feedback is then simulated from it, as "
                                  f"in the evaluation), or mark results in the Search tab."}
            feedback, note = _simulated_feedback(state, image, task, rep, index, rerank, truth)
        with state.lock:
            resp = state.engine.search(SearchRequest(image, task, int(k), rep, index=index,
                                                     rerank=rerank, feedback=feedback))
    except Exception as e:  # one bad configuration must not stop the others
        msg = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
        return {"label": label, "items": [], "header": f"⚠ **{label}**: {msg}", "score": None}
    results = [r for r in resp.results if state.path_of(r.image_id) is not None]
    prefixes, summary, score = _judge(state, truth, results)
    items = [(str(state.path_of(r.image_id)), f"{p}#{r.rank} · {r.score:.3f}")
             for p, r in zip(prefixes, results)]
    parts = [f"**{label}**"] + ([summary] if summary else []) + \
        [f"search {resp.timings_ms['search']:.1f} ms"]
    if rerank:
        parts.append(f"re-rank {resp.timings_ms['rerank']:.1f} ms")
    parts += ([note] if note else []) + list(resp.notes)
    flow = _rerank_flow(state, image, task, rep, index, rerank, label, results, prefixes,
                        summary, truth) if rerank and results else None
    return {"label": label, "items": items, "header": " · ".join(parts), "score": score,
            "flow": flow}


def _relevant(state: DemoState, truth: Truth, image_id: int) -> bool:
    if truth.kind == "semantic":
        gain = state.gains_for(truth.categories).get(image_id, 0.0)
        return gain >= state.cfg["eval"]["semantic_binary_threshold"]
    return image_id in truth.targets


def _simulated_feedback(state: DemoState, image, task: str, rep: str, index: str, rerank,
                        truth: Truth) -> tuple[tuple[list[int], list[int]], str]:
    """Rocchio feedback as in the evaluation: the top rerank.rocchio.feedback_depth results
    (before Rocchio) judged by the known answer. ((relevant, not relevant), note)."""
    n = int(state.cfg["rerank"]["rocchio"]["feedback_depth"])
    others = tuple(r for r in rerank if r != "rocchio")
    with state.lock:
        resp = state.engine.search(SearchRequest(image, task, n, rep, index=index, rerank=others))
    ids = [r.image_id for r in resp.results]
    rel = [i for i in ids if _relevant(state, truth, i)]
    nonrel = [i for i in ids if i not in set(rel)]
    note = (f"feedback simulated from the known answer: {len(rel)} relevant, {len(nonrel)} not "
            f"in the top {len(ids)}")
    return (rel, nonrel), note


def _diversity(state: DemoState, rep: str, ids: list[int]) -> float | None:
    """Mean cosine similarity between the results (lower = more varied), or None."""
    line = vector_line(rep)
    if line is None or len(ids) < 2:
        return None
    try:
        v = state.engine.vectors_of(line, ids)
    except (KeyError, IndexError):  # e.g. a photo added after the vectors were cached
        return None
    sims = v @ v.T
    n = len(ids)
    return float((sims.sum() - sims.trace()) / (n * (n - 1)))


def _rerank_flow(state: DemoState, image, task: str, rep: str, index: str, rerank, label: str,
                 results, prefixes, summary: str, truth: Truth | None) -> dict | None:
    """The same search without re-ranking (deep enough to find where new results came from),
    and how each result moved: {base, before, after, moves, summary, html}."""
    from src.demo_flow import base_label
    base = base_label(label)
    depth = max(int(state.cfg["demo"]["compare"]["flow_depth"]), len(results))
    try:
        with state.lock:
            resp = state.engine.search(SearchRequest(image, task, depth, rep, index=index))
    except Exception as e:  # the re-ranked row is still shown; only the chart is missing
        log.warning("rank flow for %s failed: %s", label, e)
        return None
    k = len(results)
    deep = [r for r in resp.results if state.path_of(r.image_id) is not None]
    top = deep[:k]
    before_marks, before_summary, _ = _judge(state, truth, top)
    before = [{"id": r.image_id, "path": str(state.path_of(r.image_id)), "mark": m}
              for m, r in zip(before_marks, top)]
    after = [{"id": r.image_id, "path": str(state.path_of(r.image_id)), "mark": m}
             for m, r in zip(prefixes, results)]
    moves = rank_moves([r.image_id for r in deep], [r.image_id for r in results], k)
    text = move_summary(moves)
    if summary:
        text += f" · {before_summary} → {summary}"
    if "mmr" in rerank:
        d0 = _diversity(state, rep, [r.image_id for r in top])
        d1 = _diversity(state, rep, [r.image_id for r in results])
        if d0 is not None and d1 is not None:
            text += f" · mean similarity between results {d0:.2f} → {d1:.2f} (lower = more varied)"
    return {"base": base, "before": before, "after": after, "moves": moves, "summary": text,
            "html": rank_flow_html(before, after, moves, base, label)}


def mark_best(rows: list[dict]) -> None:
    """Flag the rows with the highest score (and say so in their header), when they differ."""
    scores = [r["score"] for r in rows if r.get("score") is not None]
    top = max(scores) if len(scores) > 1 and max(scores) > min(scores) else None
    for r in rows:
        r["best"] = top is not None and r.get("score") == top
        if r["best"]:
            r["header"] += " · 🏆 best"


def compare_search(state: DemoState, image, task: str, labels: list[str], k: int,
                   truth: Truth | None = None, feedback=None) -> list[dict]:
    """One row per configuration label ('fusion@hnsw+aqe' as in the evaluation):
    {label, items [(path, caption)], header (markdown), score, best, flow}. flow (re-ranked
    rows only): how the results moved against the same search without re-ranking.
    feedback: Rocchio's (relevant ids, non-relevant ids)."""
    truth = truth if truth is not None and truth.kind == task else None  # judged by its task
    rows = [_compare_row(state, image, task, label, k, truth, feedback) for label in labels]
    mark_best(rows)
    return rows


def compare_both(state: DemoState, image, semantic: list[str], similar: list[str], k: int,
                 truth: Truth | None = None) -> dict[str, list[dict]]:
    """One search, both tasks: {"semantic": rows, "similar": rows}; the UI shows one of them."""
    return {"semantic": compare_search(state, image, "semantic", list(semantic or []), k, truth),
            "similar": compare_search(state, image, "similar", list(similar or []), k, truth)}


def _runnable(state: DemoState, task: str, label: str) -> bool:
    try:
        rep, index, rerank = parse_config(label)
    except ValueError:
        return False
    engine = state.engine
    return (rep in reps_for_task(state.cfg, engine.available(), task)
            and index in engine.index_kinds(rep) and (not rerank or engine.can_rerank(rep)))


def compare_choices(state: DemoState, task: str) -> list[str]:
    """Configurations the Compare tab offers for `task`: each representation, its built ANN
    indexes and its re-rankers. Rocchio rows need feedback: simulated from a known answer."""
    out = []
    for rep in reps_for_task(state.cfg, state.engine.available(), task):
        out.append(rep)
        out += [f"{rep}@{kind}" for kind in state.engine.index_kinds(rep)[1:]]
        if state.engine.can_rerank(rep):
            out += [f"{rep}+aqe", f"{rep}+mmr", f"{rep}+rocchio"]
    return out


def preset_configs(state: DemoState, name: str) -> tuple[str, list[str]]:
    """(task, the preset's configurations this gallery can run)."""
    for preset in state.cfg["demo"]["compare"]["presets"]:
        if preset["name"] == name:
            task = preset["task"]
            return task, [c for c in preset["configs"] if _runnable(state, task, c)]
    raise KeyError(name)


def _open(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def load_example(state: DemoState, ex: dict):
    """(image, Truth, task, source gallery id or None) for one demo.examples entry. kinds:
    semantic_query (val2017 evaluation query), box_query (crop: true = cut to the object box),
    gallery (an optional `edit` is applied), holidays_query (targets: the rest of its group)."""
    kind, image_id, task = ex["kind"], int(ex["image_id"]), ex["task"]
    root = resolve_path(state.cfg, "data")
    if kind == "semantic_query":
        rec = {q["image_id"]: q for q in state.manifest("queries_semantic.json")}[image_id]
        truth = Truth("semantic", categories=tuple(rec["categories"]),
                      note=f"evaluation query {image_id}")
        return _open(root / "val2017" / rec["file_name"]), truth, task, None
    if kind == "box_query":
        rec = {q["image_id"]: q for q in state.manifest("queries_box.json")}[image_id]
        img = _open(root / "val2017" / rec["file_name"])
        if ex.get("crop"):
            img = img.crop(tuple(rec["crop"]))
        name = state.category_name(rec["category"])
        truth = Truth("semantic", categories=(rec["category"],),
                      note=f"box query {image_id}: relevant = has a {name} (the boxed object)")
        return img, truth, task, None
    if kind in ("gallery", "holidays_query"):
        path = state.path_of(image_id)
        if path is None:
            raise ValueError(f"image {image_id} is not in the gallery")
        img = _open(path)
        if kind == "holidays_query":
            group = {r["image_id"]: r.get("group") for r in state.manifest("gallery.json")}
            targets = tuple(i for i, g in group.items()
                            if g is not None and g == group.get(image_id) and i != image_id)
            note = (f"Holidays query {image_id}: targets = the other photos of its scene "
                    f"(the query photo is in the gallery too, so it comes first)")
            return img, Truth("similar", targets=targets, note=note), task, image_id
        if ex.get("edit"):
            img = apply_edit(img, ex["edit"], state.cfg["edits"])
        note = f"gallery image {image_id}" + (f" after a {ex['edit']} edit" if ex.get("edit") else "")
        return img, Truth("similar", targets=(image_id,), note=note), task, image_id
    raise ValueError(f"unknown example kind {kind!r}")


def example_groups(cfg: dict) -> list[dict]:
    """demo.examples as [{feature, note, examples}], one group per feature to show. An entry
    without `examples` is a single example; consecutive ones share an "Other examples" group."""
    groups: list[dict] = []
    for entry in cfg["demo"].get("examples") or []:
        if "examples" in entry:
            groups.append({"feature": entry["feature"], "note": entry.get("note", ""),
                           "examples": list(entry["examples"])})
        else:
            if not groups or groups[-1]["feature"] != "Other examples":
                groups.append({"feature": "Other examples", "note": "", "examples": []})
            groups[-1]["examples"].append(entry)
    return groups


def apply_demo_edit(state: DemoState, image, edit: str, source: int | None):
    """(edited image, Truth or None, message): the evaluation's edit, applied to the photo on
    screen; the original is the target when it is in the gallery."""
    if image is None:
        return None, None, "Upload a photo first."
    edited = apply_edit(image, edit, state.cfg["edits"])
    if source is None:
        return edited, None, (f"Applied {edit}. No target is marked: the demo does not know which "
                              f"gallery image this photo is. Add the original first to see "
                              f"where it ranks.")
    return edited, Truth("similar", targets=(int(source),),
                         note=f"gallery image {source} after a {edit} edit"), \
        f"Applied {edit}; target = gallery image {source}."



def after_upload(now: float, set_at: float | None, window: float, truth: Truth | None,
                 source: int | None, pinned):
    """(truth, source) once the editor reports an upload. Gradio also reports one (or several)
    right after the demo itself fills the editor, so an upload within `window` seconds of that
    (`set_at`) keeps the answer; a new photo has none, unless photos were added as the targets
    (`pinned`: an id or a tuple of ids). The editor is not read here: reading it while Gradio re-uploads the same file
    can fail on Windows and break the next search."""
    if set_at is not None and now - set_at < window:
        return truth, source
    if pinned is None or pinned == ():
        return None, None
    ids = tuple(int(i) for i in pinned) if isinstance(pinned, (list, tuple)) else (int(pinned),)
    which = f"the photo added as #{ids[0]}" if len(ids) == 1 else \
        f"the {len(ids)} photos just added (#{ids[0]}–#{ids[-1]})"
    return Truth("similar", targets=ids, note=f"target = {which}"), None


def query_truth(state: DemoState, qid: int | None) -> Truth | None:
    """The answer for a semantic evaluation query loaded from the hard-queries panel."""
    if qid is None:
        return None
    cats = {q["image_id"]: q["categories"] for q in state.manifest("queries_semantic.json")}
    if int(qid) not in cats:
        return None
    return Truth("semantic", categories=tuple(cats[int(qid)]), note=f"evaluation query {qid}")


def add_photos(state: DemoState, paths) -> tuple[list[int], str]:
    """Add image files to the gallery (searchable at once, kept across restarts, never in the
    evaluation): (new ids, message)."""
    if not paths:
        return [], "Choose one or more photos first."
    ids, failed = [], []
    for path in paths:
        try:
            with Image.open(path) as img:
                img.load()
                ids.append(state.add(img))
        except Exception as e:  # unreadable file or failed add: report it, keep going
            log.warning("could not add %s: %s", path, e)
            failed.append(Path(path).name)
    msg = (f"Added {len(ids)} photo{'s' if len(ids) != 1 else ''}"
           + (f": {', '.join(f'#{i}' for i in ids)}" if ids else ""))
    if failed:
        msg += f". Could not read: {', '.join(failed)}"
    return ids, msg + "."


def user_photos(state: DemoState, n: int) -> list[tuple[str, str]]:
    """The last `n` photos added from the demo, newest first: [(path, '#id')]."""
    out = []
    for rec in reversed(state.user.records()):
        path = state._user_files.get(rec["image_id"])
        if path is not None and path.is_file():
            out.append((str(path), f"#{rec['image_id']}"))
        if len(out) >= n:
            break
    return out
