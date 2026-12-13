# Capped AP, IVF-PQ tuning and hard-query diagnosis Implementation Plan

> **Note (2026-12-13):** the showcase (`scripts/showcase.py`, its results and the showcase-failure
> part of the diagnosis) stayed a local, personal evaluation and is not in the repository. The
> Commons client moved to `src/commons.py`, which only the diagnosis probes use.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a depth-capped AP next to mAP, tune IVF-PQ from a recorded sweep, and explain the hardest semantic queries with measured traits and probe photos, then put the 40k results in both READMEs.

**Architecture:** Metrics stay in `src/metrics.py` and flow through `src/evaluate.py` `_graded`; a new `src/rescore.py` fills the new columns from saved TREC runs. Per-model index parameters are resolved in one function in `src/index.py` that every build and load goes through. The sweep (`src/ann_tuning.py` + `scripts/tune_ivfpq.py`) and the diagnosis (`src/diagnose.py` + `scripts/diagnose.py`) are new, logic in `src/`, wiring in `scripts/`, like the rest of the project.

**Tech Stack:** Python 3.11+/3.12, numpy, FAISS (`IndexIVFPQ`, `IndexRefineFlat`), Pillow, pytest; Wikimedia Commons API through the existing showcase client.

**Spec:** `docs/superpowers/specs/2026-12-04-metrics-ivfpq-diagnosis-design.md`

## Global Constraints

- New per-query column `ap@100_capped`, summary column `map@100_capped`; also `p@10` (per query and mean). `ap` / `map` keep their current meaning.
- `ap@100_capped = (Σ over relevant ranks i ≤ K of precision@i) / min(R, K)`, K = `eval.capped_ap_k` (100). R = 0 → nan, counted in `n_skipped`. Missing ranks (ranking shorter than K) count as non-relevant. `search.eval_depth < K` → error.
- Relevance for the new columns uses the same rule as `map` (semantic: gain ≥ `eval.semantic_binary_threshold`, i.e. qrels grade ≥ `TREC_REL_LEVEL`; box: the boxed category).
- Every parameter goes in `configs/default.yaml` (new keys: `eval.capped_ap_k`, `index.ivfpq.overrides`, `index.ivfpq.refine_k_factor`, `ann_tuning.*`, `diagnosis.*`).
- IVF-PQ bar: `recall_loss@10 ≤ 0.10`; sweep `nprobe` {8, 16, 32, 64, 128} × `m` {32, 64}, `nbits` 8, `nlist` default; refine `k_factor` {2, 4, 8} only if no unrefined row meets the bar below flat's median latency.
- Search timing on one CPU thread (`faiss.omp_set_num_threads(1)`), as `05_evaluate.py` does.
- Box areas are always bounding-box `w × h` / image area, never the segmentation `area` field; crowd boxes excluded (as `load_coco_instances` already does).
- Old numbers stay readable: `results/archive/summary_2026-11-30_committed.csv` (HEAD) and `results/archive/summary_2026-12-04_before_tuning.csv` (working tree) are written before any rescore or rerun.
- Text I/O with `encoding="utf-8"`; paths via `pathlib`, stored `.as_posix()`.
- README.md and README.zh-TW.md change together; HANDOFF.md gets a Traditional Chinese entry.
- **No commits.** The user commits; this repo is on `main`. Each task ends with a green unit suite instead of a commit.
- Test command: `.venv/Scripts/python -m pytest -q -m "not models and not smoke"`; smoke: `-m smoke`.

## Review Focus

1. Per-query CSVs written before this change (no `ap@100_capped` column) must still drive the demo's hard-query list and `per_query_sort_key`, falling back to `ap`. → tests in Task 1.
2. A ranking shorter than K (an ANN index returning fewer hits, a tiny gallery) and 0 < R < K: denominator is R, missing ranks are misses, never an index error. → tests in Task 1.
3. `--rescore` meeting a summary row whose run file or qrels is missing (phone, deleted runs, similar/holidays sets): leave that row unchanged and print a skip line, never crash or blank existing values. → test in Task 2.
4. A refined IVF-PQ index after save/load, and after the demo adds a photo (`SearchEngine.add_image` replays into ANN indexes): it must still return the new photo. → test in Task 3.
5. A typo in `index.ivfpq.overrides` (unknown representation or unknown key such as `npobe`): stop with an error naming it rather than silently using defaults. → test in Task 3.

---

### Task 1: Capped AP and P@10 in evaluation

**Files:**
- Modify: `src/metrics.py`, `src/evaluate.py` (`_graded`, `per_query_sort_key`, `evaluate_phone` if it builds rows itself), `src/demo.py` (`hard_queries`, `hard_queries_label`), `scripts/05_evaluate.py` (printed keys), `configs/default.yaml` (`eval.capped_ap_k: 100`, `demo.hard_queries` comment)
- Test: `tests/test_metrics.py`, `tests/test_evaluate.py`, `tests/test_demo.py`

**Interfaces:**
- Produces: `capped_average_precision(ranked_rel: Sequence[bool], n_relevant: int, k: int) -> float`; `precision_at_k(ranked_rel: Sequence[bool], k: int) -> float`; `check_capped_depth(cfg: dict) -> int` (returns K, raises `ValueError` mentioning both `search.eval_depth` and `eval.capped_ap_k` when depth < K). Per-query keys `"ap@100_capped"` and `"p@10"`; summary keys `"map@100_capped"` and `"p@10"`. The column name is built as `f"ap@{k}_capped"` / `f"map@{k}_capped"`.

- [ ] **Step 1: Write the failing metric tests** (`tests/test_metrics.py`)

```python
def test_capped_ap_reaches_one_when_top_k_is_all_relevant_and_r_exceeds_k():
    assert capped_average_precision([True] * 100, n_relevant=1711, k=100) == 1.0

def test_capped_ap_equals_ap_when_r_is_below_k():
    rel = [True, False, True] + [False] * 97
    assert capped_average_precision(rel, 2, 100) == pytest.approx(average_precision(rel, 2))

def test_capped_ap_counts_missing_ranks_as_misses():
    assert capped_average_precision([True, True], n_relevant=5, k=100) == pytest.approx(2 / 5)

def test_capped_ap_ignores_hits_below_k():
    assert capped_average_precision([False] * 100 + [True], n_relevant=1, k=100) == 0.0

def test_capped_ap_is_nan_without_relevant_images():
    assert math.isnan(capped_average_precision([False] * 10, 0, 100))

def test_precision_at_k_short_ranking():
    assert precision_at_k([True, True, False], 10) == pytest.approx(0.2)
```

- [ ] **Step 2: Run them, expect ImportError / NameError**

Run: `.venv/Scripts/python -m pytest -q tests/test_metrics.py`

- [ ] **Step 3: Implement both functions in `src/metrics.py`** (trec_eval-style docstring; truncate `ranked_rel` to `k`).

- [ ] **Step 4: Write the failing evaluation and demo tests**

`tests/test_evaluate.py` (use the existing fake gallery / engine fixtures there):
- `test_semantic_rows_and_summary_have_capped_ap_and_p10`: rows contain `"ap@100_capped"` and `"p@10"`; summary has `"map@100_capped"` and `"p@10"`; `"map"` value unchanged from before (compare to `average_precision` on the same ranking).
- `test_capped_depth_check_rejects_shallow_eval_depth`: `cfg["search"]["eval_depth"] = 50` → `check_capped_depth(cfg)` raises `ValueError`.
- `test_sort_key_prefers_capped_ap_and_falls_back_to_ap`: rows `{"ap": 0.01, "ap@100_capped": 0.9}` and `{"ap": 0.5, "ap@100_capped": 0.1}` → the second sorts first; rows with only `"ap"` keep the old order.

`tests/test_demo.py`:
- `test_hard_queries_sorts_by_capped_ap`: write a per-query CSV with both columns; the returned list is ordered by `ap@100_capped` and its second element is that value.
- `test_hard_queries_reads_old_csv_without_capped_column`: CSV with only `qid,ap,ndcg@10` still returns rows ordered by `ap`.

- [ ] **Step 5: Run them, expect failures on the missing keys**

- [ ] **Step 6: Implement**
  - `_graded`: call `check_capped_depth(cfg)` once; add both per-query columns (relevance `g >= threshold`, same `n_rel`) and both means via `mean_ignore_nan`. `n_skipped` stays the count from `ap` (they skip the same queries).
  - `per_query_sort_key`: use `ap@100_capped`, else `ap`, else `rr`.
  - `hard_queries`: read `ap@100_capped` when the CSV header has it, else `ap`; `hard_queries_label` says "lowest AP@100 (capped)" vs "lowest AP" accordingly (pass the column name back, or check the header in both).
  - `05_evaluate.py`: semantic-family print keys become `("ndcg@10", "map@100_capped", "p@10", "map")`.

- [ ] **Step 7: Run the unit suite, expect all green**

Run: `.venv/Scripts/python -m pytest -q -m "not models and not smoke"`

---

### Task 2: `--rescore` from saved runs, and the archived summaries

**Files:**
- Create: `src/rescore.py`
- Modify: `scripts/05_evaluate.py` (`--rescore` flag), `src/trec.py` (readers, if none exist)
- Create (data): `results/archive/summary_2026-11-30_committed.csv`, `results/archive/summary_2026-12-04_before_tuning.csv`
- Test: `tests/test_rescore.py`

**Interfaces:**
- Consumes: `capped_average_precision`, `precision_at_k`, `check_capped_depth` (Task 1); `TREC_REL_LEVEL` (`src/trec.py`).
- Produces:
  - `read_run(path: Path) -> dict[str, list[int]]` (qid → doc ids in rank order; sort by the rank column).
  - `read_relevant(path: Path, min_grade: int) -> dict[str, set[int]]`.
  - `rescore_rows(rows: list[dict], run: dict[str, list[int]], relevant: dict[str, set[int]], k: int) -> list[dict]` — returns copies of `rows` with `ap@{k}_capped` and `p@10` set; every other key untouched; a qid absent from `relevant` gets nan.
  - `rescore_results(results: Path, cfg: dict) -> list[str]` — for every `summary.csv` row whose set is semantic / box / box_full / phone and whose `runs/<set>_<config>.run`, qrels and `per_query/<set>_<config>.csv` all exist: rewrite the per-query CSV (re-sorted with `per_query_sort_key`) and set `map@100_capped`, `p@10` on that summary row through `_update_summary`. Returns one log line per row (`"rescored …"` / `"skip …: no run file"`).
  - Qrels per set: semantic → `runs/semantic.qrels`, `min_grade=TREC_REL_LEVEL`; box / box_full → `runs/box.qrels`, `min_grade=1`; phone → `results/phone/qrels.txt`, with the threshold `evaluate_phone` uses for its AP.

- [ ] **Step 1: Write the failing tests** (`tests/test_rescore.py`, files in `tmp_path`)
  - `test_read_run_orders_by_rank`: lines written out of order come back in rank order.
  - `test_rescore_rows_adds_columns_and_keeps_others`: input row `{"qid": "1", "ap": 0.04, "ndcg@10": 0.7}`, run with the first 100 docs all relevant, R = 1711 → `ap@100_capped == 1.0`, `p@10 == 1.0`, `ap == 0.04`, `ndcg@10 == 0.7`.
  - `test_rescore_matches_native_evaluation`: run `evaluate_semantic` on the fake gallery with `runs_dir`, write qrels with `write_semantic_qrels`, blank the new columns, rescore → equal to the native values (`pytest.approx`, nan-aware).
  - `test_rescore_results_skips_rows_without_run_files`: a summary with a `semantic,clip` row (run present) and a `phone,clip` row (no run) → semantic row gets values, phone row identical to before, log contains `"skip phone"`; similar rows untouched.

- [ ] **Step 2: Run, expect ImportError**

- [ ] **Step 3: Implement `src/rescore.py` and the `--rescore` flag** (`05_evaluate.py --rescore` calls `rescore_results`, prints the log, exits without running any search).

- [ ] **Step 4: Run the unit suite, expect green**

- [ ] **Step 5: Archive the old summaries, then rescore the real results**

```bash
mkdir -p results/archive
git show HEAD:results/summary.csv > results/archive/summary_2026-11-30_committed.csv
cp results/summary.csv results/archive/summary_2026-12-04_before_tuning.csv
PYTHONUTF8=1 .venv/Scripts/python scripts/05_evaluate.py --rescore
```

Expected: a "rescored" line per semantic/box/box_full row; `map@100_capped` for `semantic,fusion` well above its `map` (≈0.04); `git diff --stat results/summary.csv` shows only added columns' values changing (check with a short pandas/csv comparison that no pre-existing cell changed).

---

### Task 3: Per-model IVF-PQ parameters and the refine option

**Files:**
- Modify: `src/index.py` (`index_params`, `build_index`, `load_index`, `FaissANNIndex`), `src/pipeline.py:124`, `scripts/04_build_index.py:43`, `src/integrity.py:219`, `configs/default.yaml` (`index.ivfpq.overrides: {}`, `index.ivfpq.refine_k_factor: null`)
- Test: `tests/test_index_kinds.py`

**Interfaces:**
- Produces:
  - `index_params(cfg: dict, kind: str, rep: str | None = None) -> dict` — `cfg["index"][kind]` without the `overrides` key, updated with `cfg["index"][kind]["overrides"][rep]` when present. Raises `ValueError` naming the bad entry for an override representation not in `pipeline.DENSE` or a key not among the kind's own keys.
  - `build_index(kind, vectors, ids, metric, cfg, seed=0, rep: str | None = None)` and `load_index(directory, cfg=None, rep: str | None = None)` both use `index_params`.
  - `FaissANNIndex` IVF-PQ: when `params.get("refine_k_factor")` is truthy, the built index is `faiss.IndexRefineFlat(ivfpq)` with `k_factor` set; `nprobe` is applied to the inner IVF index (`faiss.extract_index_ivf`); `k_factor` is a search-time parameter (re-applied after load from the config, like `nprobe`).

- [ ] **Step 1: Write the failing tests** (reuse the random-vector helpers in `tests/test_index_kinds.py`)
  - `test_index_params_applies_override_for_one_rep`: overrides `{"siglip": {"m": 64, "nprobe": 32}}` → siglip gets m 64 / nprobe 32, clip gets the shared values, and `"overrides"` is not in either result.
  - `test_index_params_rejects_unknown_override_key`: `{"clip": {"npobe": 4}}` → `ValueError` whose message contains `npobe`.
  - `test_index_params_rejects_unknown_rep`: `{"clipp": {"m": 64}}` → `ValueError` containing `clipp`.
  - `test_refined_ivfpq_recovers_exact_top10`: 2,000 random unit vectors, d 64, m 8, nprobe = nlist, `refine_k_factor` 8 → top 10 equals flat's for 20 queries; and is a strict improvement in overlap over the unrefined index at nprobe 1 (assert ≥).
  - `test_refined_ivfpq_save_load_and_add`: save, `load_index(dir, cfg, rep)`, `add` one new vector, search it → it ranks first.
  - `test_load_index_uses_rep_override_nprobe`: build, save, load with an override `nprobe` 16 → `faiss.extract_index_ivf(idx.index).nprobe == 16`.

- [ ] **Step 2: Run, expect failures**

- [ ] **Step 3: Implement**, then pass `rep` at the three call sites (`pipeline.index_for` passes `rep`, `04` passes `rep`, `integrity` passes `rep`).

- [ ] **Step 4: Run the unit suite and the smoke test, expect green**

Run: `.venv/Scripts/python -m pytest -q -m "not models and not smoke"` then `-m smoke`.

---

### Task 4: The IVF-PQ sweep, the choice, and the `@ivfpq` rerun

**Files:**
- Create: `src/ann_tuning.py`, `scripts/tune_ivfpq.py`
- Modify: `src/evaluate.py` (extract query builders and the recall-loss formula), `configs/default.yaml` (`ann_tuning` section, then the chosen `index.ivfpq` values)
- Create (data): `results/ann_tuning/ivfpq_sweep.csv`
- Test: `tests/test_ann_tuning.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `index_params`, `FaissANNIndex.build` with `refine_k_factor` (Task 3).
- Produces:
  - In `src/evaluate.py`: `semantic_items(queries, gallery, image_root, threshold) -> list[EvalQuery]` and `similar_items(gallery, image_root, cfg, n) -> tuple[list[EvalQuery], list[tuple[int, str]]]`, used by `evaluate_semantic` / `evaluate_similar` (behavior unchanged); `recall_loss(approx_top: Sequence[int], exact_top: Sequence[int]) -> float` used by `run_config`.
  - In `src/ann_tuning.py`:
    - `sweep_grid(cfg: dict, refine: bool) -> list[dict]` — the settings from `cfg["ann_tuning"]` (`nprobe`, `m`, `refine_k_factor` lists, `bar: 0.10`, `models: {clip: semantic, siglip: semantic, dinov2: similar}`).
    - `evaluate_setting(vectors, ids, queries, exact_top10, params, depth) -> dict` — builds the index (timing it), searches each query one at a time at `depth` (= `search.eval_depth`), returns `{recall_loss@10, latency_median_ms, latency_p95_ms, index_mb, build_s}`; size from saving into a temp dir and `index_size_bytes`.
    - `choose_setting(rows: list[dict], bar: float, flat_median_ms: float) -> tuple[dict, str]` — rule from the spec: rows with `recall_loss@10 ≤ bar` and latency below flat; prefer no refine; among those the lowest median latency; with refine the smallest `k_factor`, ties by latency; none → lowest `recall_loss@10` with reason `"no setting met the bar"`. Returns (row, reason).
  - `scripts/tune_ivfpq.py [--models clip siglip dinov2] [--refine]`: embeds the 05 query sets once per model (encoder + `preprocess` as `SearchEngine.search` does), computes flat top 10 and flat latency once, writes/merges `results/ann_tuning/ivfpq_sweep.csv` (columns: `model, m, nbits, nlist, nprobe, refine_k_factor, recall_loss@10, latency_median_ms, latency_p95_ms, index_mb, build_s, n_queries`, plus a `flat` row per model), prints the choice and reason per model.

- [ ] **Step 1: Write the failing tests**
  - `tests/test_evaluate.py::test_recall_loss_counts_missing_top10`: `recall_loss([1,2,3], [1,2,4])` ≈ 1/3; empty exact → 0.0.
  - `tests/test_ann_tuning.py::test_choose_prefers_unrefined_fastest_under_bar`; `::test_choose_falls_back_to_smallest_k_factor`; `::test_choose_reports_when_nothing_meets_bar` (reason string asserted); `::test_choose_ignores_rows_slower_than_flat`.
  - `::test_evaluate_setting_on_random_vectors`: returns all five keys, `0 ≤ recall_loss@10 ≤ 1`, p95 ≥ median.
  - `::test_sweep_grid_adds_refine_rows_only_when_asked`.

- [ ] **Step 2: Run, expect failures**

- [ ] **Step 3: Implement** (refactor `evaluate_semantic` / `evaluate_similar` / `run_config` onto the extracted helpers first, run the existing evaluation tests, then add `src/ann_tuning.py` and the script).

- [ ] **Step 4: Run the unit suite and smoke test, expect green**

- [ ] **Step 5: Run the sweep on the real 40k cache** (background, single thread)

```bash
PYTHONUTF8=1 .venv/Scripts/python scripts/tune_ivfpq.py --models clip siglip dinov2
```

Expected: 10 rows + 1 flat row per model; the current setting (m 32, nprobe 8) reproduces `recall_loss@10` ≈ 0.47 (clip) / 0.52 (siglip) from `summary.csv`, within ±0.03. If not, stop and find why before choosing.
If any model has no unrefined row meeting the bar below flat latency: rerun with `--refine` for those models.

- [ ] **Step 6: Write the chosen settings into `configs/default.yaml`** (shared values plus `overrides` for models that differ; a comment naming `results/ann_tuning/ivfpq_sweep.csv`), rebuild and rerun:

```bash
PYTHONUTF8=1 .venv/Scripts/python scripts/04_build_index.py --index ivfpq --models clip siglip dinov2
PYTHONUTF8=1 .venv/Scripts/python scripts/05_evaluate.py --configs clip@ivfpq siglip@ivfpq --tasks semantic
PYTHONUTF8=1 .venv/Scripts/python scripts/05_evaluate.py --configs dinov2@ivfpq --tasks similar
PYTHONUTF8=1 .venv/Scripts/python scripts/check_data.py
```

Expected: new `@ivfpq` rows with `recall_loss@10` matching the sweep's chosen row (±0.02); every other summary row unchanged; check_data passes.

---

### Task 5: Hard-query traits and the category table

**Files:**
- Create: `src/diagnose.py`, `scripts/diagnose.py` (stage `traits`), `configs/default.yaml` (`diagnosis` section: `dir: results/diagnosis`, `representation: fusion`, `cross_check: [clip, siglip, dinov2]`, `n_hard: 50`, `tag_top_n` taken from `tags.top_n`)
- Create (data): `results/diagnosis/query_traits.csv`, `box_traits.csv`, `categories.csv`, `trait_comparison.csv`
- Test: `tests/test_diagnose.py`

**Interfaces:**
- Consumes: per-query CSVs with `ap@100_capped` (Tasks 1–2); `load_coco_instances(path, with_boxes=True)` (boxes are `[cat, x, y, w, h, seg_area]`; use `w*h`, never index 5).
- Produces:
  - `box_traits(rec: dict, query_cats: set[int]) -> dict` → `largest_box_frac`, `smallest_class_frac`, `n_objects`; a query category without any non-crowd box → that category is ignored for `smallest_class_frac`; none left → nan.
  - `target_box_frac(rec: dict, category: int) -> float` — largest `w*h` box of that category / image area (same per-category definition as `smallest_class_frac`).
  - `is_grayscale(img: Image.Image) -> bool` (mode `L`/`LA`, or RGB with all channels equal).
  - `tag_hit(tags: list[str], category_names: set[str]) -> bool` (case-insensitive exact term match).
  - `category_freq(gallery: list[dict]) -> dict[int, float]`.
  - `category_table(rows: list[dict], query_cats: dict[str, set[int]], names: dict[int, str]) -> list[dict]` → per category: `n_single`, `capped_ap_single`, `ndcg_single`, `n_all`, `capped_ap_all`, `ndcg_all`.
  - `compare_traits(rows: list[dict], hard_qids: set[str], columns: list[str]) -> list[dict]` → per column: `hard_mean`, `all_mean`, `hard_median`, `all_median` (nan-aware).
  - `scripts/diagnose.py traits`: joins fusion's per-query CSV with traits and the cross-check columns `hard_for_<rep>` (in that rep's bottom `n_hard`); tags come from the `tags` tagger on the query's CLIP embedding (load the engine with `fusion`).

- [ ] **Step 1: Write the failing tests** (hand-built records, no files)
  - `test_box_traits_uses_box_area_not_segmentation`: image 100×100, boxes `[[1, 0,0,50,50, 10], [2, 0,0,10,10, 99]]`, query cats {1, 2} → `largest_box_frac == 0.25`, `smallest_class_frac == 0.01`, `n_objects == 2`.
  - `test_smallest_class_frac_takes_each_category_largest_box`: cat 1 has boxes of frac 0.01 and 0.30, cat 2 one of 0.10 → 0.10.
  - `test_box_traits_nan_when_no_boxes`.
  - `test_target_box_frac_matches_smallest_class_definition`.
  - `test_is_grayscale_rgb_with_equal_channels`; `test_tag_hit_case_insensitive`.
  - `test_category_table_separates_single_and_all`; `test_compare_traits_ignores_nan`.

- [ ] **Step 2: Run, expect ImportError**

- [ ] **Step 3: Implement `src/diagnose.py` and the `traits` stage**

- [ ] **Step 4: Run the unit suite, expect green; run the stage on real data**

Run: `PYTHONUTF8=1 .venv/Scripts/python scripts/diagnose.py traits`
Expected: `query_traits.csv` with 1,000 rows, `box_traits.csv` with 646 rows, the four CSVs present, and a printed comparison table. Print the 5 worst categories with `n_single ≥ 5`.

---

### Task 6: Probe photos, showcase failures and the report

**Files:**
- Create: `src/commons.py` (move the Commons client out of `scripts/showcase.py`: polite GET with Retry-After, `category_files`, plus `file_infos(titles, cfg) -> list[dict]` returning the same record shape as `pick_photos`); `scripts/showcase.py` imports it
- Modify: `scripts/diagnose.py` (stages `candidates`, `probes`, `report`), `configs/default.yaml` (`diagnosis.probes: [{coco: <id>, name: <str>, titles: [...]}]`, `diagnosis.probe_dir: data/diagnosis`), `.gitignore` (`results/diagnosis/report.html`, `data/diagnosis/`)
- Create (data): `results/diagnosis/probes.csv`, `showcase_failures.csv`, `report.html`
- Test: `tests/test_diagnose.py`, `tests/test_showcase.py` (still green after the move)

**Interfaces:**
- Consumes: `capped_average_precision`, `precision_at_k`, `ndcg_at_k`; `category_table` (Task 5); `results/showcase/scores.csv` columns `semantic_same`, `similar_same`.
- Produces:
  - `probe_scores(ranked_ids: list[int], gallery_cats: dict[int, set[int]], category: int, k: int) -> dict` → `ap@{k}_capped`, `p@10`, `ndcg@10` (binary gain: the image has the category).
  - `showcase_failures(rows: list[dict]) -> list[dict]` — rows with `semantic_same == 0` and `similar_same == 0`.
  - Stage `candidates --category <coco id> --commons "<Category:…>"`: prints candidate titles with thumbnail URLs for hand-picking (no download).
  - Stage `probes`: downloads the configured titles (attribution kept in `data/diagnosis/manifest.json`), runs each through fusion, clip, siglip, dinov2 at `eval_depth`, writes `probes.csv` (one row per photo × rep) and prints per category: probe mean vs that category's COCO single-category mean.
  - Stage `report`: `report.html` with the trait comparison, the category table, probe results, and the 6 hardest fusion queries and the showcase failures each with their top 10 thumbnails (embedded base64, like the showcase report).

- [ ] **Step 1: Write the failing tests**
  - `test_probe_scores_binary_gain`: ranking [a, b, c] where a, c have the category and 3 relevant in the gallery → `p@10 == 0.2`, `ap@100_capped == (1 + 2/3) / 3`.
  - `test_showcase_failures_requires_both_tasks_to_miss`.
  - `test_file_infos_builds_records_from_api_pages` (canned API JSON, same assertions style as the existing `pick_photos` tests).

- [ ] **Step 2: Run, expect failures**

- [ ] **Step 3: Implement**, move the client, rerun `tests/test_showcase.py`.

- [ ] **Step 4: Hand-pick the probes.** For each of the 5 worst categories from Task 5: run `candidates`, look at the thumbnails in the browser pane, choose about 10 photos with one clear instance of the category and little else, and write their titles into `diagnosis.probes`. Record the category's Commons category in the same entry.

- [ ] **Step 5: Run `probes` and `report`**

Expected: ≈50 probe photos × 4 reps in `probes.csv`; `report.html` opens in the browser pane (serve it with `python -m http.server` from `results/diagnosis`) and shows every section.

- [ ] **Step 6: Run the unit suite and smoke test, expect green**

---

### Task 7: READMEs and HANDOFF

**Files:**
- Modify: `README.md`, `README.zh-TW.md`, `HANDOFF.md`

- [ ] **Step 1: README results (both languages, same tables).**
  - "Results so far" on the 40k numbers from `results/summary.csv`, with `map@100_capped` and `p@10` next to `ndcg@10` and `map`; one paragraph on why mAP alone is not used at 40k (R median 1,711, ceiling 100/R).
  - Efficiency table: old IVF-PQ rows quoted from `results/archive/summary_2026-11-30_committed.csv`, new rows from the rerun, the chosen parameters and a pointer to `results/ann_tuning/ivfpq_sweep.csv`.
  - Pairs count and leakage note updated to the 40k files (pairs CSV has 20 rows).
  - Replace "scored with trec_eval" with: metrics computed in Python following trec_eval conventions; runs and qrels are written in TREC format.
  - A short "Hard queries" section: the trait comparison headline, the probe finding, and pointers to `results/diagnosis/`.
  - Commands block and "Project layout": `scripts/tune_ivfpq.py`, `scripts/diagnose.py`, `scripts/showcase.py`, `05_evaluate.py --rescore`.

- [ ] **Step 2: HANDOFF.md entry** (Traditional Chinese, dated 2026-12-04): what changed, the chosen IVF-PQ settings and why, the diagnosis findings, the archived summaries, next steps (demo prep and the phone study are the team's).

- [ ] **Step 3: Final check**

Run: `.venv/Scripts/python -m compileall -q app scripts src tests`, the unit suite, the smoke test, and `scripts/check_data.py`. Expected: all pass. Then show the user `git status` and a proposed commit split (one commit per task, Conventional Commits); commit only on their go-ahead.
