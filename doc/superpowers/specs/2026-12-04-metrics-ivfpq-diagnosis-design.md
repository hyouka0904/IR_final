# Capped AP, IVF-PQ tuning and hard-query diagnosis — design

Date: 2026-12-04 · Status: approved 2026-12-04

> **Note (2026-12-13):** the showcase (`scripts/showcase.py`, its results and the showcase-failure
> part of the diagnosis) stayed a local, personal evaluation and is not in the repository. The
> Commons client moved to `src/commons.py`, which only the diagnosis probes use.

## Why

The course grades the 12/23 presentation (15 minutes, design ideas plus a live demo) and the final report
due 1/8 (slides, code, documentation), against the proposal's methods. Three parts of the 40k results do
not support that well yet:

1. **Semantic mAP stopped measuring ranking quality at 40k.** A semantic query has a median of 1,711
   relevant gallery images (min 81, max 23,217). Rankings are 100 deep (`search.eval_depth`), and AP
   divides by all R relevant images, so a perfect top 100 scores at most 100/R (0.058 at the median).
   AP correlates with R (rank correlation −0.57) far more than nDCG@10 does (0.10). The demo's
   "hard queries" list, sorted by AP, therefore mostly lists queries with common categories.
2. **IVF-PQ loses about half of the top 10** at 40k (`recall_loss@10` 0.47 for clip, 0.52 for siglip),
   and its parameters (`index.ivfpq`) were never tuned.
3. **The proposal's per-query failure analysis is not written.** Per-query CSVs exist; nothing explains
   why the hardest queries fail.

## Goals

- A semantic metric that ranges over 0–1 at depth 100 and reflects ranking quality, next to the old ones.
- IVF-PQ parameters chosen from a recorded sweep of accuracy, latency and size.
- A diagnosis of hard queries backed by measured query traits and controlled probe queries.
- README results (both languages) on the 40k numbers, with these additions.

## Non-goals

- Changing the relevance definitions (shared COCO categories; edit / Holidays targets).
- Tuning HNSW or cluster pruning.
- The phone-photo study and demo preparation (the team does those later).
- Committing or pushing; that waits for the user.

## Anti-goals

- Losing the old numbers. Every metric and row that exists today stays readable, either in place or
  in an archived copy.
- A metric with a confusingly familiar name: the new one must never be mistaken for trec_eval's `map`.

## Decisions (the user's)

### 1A — capped AP

- Per query: `ap@100_capped = (Σ over relevant ranks i ≤ 100 of precision@i) / min(R, 100)`.
  R = number of relevant gallery images (same threshold as `map`: gain ≥ `eval.semantic_binary_threshold`).
  `R = 0` → `nan` (skipped and counted in `n_skipped`, exactly like `ap` today). Ranking shorter
  than 100 → missing ranks count as non-relevant.
- Summary column: `map@100_capped` (mean over non-nan queries). Also `p@10` per query and as a mean.
- Applies to every graded set: semantic, box, box_full, phone. `ap` / `map` stay unchanged.
- The cap K is a config value (`eval.capped_ap_k: 100`); if `search.eval_depth < K` evaluation stops
  with an error, so the label never claims a depth that wasn't searched.
- The demo's hard-query list and `per_query_sort_key` sort by `ap@100_capped` when the column exists,
  else by `ap` (old CSVs keep working).

### 2B — IVF-PQ tuning, refine only as a fallback

- Sweep without stored full vectors first: `nprobe` ∈ {8, 16, 32, 64, 128} × `m` ∈ {32, 64} (both
  divide 384, 512 and 768), `nbits` 8, `nlist` default (√N ≈ 204), for clip, siglip and dinov2.
- Queries: the same query sets `05_evaluate.py` uses for these rows (semantic queries for clip /
  siglip, the similar-task edited queries for dinov2), embedded once and reused across settings.
- Logged per setting: `recall_loss@10` against flat, median and p95 search latency (one CPU thread,
  as in `05`), index size in MB, build time. Written to `results/ann_tuning/ivfpq_sweep.csv`; the
  current setting (m 32, nprobe 8) is one row of it.
- **Fallback rule (my call, see below):** if no setting reaches `recall_loss@10 ≤ 0.10` at a median
  latency below flat's, add a refine step (FAISS `IndexRefineFlat`, `k_factor` ∈ {2, 4, 8}) to the
  sweep and choose among those rows too; refine rows record their larger index size.
- Choice: the fastest setting with `recall_loss@10 ≤ 0.10`; it becomes the new `index.ivfpq` default
  (plus any refine option), indexes are rebuilt with `04_build_index.py --index ivfpq`, and the
  `@ivfpq` experiment rows rerun.
- Old results: before any rerun, the summaries are archived under `results/archive/` (which files:
  see "Calls I made"), and the README records the old IVF-PQ numbers next to the new ones.

### 3A — hard-query diagnosis

`scripts/diagnose.py` (logic in `src/diagnose.py`), outputs in `results/diagnosis/`.

- **Hard queries:** the 50 lowest `ap@100_capped` semantic queries for `fusion` (the semantic
  default), compared with all 1,000. Per-query CSVs for clip, siglip and dinov2 give a cross-check
  column (is the query hard for every representation?).
- **Traits per query** (`query_traits.csv`), every area as a bounding-box area (w × h) divided by
  the image area, never the segmentation area, with one definition per column for every row:
  - `largest_box_frac`: the largest box of any category in the image.
  - `smallest_class_frac`: for each of the query's categories take that category's largest box;
    the column is the smallest of those values (the least visible relevant category).
  - `n_categories`, `n_objects` (all annotated instances), `R`, `max_category_freq` (gallery share
    of the query's most common category), `grayscale` (all channels equal), `tag_hit` (whether any of
    the query's top-15 CLIP tags names one of its COCO categories).
  - Box queries (`box` set) get `target_box_frac` = the cropped target box, same w × h definition.
- **Per category** (`categories.csv`): mean `ap@100_capped`, mean nDCG@10 and count over the
  single-category queries of each COCO category (clean attribution), plus over all queries
  containing it.
- **Probe queries** (new data): for the 5 worst categories with at least 5 single-category queries,
  about 10 clean single-object photos each from Wikimedia Commons (reusing the showcase downloader,
  attribution kept). Probes are queries only, never added to the gallery; relevance = gallery images
  that contain the category. If probes score well while that category's COCO queries score badly,
  the failure lies in the query photos (clutter, small objects), not in the category itself.
- **Showcase cases:** the showcase queries where neither task finds the object (e.g. the Hachikō
  photos where a crowd hides the statue) go into the report as real-photo examples of the same
  failure kinds.
- **Report:** `results/diagnosis/report.html` (gitignored, embedded thumbnails) with the trait
  comparison table, the category table, probe results and example queries with their top 10;
  the CSVs are committed. A short summary goes into the README.

## Calls I made (correct me)

- Fallback threshold `recall_loss@10 ≤ 0.10`: a demo user notices one wrong result in ten; HNSW is
  at about 0.00, so 0.10 is a reasonable "close enough" bar for a compressed index.
- 50 hard queries and 5 probe categories × ~10 photos (well under the earlier 500-photo budget).
- `p@10` added alongside, because it is the easiest number to read on a slide.
- Probe categories picked from the per-category table after it is computed (two stages in the script:
  `traits`, then `probes`), with their Commons category names in the config.
- **Per-model IVF-PQ settings.** The three models differ in dimension (384 / 512 / 768), so each may
  get its own setting: `index.ivfpq` stays the shared default and `index.ivfpq.overrides.<rep>`
  (e.g. `overrides: {siglip: {m: 64, nprobe: 32}}`) replaces any of its keys for one representation.
  Refine, if needed, is likewise per model.
- **Choosing among sweep rows:** prefer settings without refine. Among rows meeting the bar, take
  the fastest; with refine, the smallest `k_factor` that meets it (refine stores the full vectors,
  so its size is close to flat's whatever the factor). If no row meets the bar even with refine,
  take the row with the lowest `recall_loss@10` and say so in the README.
- **New columns without rerunning everything.** `05_evaluate.py` computes `ap@100_capped` and
  `p@10` natively from now on, and a `--rescore` option fills them into the existing summary rows and
  per-query CSVs from the saved 100-deep TREC runs (`results/runs/*.run`) and qrels, changing no other
  number. Only the `@ivfpq` rows are rerun (after tuning).
- **Which "old numbers" are archived:** the team's committed `results/summary.csv` (HEAD) goes to
  `results/archive/summary_2026-11-30_committed.csv`, and the current working-tree file (this
  machine's full rerun, before tuning) to `results/archive/summary_2026-12-04_before_tuning.csv`.
  The README's old IVF-PQ numbers quote the committed file.
- **Probe photos are hand-picked.** Commons categories mix in other objects, so I look at each
  category's candidates and list the chosen ~10 file titles per category in the config; the
  download is then deterministic. Probes run through fusion (headline), clip, siglip and dinov2.
- **Showcase failure cases** are the showcase queries with zero same-object results in both tasks.

## Left to the builder

- Commons category names for the probe categories; file and function names inside `src/`.
- How the sweep times searches (it must match `05`'s single-thread CPU timing).
- Report layout.
