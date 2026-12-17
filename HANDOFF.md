Goal: execute README section 2 on Windows. Inspected clean repo and RTX 5070. Using default full scale and existing CUDA 12.8 torch via venv. Tests pending. Next: verify data and dependencies, run pipeline through demo.
Switched to existing zsis after pip network denial in .venv. pip check passed, torch 2.11.0+cu128 CUDA True. python scripts/01_download.py --check-only --with-roxford passed inventory: 29868 train, no val/Holidays/revisited. Next resume 01.
01 downloading (log .venv/download.log). pytest -m "not models" had temp permission errors. python -m pytest -xq -m "not models" --tb=short --basetemp=.venv/test-run: 314 passed, 3 deselected, 83 warnings. Next test models and run dependent steps.
Thu Dec 17 14:26:08 2026 Running python -m pytest -q -m models --basetemp=.venv/model-tests
Thu Dec 17 14:26:43 2026 -m pytest -q -m models --basetemp=.venv/model-tests exit 0
Thu Dec 17 14:26:43 2026 Waiting for 01_download.py
3 real-model tests passed. COCO download stage finished, Holidays in progress. .venv/steps.py queued checks through demo, log .venv/pipeline.log.
Thu Dec 17 14:42:20 2026 Running python scripts/check_data.py
python scripts/01_download.py exit 0. COCO and Holidays complete.
Thu Dec 17 14:42:40 2026 scripts/check_data.py exit 0
Thu Dec 17 14:42:40 2026 Running python scripts/02_embed.py --models clip siglip dinov2 phash
CLIP finished, SigLIP in progress.
SigLIP complete. DINOv2 in progress.
Thu Dec 17 15:15:18 2026 scripts/02_embed.py --models clip siglip dinov2 phash exit 0
Thu Dec 17 15:15:18 2026 Running python scripts/03_tag.py
Thu Dec 17 15:15:52 2026 scripts/03_tag.py exit 0
Thu Dec 17 15:15:52 2026 Running python scripts/04_build_index.py --index flat cluster ivfpq hnsw
Thu Dec 17 15:16:08 2026 scripts/04_build_index.py --index flat cluster ivfpq hnsw exit 0
Thu Dec 17 15:16:08 2026 Running python scripts/check_data.py
Thu Dec 17 15:16:26 2026 scripts/check_data.py exit 0
Thu Dec 17 15:16:26 2026 Running python scripts/05_evaluate.py
Initial evaluation reached similar queries. CLIP Recall@1 0.995, Recall@10 0.999.
Thu Dec 17 15:31:49 2026 scripts/05_evaluate.py exit 0
Thu Dec 17 15:31:49 2026 Running python scripts/05_evaluate.py --experiments
Baseline refreshed results/summary.csv. Experiments underway.
Thu Dec 17 15:55:11 2026 scripts/05_evaluate.py --experiments exit 0
Thu Dec 17 15:55:11 2026 Running python scripts/05_evaluate.py --rescore
Thu Dec 17 15:55:22 2026 scripts/05_evaluate.py --rescore exit 0
Thu Dec 17 15:55:22 2026 Running python scripts/tune_ivfpq.py --refine
Thu Dec 17 16:01:48 2026 scripts/tune_ivfpq.py --refine exit 0
Thu Dec 17 16:01:48 2026 Running python scripts/diagnose.py traits
Thu Dec 17 16:02:32 2026 scripts/diagnose.py traits exit 0
Thu Dec 17 16:02:32 2026 Running python scripts/06_pairs.py
Thu Dec 17 16:02:59 2026 scripts/06_pairs.py exit 0
Thu Dec 17 16:02:59 2026 Running python scripts/01_download.py --with-roxford
Supplementary archives downloading. Remaining: 08, sample search and demo verification.
Thu Dec 17 16:15:01 2026 scripts/01_download.py --with-roxford exit 0
Thu Dec 17 16:15:01 2026 Running python scripts/08_roxford.py
Thu Dec 17 16:26:29 2026 scripts/08_roxford.py exit 0
Thu Dec 17 16:26:29 2026 Running python scripts/search.py data/holidays/jpg/100000.jpg --task similar --index hnsw --rerank aqe mmr
Thu Dec 17 16:26:41 2026 scripts/search.py data/holidays/jpg/100000.jpg --task similar --index hnsw --rerank aqe mmr exit 0
Thu Dec 17 16:26:41 2026 Running python run.py
README section 2 completed. Integrity checks 19 passed/9 skipped then 38 passed/3 skipped, zero failures. 08 and sample search exit 0. Demo left running, Invoke-WebRequest http://127.0.0.1:7860 HTTP 200, backend /catalog HTTP 200. No outstanding steps. Next use demo or restart via zsis python run.py. Generated results uncommitted. README edits by others untouched.
