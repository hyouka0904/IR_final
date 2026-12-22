# Zero-Shot Image-to-Image Search

**English** | [繁體中文](doc/README.zh-TW.md) | [Report](report.md) | [Documentation](doc/README.zh-TW.md#專案文件)

An image-to-image search engine built for an Information Retrieval course final project. You upload any photo you took yourself, and the system returns a ranked list from a gallery of about 40,000 everyday photos. It supports two tasks over the same gallery:

- **Semantic search.** Finds images of the *same kind of thing*. A photo of your cat returns other cats, even though your cat is not in the gallery.
- **Similar-image search.** Finds images that are *the same picture or scene*: cropped, recolored, compressed or re-photographed copies, and other shots of the same scene.

No model is trained or fine-tuned. Every component is pre-trained, so any photo can be used as a query (zero-shot).

> **Status:** the search and evaluation components are implemented: CLIP, SigLIP, DINOv2 and pHash; FAISS Flat, HW2 cluster pruning, IVF-PQ and HNSW; CLIP zero-shot tags in an HW1-format inverted index with HW2 BM25 and RRF fusion; alpha-QE, Rocchio and MMR; synthetic edits, INRIA Holidays, box queries, phone-photo judging with Cohen's kappa and the ROxford/RParis run; the Gradio demo, the photo-pair check, a data integrity check and CI on Windows and Linux. The [40,000-image evaluation](results/summary.csv) and the [ROxford/RParis supplementary evaluation](results/roxford/summary.csv) are complete. Phone-photo judging is still pending (see *Roadmap*).

## Contents

- [Zero-Shot Image-to-Image Search](#zero-shot-image-to-image-search)
  - [Contents](#contents)
  - [Getting started](#getting-started)
    - [1. Environment](#1-environment)
    - [2. Run the steps](#2-run-the-steps)
    - [Windows](#windows)
    - [On a Linux server, reachable from the LAN or a VPN](#on-a-linux-server-reachable-from-the-lan-or-a-vpn)
    - [Tests and CI](#tests-and-ci)
    - [Running from the zip](#running-from-the-zip)
  - [Why two tasks](#why-two-tasks)
  - [How it works](#how-it-works)
  - [Datasets](#datasets)
  - [Evaluation](#evaluation)
    - [Hard queries](#hard-queries)
  - [Project layout](#project-layout)
    - [Engineering conventions](#engineering-conventions)
  - [Demo](#demo)
    - [Startup and persistent backend](#startup-and-persistent-backend)
    - [Interface](#interface)
  - [Roadmap](#roadmap)
  - [Team](#team)
  - [Acknowledgements](#acknowledgements)
  - [License](#license)

## Getting started

The default config runs the full scale: 40,000 gallery images, 1,000 semantic queries, 1,000 similar queries, plus the 1,491 INRIA Holidays images. For a quick test run, set `data.*` in `configs/default.yaml` to 2,000 / 200 / 200. Steps 02, 03 and 08 support GPU inference. Search and evaluation can run on CPU.

### 1. Environment

Python 3.11 or newer. Install PyTorch first, matching your GPU driver, then the rest:

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (PowerShell: .venv\Scripts\Activate.ps1)
source .venv/bin/activate         # Linux / macOS
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # see below
pip install -r requirements.txt
python -c "import torch, faiss, open_clip; print(torch.__version__, torch.cuda.is_available())"
```

| `CUDA Version` shown by `nvidia-smi` | `--index-url` ending |
|---|---|
| 12.8 or newer (13.x included) | `cu128` |
| 12.6, 12.7 | `cu126` |
| 12.4, 12.5 | `cu124`, with `"torch==2.6.*" "torchvision==0.21.*"` |
| older | update the driver first (`cu121` stops at torch 2.5.1, too old for open_clip) |
| no NVIDIA GPU | leave out `--index-url` (CPU build) |

With conda, create the environment from conda-forge so no Anaconda terms of service are needed: `conda create -n zsis -c conda-forge --override-channels python=3.12`.

### 2. Run the steps

```bash
python scripts/01_download.py --check-only --with-roxford   # what is complete, partial, broken
python scripts/01_download.py            # annotations, COCO subset, Holidays; resumes and repairs
python scripts/check_data.py             # data integrity (again after 02-04: caches vs gallery)
python scripts/02_embed.py --models clip siglip dinov2 phash
python scripts/03_tag.py                 # CLIP zero-shot tags -> cache/tags*/ (HW1 postings format)
python scripts/04_build_index.py --index flat cluster ivfpq hnsw
python scripts/05_evaluate.py            # cross table on every query set
python scripts/05_evaluate.py --experiments   # ablations, re-ranking, index comparison
python scripts/05_evaluate.py --rescore  # fill map@100_capped and p@10 into old results from the saved runs
python scripts/tune_ivfpq.py --refine    # IVF-PQ sweep -> results/ann_tuning/ivfpq_sweep.csv
python scripts/diagnose.py traits        # hard-query traits -> results/diagnosis/ (then probes, report)
python scripts/06_pairs.py               # photo-pair check -> results/pairs.csv
python scripts/01_download.py --with-roxford && python scripts/08_roxford.py   # supplementary
python scripts/search.py data/holidays/jpg/100000.jpg --task similar --index hnsw --rerank aqe mmr
python run.py                            # web demo on http://127.0.0.1:7860
```

- **01 checks before it downloads.** Complete files are kept, an interrupted download (`.part`) resumes, an archive smaller than the remote file (left by an older run) resumes too, a larger or unreadable one is fetched again, and broken images (empty, unreadable, truncated) are deleted and downloaded or extracted again. Rerun it after any interruption. `--check-only` reports without changing anything; `--skip-holidays` leaves Holidays out.
- **Holidays is on FTP**, which some networks block. When the FTP transfer gives up (60 seconds without data, after 5 retries), 01 downloads the same 1,491 images over HTTPS from the [Kaggle copy](https://www.kaggle.com/datasets/vadimshabashov/inria-holidays) (`sources.holidays_kaggle`, one 2.65 GB zip, no Kaggle account needed). If that fails too, it carries on without Holidays (the `holidays` set is then skipped): put a mirror in `sources.holidays`, or fetch `jpg1.tar.gz` / `jpg2.tar.gz` elsewhere into `data/holidays/` and rerun 01.
- **05 options:** `--configs fusion+aqe clip@hnsw …` runs chosen configurations, `--tasks semantic box …` chosen query sets. Search is timed on one CPU thread.
- **Phone photos (user study):** put about 100 photos in `data/phone/` (convert HEIC first). `07_judging.py pool` writes `results/phone/judgments.csv` (shuffled, no system names) and `judgments.html` to view the images; each judge fills `judge_a` / `judge_b` with 0 / 1 / 2 (Excel is fine). Then `07_judging.py kappa`, `07_judging.py qrels` and `05_evaluate.py --tasks phone`.
- **`05 --rescore`** adds the `map@100_capped` and `p@10` columns to an existing `summary.csv` and the per-query CSVs from the saved 100-deep TREC runs and qrels, without searching again and without changing any other number. `05` computes both natively on every normal run.
- **`tune_ivfpq.py`** sweeps `nprobe` and `m` (and, with `--refine`, the refine `k_factor`) for clip, siglip and dinov2 on the real gallery, one CPU thread like `05`; `--models`, `--limit N` (first N queries, for a dry run) and `--out` change what and where. The chosen setting goes into `index.ivfpq` by hand (see *Evaluation*).
- **`diagnose.py`** has four stages: `traits` (per-query traits, per-category scores, hard-vs-all comparison), `candidates --category <id> --commons "<Commons category>"` (list Wikimedia Commons photos to hand-pick probes from), `probes` (download the probe photos listed in `diagnosis.probes`, search them) and `report`. The probe photos come from Wikimedia Commons; their authors and licenses are in `data/diagnosis/manifest.json`, and the photos are queries only, never added to the gallery.
- To re-score the TREC runs with `trec_eval`, pass `-l 2` (grades ≥ 2 are exactly the images counted as relevant for mAP), e.g. `trec_eval -l 2 -m map -m ndcg_cut.10 results/runs/semantic.qrels results/runs/semantic_clip.run`. trec_eval's nDCG uses the integer grades 0–3, so it differs slightly from the float-gain nDCG in `summary.csv`.

### Windows

Everything is Python; no bash, WSL, curl, wget, unzip or tar is needed. Use `/` in paths so the same commands work on both systems.

- Keep the repo on an ASCII-only path outside OneDrive (FAISS can't write indexes to non-ASCII paths, and the data plus caches exceed 10 GB), e.g. `C:\work\ir_image_search`.
- Set `PYTHONUTF8=1` so Python reads and writes UTF-8 instead of the system code page: `setx PYTHONUTF8 1` (new terminals), or with conda `conda env config vars set PYTHONUTF8=1`.
- Open the demo at `http://127.0.0.1:7860`; `0.0.0.0` is a listening address, not one a browser can open.

### On a Linux server, reachable from the LAN or a VPN

```bash
tmux new -s demo                                  # keeps running after you log out (Ctrl+B, D)
python run.py --host 0.0.0.0 --auth 'team27:REPLACE_WITH_PASSWORD'
hostname -I                                       # the server's addresses
sudo ufw allow from 192.168.0.0/16 to any port 7860 proto tcp   # if ufw is on; adjust the range
```

Other machines open `http://<server address>:7860` (the VPN interface's address over a VPN, e.g. Tailscale's `100.x.x.x`). Replace the example password. Enable Gradio login with `--auth` (or `IR_DEMO_AUTH=user:password`) whenever it is reachable from other machines. `--port` changes the port, `--share` adds a temporary public Gradio link. Run the long steps (01–05) inside tmux too.

### Tests and CI

```bash
python -m pytest -m "not models and not smoke"   # unit tests, a few seconds
python -m pytest -m smoke                         # scripts 01-07 end to end on fake data
python -m pytest -m models                        # real CLIP / SigLIP / DINOv2 weights
```

The smoke test serves a tiny fake COCO / Holidays set from a local HTTP server and replaces the models with a fake encoder, so it needs no network, GPU or weights; it also runs the data integrity check. GitHub Actions (`.github/workflows/ci.yml`) runs the syntax check, the unit tests and the smoke test on Ubuntu and Windows for every push and pull request, installing only `requirements-ci.txt` (no torch). CI runs all non-model tests together and requires at least 90% line coverage across `src` and `app`.

### Running from the zip

`python scripts/makezip.py` packs the project into `dist/ir_image_search-<date>.zip`. The zip holds the code, the gallery images (COCO and Holidays), the val images, the manifests, the label lists, the photo pairs, the embedding/tag/index caches and the per-query results, so nothing has to be downloaded or re-embedded. `--code-only` packs just the git files instead. Not included: `.venv`, demo photos in `data/user/`, and `instances_train2017.json`, which only `01_download.py` needs.

On the receiving PC:

```bash
cd ir_image_search
python -m venv .venv && .venv/Scripts/activate   # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt
python -m pytest -m "not models"       # should all pass
python run.py                          # demo on http://127.0.0.1:7860
python scripts/05_evaluate.py          # reproduces results/summary.csv
```

Model weights are downloaded from Hugging Face when first loaded, including during Demo warm-up.

### Offline demo for a presentation PC

For the existing `IR-Demo-Windows.zip`, follow the [portable demo instructions](#demo). To build a separate `IR-Demo-Windows-x64-YYYYMMDD.zip`, run these commands on the prepared Windows x64 machine, in the Python environment used for the project:

```powershell
python -m pip install uv
python util/pack_demo.py
```

Building needs internet for the standalone Python runtime and CPU wheels. The packer reuses the prepared gallery, indexes and local model weights, checks the packaged weights offline, then writes a ZIP to the Git-ignored `dist/` directory. Use `--check` to check that the input files are available before building.

For this dated build, extract the entire ZIP to a short, writable path such as `C:\Demo`. Double-click `Start Demo.cmd` and open `http://127.0.0.1:7860` when the terminal shows that the service is ready. Press Ctrl+C in that terminal to stop both services. The demo runs on CPU with its bundled Python and weights. Try it on the target Windows x64 PC before presenting, since the archive is several GB and the first search may take longer on CPU.

## Why two tasks

The same query has different relevant results depending on the task. For a photo of a cat on a sofa, semantic search counts every cat as relevant, while similar-image search counts only copies of that photo. The project's core question is:

> **Which image representation suits which retrieval task?**

Both tasks share one gallery, one indexing layer and one evaluation framework. Only the representation and the definition of relevance change.

## How it works

```mermaid
flowchart LR
    subgraph Offline
        G[Gallery images] --> C[CLIP / SigLIP embedding]
        G --> D[DINOv2 embedding]
        G --> H[pHash]
        C --> T[CLIP zero-shot tags]
        C --> FC[(FAISS index)]
        D --> FD[(FAISS index)]
        T --> II[(Inverted index)]
    end
    subgraph Online
        Q[Query photo] --> P[EXIF fix, resize, optional crop]
        P --> S{Task}
        S -->|Semantic| R1["CLIP kNN + tag BM25, RRF fusion"]
        S -->|Similar| R2[DINOv2 kNN / pHash Hamming]
        R1 --> RR[Re-rank: Rocchio, alpha-QE, MMR]
        R2 --> OUT[Ranked results]
        RR --> OUT
    end
    FC -.-> R1
    II -.-> R1
    FD -.-> R2
```

| Component | Choice | Notes |
|---|---|---|
| Semantic representation | CLIP (OpenCLIP ViT-B/32), SigLIP | Trained with text supervision, so similarity follows human category concepts; SigLIP is a second semantic model to compare against CLIP |
| Visual representation | DINOv2 | Image-only self-supervised features, sensitive to appearance and layout |
| Classic baseline | pHash (64-bit) | Perceptual hash compared by Hamming distance; handles light edits only |
| Sparse line | CLIP zero-shot tags → inverted index → BM25 | Top-15 concept tags per image act as a "document". Labels come from fixed external class lists (COCO, Open Images, Places), not learned from the gallery |
| Fusion | Reciprocal Rank Fusion | Combines dense and sparse rankings; shared tags explain why a result matched |
| Feedback | Rocchio (user-marked), alpha-QE (automatic) | Rocchio moves the query vector toward marked results; alpha-QE is pseudo-relevance feedback |
| Diversity | MMR | Covers different readings of an ambiguous query ("the cat or the sofa?") |
| Indexing | FAISS Flat, cluster pruning (≈ IVF), IVF-PQ, HNSW | Measured for recall loss, latency and index size; IVF-PQ adds vector compression |

## Datasets

Both tasks share the main gallery:

- **Gallery:** a 40,000-image subset of MS-COCO train2017.
- **Semantic queries:** 1,000 val2017 images, none of which are in the gallery. Graded relevance is the share of COCO object categories a result has in common with the query.
- **Similar queries:**
  - 1,000 gallery images with synthetic edits (crop, rotation, color shift, JPEG, blur). The ground truth is the original image.
  - INRIA Holidays photos merged into the gallery, for real same-scene matches.
- **User study:** about 100 phone photos, judged by pooling (see Evaluation).
- **External benchmark (supplementary):** [ROxford5k / RParis6k](https://github.com/filipradenovic/revisitop) under the official revisitop protocol, for the similar-image task only. They are not merged into the shared gallery; they let the similar-image results be compared with published work.

Candidate open datasets, ranked by fit for this project (availability checked 2026-11-18):

| # | Dataset | Size | Labels | Tasks | Access / license |
|---|---|---|---|---|---|
| 1 | [MS-COCO 2017](https://cocodataset.org/) ([HF mirror](https://huggingface.co/datasets/detection-datasets/coco)) | train 117k, val 4.95k | 80 object classes, multi-label | Semantic + similar (synthetic) | Direct download; annotations CC BY 4.0 |
| 2 | [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) (subset) | val 41,620 (full 9.18M) | 20,638 image-level classes | Semantic + similar (synthetic) | `downloader.py` or FiftyOne; images mostly CC BY 2.0 |
| 3 | [Unsplash Lite](https://github.com/unsplash/datasets) | ~25k | Keywords only | Demo; similar (synthetic) | ~700 MB; commercial and non-commercial use, no redistribution of images |
| 4 | [INRIA Holidays](https://thoth.inrialpes.fr/~jegou/data.php.html) | 1,491 images, 500 queries | Same-scene groups | Similar (real) | FTP, with a Kaggle HTTPS fallback (01) |
| 5 | [INRIA Copydays](https://thoth.inrialpes.fr/~jegou/data.php.html) | Originals + crop/JPEG/strong attacks | Copy pairs | Similar (real edits) | HTTP archives listed |
| 6 | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) | 30,607 images | 256 classes, single-label | Semantic + similar (synthetic) | 1.2 GB direct download; CC BY 4.0 |
| 7 | [Places365](https://github.com/CSAILVision/places365) | 365 scene classes | Scene labels | Semantic (scenes) | Tarball on data.csail.mit.edu; main site unreachable when checked |
| 8 | [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) (HF mirror) | 31,014 images | 5 captions each, no classes | Semantic (caption-derived) | 4.4 GB; non-commercial research |
| 9 | [California-ND](https://sites.google.com/site/vonikakis/datasets) | 701 personal photos | Near-duplicate probabilities from 10 annotators | Similar (real) | Encrypted zip, password by email |
| 10 | [DISC21](https://ai.meta.com/datasets/disc21-dataset/) | 1M references + 50k queries | Copy pairs | Similar (real edits) | ~350 GB; license not stated on page |

## Evaluation

Runs and qrels are written in TREC format; the metrics themselves are computed in Python, following `trec_eval` conventions.

| Task | Metrics |
|---|---|
| Semantic search | nDCG@10, P@10, mAP and capped AP (`map@100_capped`); graded relevance from shared COCO categories |
| Similar-image search | Recall@1, Recall@10, MRR, reported per edit type |
| Phone-photo queries | Pool the top 10 of every system; two annotators grade 0/1/2; nDCG@10 and Cohen's kappa |
| Efficiency | Median latency per stage (embedding, search, re-rank), index size, ANN recall loss against Flat. Search is always timed on CPU so that HNSW, which FAISS runs only on CPU, is compared fairly |
| Per-query diagnostics | AP, capped AP and P@10 for every query and configuration; a hard-query list sorted by capped AP (by AP when the column is missing), used for failure analysis and shown in the demo |

**Experiments** (how to run them: *Getting started*)

1. A cross table of 4 representations (CLIP, SigLIP, DINOv2, pHash) × 2 tasks: `05_evaluate.py`.
2. Semantic ablation: CLIP only, tag BM25 only, RRF fusion, then fusion with alpha-QE and with MMR: `05_evaluate.py --experiments` (configurations in `eval.experiments`).
3. Robustness of DINOv2 against pHash for each edit type: the `*_crop`, `*_rotation`, … columns of the `similar` rows.
4. Flat vs. cluster pruning vs. IVF-PQ vs. HNSW: the `@cluster`, `@ivfpq`, `@hnsw` rows with `recall_loss@10`, `index_mb` and latency.
5. Intent disambiguation: `box` (query cropped to one object) against `box_full` (the same query uncropped), with and without MMR.
6. Real same-scene matches: the `holidays` rows (mAP, Recall@1/10, MRR).
7. Supplementary: the similar-image task on ROxford/RParis (Easy / Medium / Hard mAP): `08_roxford.py`.

A configuration is labelled `representation[@index][+reranker…]`, e.g. `fusion`, `clip@hnsw` or `fusion+aqe+mmr`. Rocchio is scored with a simulated user: the set's own relevance judges the top 10 of the first ranking, the query is re-run with that feedback, and the judged results stay where they were (frozen ranking), so only what Rocchio adds below them counts. Its latency includes both rounds.

**Results so far** (full scale: 41,491-image gallery, 1,000 semantic queries; `results/summary.csv`)

| Semantic | nDCG@10 | P@10 | mAP | mAP@100 capped |
|---|---|---|---|---|
| CLIP kNN | 0.679 | 0.750 | 0.0365 | 0.588 |
| SigLIP kNN | 0.719 | 0.798 | 0.0402 | 0.640 |
| DINOv2 kNN | 0.691 | 0.768 | 0.0388 | 0.629 |
| pHash | 0.140 | 0.144 | 0.0005 | 0.062 |
| Tag BM25 | 0.661 | 0.726 | 0.0373 | 0.599 |
| RRF fusion (CLIP + tags) | 0.684 | 0.761 | 0.0379 | 0.605 |
| RRF fusion + alpha-QE | 0.682 | 0.757 | 0.0387 | 0.616 |
| RRF fusion + Rocchio (simulated user) | 0.684 | 0.761 | 0.0394 | 0.626 |
| Tag BM25, no COCO labels | 0.661 | 0.727 | 0.0372 | 0.598 |
| RRF fusion, no COCO labels | 0.684 | 0.761 | 0.0379 | 0.605 |

| Similar | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| CLIP (1,000 edited queries) | 0.995 | 0.999 | 0.997 |
| SigLIP | 0.990 | 0.998 | 0.993 |
| DINOv2 | 0.993 | 0.999 | 0.995 |
| pHash | 0.607 | 0.621 | 0.612 |

| Holidays (500 queries) | mAP | Recall@1 | MRR |
|---|---|---|---|
| CLIP | 0.880 | 0.888 | 0.914 |
| SigLIP | 0.898 | 0.900 | 0.926 |
| DINOv2 | 0.870 | 0.872 | 0.900 |
| pHash | 0.043 | 0.046 | 0.056 |

**Why mAP alone is not used at 40k.** A semantic query has a median of 1,711.5 relevant gallery images (minimum 81, maximum 23,217), and rankings are 100 deep. Plain AP divides by all R relevant images, so even a perfect top 100 scores at most 100/R, which is 0.058 at the median. That is why every mAP above sits near 0.04 and mostly tracks how common a query's category is. `map@100_capped` divides by min(R, 100) instead: it ranges over 0 to 1 and reflects ranking quality (the default for `eval.capped_ap_k` is 100). `map` stays in `summary.csv` unchanged. `p@10` is the share of relevant results in the top 10.

**ANN indexes** (41,491 images; `recall_loss@10` is the share of the flat top 10 that an index misses; search on one CPU thread)

| Index | Rep | recall_loss@10 | Index MB | Search ms |
|---|---|---|---|---|
| Flat | CLIP / SigLIP / DINOv2 | 0 | 81.4 / 121.9 / 61.1 | 5.80 / 8.95 / 4.41 |
| Cluster pruning | CLIP / SigLIP / DINOv2 | 0.204 / 0.160 / 0.131 | 81.7 / 122.2 / 61.4 | 1.37 / 1.87 / 1.00 |
| HNSW | CLIP / SigLIP / DINOv2 | 0.0003 / 0.0008 / 0.0005 | 92.1 / 132.6 / 71.9 | 0.58 / 0.68 / 0.55 |
| IVF-PQ, old (m 32, nprobe 8, no refine) | CLIP / SigLIP / DINOv2 | 0.472 / 0.519 / 0.389 | 2.80 / 3.25 / 2.58 | 0.23 / 0.27 / 0.29 |
| IVF-PQ, tuned (+ refine `k_factor` 2) | CLIP / SigLIP / DINOv2 | 0.042 / 0.034 / 0.023 | 83.8 / 124.8 / 63.4 | 0.39 / 0.47 / 0.38 |

The old IVF-PQ row quotes `recall_loss@10` and size from the team's committed `results/archive/summary_2026-11-30_committed.csv`; its search time comes from `results/archive/summary_2026-12-04_before_tuning.csv` (same machine and same untuned setting as the other rows, whose recall loss differs by under 0.005). The rest come from the current `results/summary.csv`. The tuning sweep (`scripts/tune_ivfpq.py`, every row in `results/ann_tuning/ivfpq_sweep.csv`) tried `nprobe` 8 to 128 and `m` 32 and 64, aiming for `recall_loss@10` of at most 0.10. Without refine no setting got there: the best was `m` 64 at 0.316 (CLIP), 0.380 (SigLIP) and 0.244 (DINOv2), and `nprobe` barely mattered, so the error comes from product quantization, not from which cells are scanned. With `refine_k_factor` 2 (FAISS `IndexRefineFlat`: re-score 2k PQ candidates with the exact vectors) all three models pass at `m` 32, `nbits` 8, `nprobe` 8, still far faster than flat. The price is that refine stores the full vectors, so the index is about as large as flat's plus the PQ codes: IVF-PQ is now a speed option, not a compression one. The chosen values are in `configs/default.yaml` under `index.ivfpq`. The `@ivfpq` rows of `summary.csv` were rerun with them; the other rows were not changed.

**Photo pairs** (`scripts/06_pairs.py`, `results/pairs.csv`). 20 synthetic pairs for now (a COCO val image joins the gallery; its crop 0.6 + rotation + color + JPEG edit is the query). Partner at rank 1 / in the top 10 (semantic task; the similar task gives the same counts): CLIP 16/20 · 18/20, SigLIP 14/20 · 16/20, DINOv2 17/20 · 19/20, fusion 8/20 · 15/20, tag BM25 2/20 · 8/20, pHash 0/20 · 0/20. Real phone-photo pairs go in `data/pairs/<name>/` and run the same way.

**Leakage note.** The semantic ground truth comes from COCO categories, so having the 80 COCO class names in the tag vocabulary gives the tag line a head start. The `_nococo` rows drop every term that comes only from COCO and re-tag the gallery over the smaller vocabulary (971 → 955 terms). Only 16 of the 80 COCO names go; the other 64 survive word for word through Open Images or Places365. So the ablation removes only a small part of the head start, and the small gap it shows (tags nDCG@10 0.6610 → 0.6603, fusion 0.6840 → 0.6837) is a lower bound on the leakage, not a measure of it.

### Hard queries

`scripts/diagnose.py` looks at the 50 semantic queries with the lowest capped AP under fusion (the semantic default) and compares them with all 1,000 (`results/diagnosis/trait_comparison.csv`, one row per trait, from `query_traits.csv`). Hardest 50 against all queries (medians; the last row is a share, the mean of a 0/1 flag per query):

| Trait | Hardest 50 | All 1,000 |
|---|---|---|
| Smallest relevant object (box area / image area) | 0.005 | 0.019 |
| Relevant gallery images R | 526.5 | 1,711.5 |
| Categories in the query | 3.5 | 3 |
| Share where a top-15 CLIP tag names a COCO category (mean) | 0.66 | 0.889 |

So hard queries tend to contain a tiny object, have few relevant images and several categories, and are less often named by the tags. Whether the fault is the category or the photo was tested with **probe queries**: for the five worst categories (cat, cow, boat, bird, broccoli) 10 clean single-object photos each from Wikimedia Commons were searched with fusion (never added to the gallery). Mean capped AP of the probes against the COCO queries that show only that category (6 to 9 queries each; `probes.csv`, `categories.csv`):

| Category | Probe photos | COCO queries |
|---|---|---|
| cat | 0.971 | 0.543 |
| cow | 0.915 | 0.614 |
| bird | 0.975 | 0.653 |
| broccoli | 0.882 | 0.785 |
| boat | 0.517 | 0.619 |

For four categories the clean photos score far higher, which suggests the failures sit in the COCO query photos (clutter, small objects) more than in the category. Boat is the exception: it stays hard even with clean photos. This is a trend, not a proof: there are 10 clean photos against 6 to 9 single-category COCO queries per category, and clean Commons photos are an easier distribution than COCO's. The diagnostic CLI generates the local HTML report at `results/diagnosis/report.html`. See the published [ranked cases](results/diagnosis/cases_2026-12-13.csv), [probe photo credits](results/diagnosis/probe_sources.csv), and [IVF-PQ verification](results/ann_tuning/verification_2026-12-13.csv).

## Project layout

```
.
├── configs/default.yaml      # every parameter: models, K, fusion, indexes, re-ranking, sources
├── data/                     # [not in git] COCO subset, Holidays, ROxford/RParis, phone photos
├── cache/                    # [not in git] embeddings, hashes, tags, indexes
├── src/
│   ├── encoders.py           # CLIP / SigLIP / DINOv2 / pHash behind one interface
│   ├── tagging.py            # CLIP zero-shot tags over a fixed label vocabulary
│   ├── sparse/               # inverted index + BM25 (reused from HW1/HW2)
│   ├── index.py              # FAISS Flat / IVF-PQ / HNSW, HW2 cluster pruning
│   ├── rerank.py             # RRF, alpha-QE, Rocchio, MMR
│   ├── edits.py              # synthetic edits for similar-image queries
│   ├── data.py               # COCO subset, Holidays, box queries, manifests
│   ├── rescore.py            # capped AP / P@10 from saved runs (05 --rescore), summary helpers
│   ├── ann_tuning.py         # IVF-PQ sweep (scripts/tune_ivfpq.py)
│   ├── diagnose.py           # query traits, per-category scores, probe scoring
│   ├── commons.py            # Wikimedia Commons client for the diagnosis probe photos
│   ├── download.py           # resumable downloads that check and repair data/
│   ├── integrity.py          # data and cache checks (scripts/check_data.py)
│   ├── schema.py             # SearchRequest / SearchResult, agreed by both members
│   ├── pipeline.py           # online search, shared by evaluation and demo
│   ├── evaluate.py           # every query set, configurations, Rocchio protocol
│   ├── revisited.py          # ROxford / RParis under the revisitop protocol
│   └── demo.py               # demo logic (app/app.py is the UI)
├── scripts/                  # numbered offline steps 01-08, check_data.py, tune_ivfpq.py, diagnose.py, search.py, makezip.py
├── run.py                    # one-terminal launcher for the API and UI
├── app/                      # Gradio frontend and search API
├── doc/                      # documentation, proposal, and historical plans
├── tests/                    # unit tests, smoke test (fake data), real-model tests (-m models)
└── results/
    ├── summary.csv           # metrics, staged latency, index size, recall loss per set and configuration
    ├── per_query/            # AP, capped AP and P@10 per query per configuration; source of the hard-query list
    ├── runs/                 # TREC runs and qrels
    ├── archive/              # earlier summaries (committed 2026-11-30, before IVF-PQ tuning)
    ├── ann_tuning/           # IVF-PQ sweep
    ├── diagnosis/            # hard-query traits, categories, probe photos
    ├── phone/                # judging sheet, kappa, qrels of the phone photos
    └── roxford/              # supplementary ROxford / RParis results
```

### Engineering conventions

- All parameters (models, K, fusion and feedback weights, index settings) live in `configs/default.yaml`, never hard-coded.
- Evaluation scripts and the demo call the same `src/pipeline.py`, so the demo shows exactly what was evaluated.
- `src/schema.py` fixes the data passed between the two members' modules.
- Latency is recorded in three stages, with search always on CPU.

## Demo

**Portable Windows x64 demo** — If you have `IR-Demo-Windows.zip`, use **Extract All** to a short writable path such as `C:\Demo`. Double-click **Start Demo.cmd** in the extracted folder. The browser opens automatically on a dynamically selected port. If needed, use the Demo address printed in the console. Keep the console open and press Ctrl+C there to stop. The package includes Python, CPU models, indexes and photos. Allow about 30 GB free for the archive and extracted copy together. Use exFAT or NTFS for USB transfer.

**Start and stop both services from one terminal.** Run `python run.py` at the project root. The launcher generates a temporary API token, starts the search API as a subprocess on port 7861, waits for it to respond, then starts the Gradio frontend as a second subprocess at http://127.0.0.1:7860. Press Ctrl+C in the same terminal to stop both subprocesses. Use `python run.py --offline --no-warmup` for cached weights without preheating. Override ports with `--port 8080 --backend-port 8081`. Use the separate commands below only if you want to restart Gradio independently.

### Startup and persistent backend

The existing single-process command `python app/app.py` still works. It prepares the gallery path cache (`cache/demo/locations-v1.json`, invalidated by the gallery manifest hash) in parallel with a single warm-up inference for the default semantic model. Use `--no-warmup` to conserve memory. User vectors are restored in groups of 64. Approximate vector indexes, taggers and BM25 indexes load on first use and include previously added photos. A tags-only gallery also needs its postings to check IDs on insertion. The first request for a new configuration may take longer.

To avoid model downloads, first run `python -m app.backend --check-weights` from the project root. This tests CLIP, SigLIP and DINOv2 with one image each using the local Hugging Face cache. If a model is missing, run the normal online setup for that model. Use `python run.py --offline` after verification. This flag controls Hugging Face model access only.

For independent UI restarts, use two terminals on the same machine with the same project, configuration and gallery paths. Generate a secret with `python -c "import secrets; print(secrets.token_hex(32))"`. Set the same `IR_BACKEND_TOKEN` in both shells (`export IR_BACKEND_TOKEN='…'` in Bash or `$env:IR_BACKEND_TOKEN='…'` in PowerShell). Keep it out of Git.

1. Start `python -m app.backend --offline` in the first terminal. Omit `--offline` for online weight loading. The backend listens only on 127.0.0.1:7861.
2. Start `python app/app.py --backend-port 7861` in the second. Restart only this command after UI changes. The backend keeps the models, indexes and gallery in memory.
3. Restart both processes after changing configuration or replacing base indexes. Use only one backend per writable gallery. Keep the UI authentication settings above for LAN access.

### Interface

The demo has two tabs. **Compare** is the one to present with:

- Pick several configurations (`representation[@index][+reranker]`, as in the evaluation) and see one row of results per configuration for the same photo, with its search time.
- **Compare (both tasks)** searches the semantic and the similar configurations at once; **Show** switches between the two sets of rows without searching again.
- **Presets** select the usual comparisons in one click: the representations, fusion and re-ranking, the indexes, similar search and similar re-ranking. They are listed under `demo.compare` in the config.
- **Re-ranked rows** (alpha-QE, MMR, Rocchio) show the top results before re-ranking on one strip and after it on another, with a line from each photo's old place to its new one: green moved up, red moved down, gray stayed, orange is new in the top k (its badge says where it came from). The row also counts the moves, the relevant results before → after, and for MMR how similar the results are to each other before → after. Rocchio needs relevance feedback: when the photo has a known answer, its top 10 are judged by that answer, as in the evaluation, and the re-run ranking is shown (the evaluation keeps the judged top 10 frozen instead); without one the row asks for feedback. In the re-ranking examples, semantic query 243204 goes from 3/10 relevant with fusion to 5/10 with alpha-QE and 6/10 with Rocchio, and on Holidays query 500119100 the target is at #8 with dinov2, #10 with alpha-QE, #6 with MMR and #2 with Rocchio (whose feedback marks the target itself). The Search tab shows the same chart when re-ranking or Rocchio feedback is on.
- **Examples** load a photo with a known answer and compare at once. They are grouped by the feature they show (`demo.examples`, one `feature` with a `note` and its `examples` each): *semantic vs similar* (a re-shot landmark, a busy street scene), *crop* (the dog in that scene, full and cropped), *re-ranking* (alpha-QE, MMR and Rocchio on a semantic and a similar query) and *edits* (a gallery photo rotated, cropped, blurred: neural models vs pHash). Semantic rows then mark results ✓ / ✗ and count the relevant ones; similar rows mark the target ★ and give its rank. The best row is marked 🏆.
- **Edit buttons** apply the evaluation's crop, rotation, color, JPEG or blur edit to the photo on screen. When it came from the gallery, the original becomes the target. **Add this photo as the target** does the same for your own photo: add it, then upload another photo of the same scene.
- **Add photos to the gallery** takes several image files at once. They are searchable at once, kept across restarts and never enter the evaluation; the photos just added become the targets (★) of the next uploaded photo.
  The demo restores user photos in the background. Searches and additions wait for restoration. Each saved JPEG has a disposable feature cache in `data/user/vectors/`. The first restart after upgrading builds missing caches. Changing the image, preprocessing or active model configuration triggers re-encoding. Flat indexes load on first search or insertion.

The **Search** tab is the single-configuration view:

- Upload a photo, optionally crop it, and switch between **Semantic** and **Similar** search.
- Pick the **representation**, the **index** (flat or a built approximate index) and **re-ranking** (alpha-QE, MMR).
- Results appear as a thumbnail grid. Semantic results show the tags they share with the query; the timings line shows the embed / search / re-rank stages.
- **Rocchio feedback:** mark results as relevant or not relevant and re-run the query.
- **Add this photo to the gallery** (the photo-pair demo): it is searchable at once and kept across restarts, but never enters the evaluation.
- A **hard queries** panel lists the evaluation queries with the lowest capped AP (AP@100 capped; plain AP for older per-query CSVs); a loaded one marks its results ✓ / ✗ by the evaluation's relevance, for inspecting failures.
- The **🌓 Light / dark** button switches the theme (remembered by the browser; the OS setting decides until you choose).

## Roadmap

- [x] Week 1: download COCO; CLIP and DINOv2 embeddings, pHash, FAISS Flat; both tasks searchable from a script
- [x] Week 2: CLIP tags into the inverted index, BM25, RRF fusion; synthetic edit queries; web demo
- [x] Week 3 (code): Rocchio, alpha-QE, MMR; cluster pruning, IVF-PQ and HNSW; SigLIP; evaluation of every query set; judging scripts
- [ ] Week 3 (data): take and judge the phone photos
- [x] Week 4 (evaluation): full 40,000-image experiments and the ROxford/RParis supplementary run
- [x] Week 4 (analysis): IVF-PQ tuning and hard-query failure analysis
- [x] Week 4 (wrap-up): report and demo

## Project documents

[Presentation](IR_Final_Presentation.pptx), [report](report.md) and [experiment design](doc/experiment-design.md)

## Team

| Member | Responsibilities |
|---|---|
| 陳長壻 | Semantic search: CLIP tags, inverted index and BM25 over tags, RRF fusion, Rocchio and alpha-QE, MMR; semantic evaluation |
| 鄧存正 | Similar-image search: DINOv2 and pHash, synthetic edits; FAISS and cluster pruning; web demo; similarity and efficiency evaluation |

Shared: data preprocessing, `src/pipeline.py` and `src/schema.py`, phone-photo judging, final report.

## Acknowledgements

- [ImgSearch](https://github.com/seamile/ImgSearch), the reference project, which showed that CLIP embeddings plus nearest-neighbor search work on a single machine.
- [OpenCLIP](https://github.com/mlfoundations/open_clip), [DINOv2](https://github.com/facebookresearch/dinov2), [FAISS](https://github.com/facebookresearch/faiss), [ImageHash](https://github.com/JohannesBuchner/imagehash).
- Ranking, inexact top-k and evaluation methods follow Manning, Raghavan and Schütze, *Introduction to Information Retrieval*.

## License

To be decided. Datasets keep their own licenses (see the table above); the images are not redistributed in this repository.
