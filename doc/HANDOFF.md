# HANDOFF

## 目前進度（2026-12-17）

- 41,491 張圖庫的正式評估、IVF-PQ 調校與失敗分析已整理於[期末報告](../report.md)。重跑方式與數據位置見[實驗設計](experiment-design.md)。
- Demo 的搜尋 API 與 Gradio 前端可用 `python run.py` 在同一終端機啟停。操作方式見[中文 README](README.zh-TW.md#demo)。
- 手機照片評估待收集照片並由兩人獨立標註。CI 現行設定見 [GitHub Actions 工作流程](../.github/workflows/ci.yml)。

以下記錄保留各階段當時的環境與結果。

## 任務目標

使用者提供組員的 `ir_image_search-20261123.zip`，要求：

- **以這包為主軸重新開發**：功能重疊的部分以它為準，UI 以它為準。
- **我們多做的功能保留**（來自上一版 `feat/zero-shot-search`）。
- 一樣要能在 **Windows、Linux** 上建置網頁；**CI**；**檢查資料完整性**。
- **把功能都實作出來**：zip 的 README / proposal 中列為 planned 的項目全部完成。

## 工作位置

- worktree：`/home/user/projects/ir-final-upstream`，branch `feat/ir-image-search`（從 `feat/zero-shot-search` 分出，第一個 commit 以 zip 內容取代舊程式）。
- 舊版程式在 `feat/zero-shot-search`（worktree `../ir-final-zeroshot`），移植功能時參考。使用者的 Linux 伺服器目前用的是舊 branch（正在下載資料）。
- 程式碼流向：sandbox → Linux 伺服器（`git fetch sandbox-ir-final`，建置、開 demo）→ GitHub → Windows。

## zip 的架構（以它為準）

- `src/pipeline.py` `SearchEngine`：representation（clip / dinov2 / phash / tags / fusion / tags_nococo / fusion_nococo）、`tasks.<task>.allowed`、`add_image`（demo 加圖）。
- `src/sparse/`：HW1 postings 格式 + HW2 BM25（與 HW2 `weighting.py` parity test）。
- `src/tagging.py`：COCO + Open Images + Places365 詞彙表、softmax tf、`_nococo` 洩漏消融。
- `src/demo.py` + `app/app.py`：Gradio（ImageEditor 裁切、task、representation、k、query tags、加入圖庫、hard queries）。
- `src/pairs.py` / `scripts/06_pairs.py`：同主題照片對。
- `scripts/makezip.py`：打包給組員。
- 資料：`data/coco/{gallery,queries_semantic}.json` manifest，`cache/<rep>/{vectors,ids}.npy`、`cache/<rep>/flat/`、`cache/tags*/`。
- 程式風格：英文註解、README 有英文與繁中兩版。

## 要移植 / 實作的功能（計畫）

- [x] 階段 1：引擎擴充
  - SigLIP：`ClipEncoder(name="siglip")`（open_clip ViT-B-16-SigLIP / webli），兩個任務都允許
  - `src/index.py`：`FlatIndex`（原本的）、`ClusterPruningIndex`（HW2，√N 隨機 leader、b1 / b2）、`FaissANNIndex`（ivfpq / hnsw），共用介面（ntotal、ids、kind、add、search、save、load）；`build_index` / `load_index`（舊的 flat meta.json 沒有 kind 也能讀）；存在 `cache/<rep>/<kind>/`
  - `src/rerank.py`：`alpha_qe`、`rocchio`、`mmr`
  - `SearchRequest.index` / `rerank` / `feedback`；`SearchResponse.index` / `rerank` / `notes`
  - `SearchEngine`：`index_kinds(rep)`、`index_for(rep, kind)`（非 flat 的索引第一次用到才載入，載入時補上之前 demo 加入的圖）、`vectors_of`（從 flat 索引 reconstruct，re-ranker 用）、`_rerank`（aqe → rocchio → mmr，時間計入 rerank；aqe / rocchio 會重新檢索）；fusion 的 ANN 與 re-rank 作用在 clip 那條線；tags / phash 用 ANN 或 re-rank 會丟 ValueError
  - `scripts/04_build_index.py --index flat cluster ivfpq hnsw`，寫 `cache/<rep>/build.json`（建置時間、大小）；`scripts/search.py --index --rerank`
  - `resolve_device` 在沒有 torch 時回傳 cpu（CI、只跑搜尋的環境）
- [x] 階段 2：資料
  - `src/download.py`：從舊 branch 移植的接續下載 / 檢查修復（ensure_archive、extract_with_retry、image_problem），訊息改英文
  - `scripts/01_download.py` 重寫（沿用 zip 的抽樣邏輯與 manifest 格式）：自動下載標註 zip（zip 的版本要手動 curl）、COCO 子集（下載前先檢查已有圖片，壞圖刪掉重下）、Holidays（FTP，失敗不中斷）、`--with-roxford`（ROxford / RParis + revisitop 程式碼）、`--check-only`、`--skip-holidays`；寫 `gallery.json`（COCO + Holidays）、`queries_semantic.json`、`queries_box.json`、`queries_holidays.json`
  - `src/data.py`：`load_coco_instances` 解析時丟掉 segmentation（避免 train 標註吃掉數 GB，Windows 當機的原因）、`with_boxes`；`gallery_path`（COCO / Holidays）；`holidays_records`（id = 500,000,000 + 檔名數字）；`box_queries`
  - `src/integrity.py` + `scripts/check_data.py`：.part、標註數量、manifest（數量、id 唯一、query 不在圖庫、box 類別、Holidays 每組 ≥ 2）、所有圖片可讀、ROxford gnd、cache / 索引 / tag 索引是否涵蓋整個圖庫、手機照片
  - `IR_CONFIG` 環境變數可指定 config（冒煙測試、CI 用）；預期的資料集大小放在 config 的 `integrity:`
  - 02_embed / demo / search.py 改用 `gallery_path`
- [x] 階段 3：評估
  - `src/evaluate.py` 改寫：設定標籤 `rep[@index][+reranker...]`（`config_label` / `parse_config`），共用 `run_query` / `run_config`（latency、索引大小、ANN 的 `recall_loss@10` 對 flat）；Rocchio 以 set 自己的相關性模擬使用者判斷前 `feedback_depth` 名，frozen ranking，latency 為兩輪總和
  - query set：semantic（加 `coverage@10`，看 MMR 的多樣性）、box / box_full（binary，同一批 query 有無裁切）、similar（只從 COCO 圖選原圖）、holidays（排除 query 自己，mAP + recall@k + MRR）、phone（人工 qrels，0–2 分級）；保留 zip 的 `evaluate_semantic` / `evaluate_similar` 介面與欄位
  - `scripts/05_evaluate.py`：預設 cross table（每個 representation、flat），`--configs`、`--experiments`（config 的 `eval.experiments`）、`--tasks`；summary 以 (task, config) 為鍵（舊的 summary.csv 沒有 config 欄也能讀）；FAISS 單執行緒量延遲
  - `scripts/07_judging.py`（pool / kappa / qrels，judgments.html、pool_systems.csv，CSV 用 utf-8-sig 讀，容忍 Excel 的 `2.0`）、`src/metrics.cohen_kappa`
  - `src/revisited.py` + `scripts/08_roxford.py`（bbx 裁切、revisitop compute_map、E / M / H mAP 與 mP@k）
  - `engine.index_dir`（索引大小）；makezip 打包 Holidays 圖與新 manifest
- [x] 階段 4：demo（zip 的版面不變，新增的控制項加在旁邊）
  - 左欄：Representation 下方加 Index（依 `engine.index_kinds` 更新）與 Re-rank（aqe / mmr；tags、phash 時停用）
  - 右欄：結果下方加「Rocchio feedback」accordion（勾選相關 / 不相關後重跑）、「Compare with another representation」accordion（並排比較，保留自舊版）
  - 從 hard queries 載入的評估 query：結果標 ✓ / ✗（依評估的 threshold；保留自舊版的 qrels 標記），上傳新照片後清除
  - 右上角「🌓 Light / dark」切換（使用者要求）：切換 `<body>` 的 `dark` class，記在 localStorage，沒選過時跟作業系統設定；Gradio 5 用 `Blocks(js=)`、Gradio 6 用 `launch(js=)`
  - `app.py --host / --port / --auth user:pass（或 IR_DEMO_AUTH）/ --share`；`allowed_paths` 加 Holidays 資料夾；沒有任何 cache 時印出要先跑哪些腳本
  - `src/demo.run_search`（回傳結果勾選清單）、`DemoState.query_gains`；`search_handler` 介面不變
- [x] 階段 5：建置說明、CI、冒煙測試
  - config `sources:`：所有下載網址（被擋時可換鏡像；冒煙測試用來指向本機 server）；03_tag 的詞表網址也讀這裡
  - `tests/test_smoke.py`（marker `smoke`）：本機 HTTP server 提供假 COCO / Holidays / 詞表，假 encoder 取代 CLIP / SigLIP / DINOv2（pHash 用真的），in-process 跑 01 → check_data → 02 → 03 → 04（四種索引）→ 05 → 05 --experiments → 06 → search.py → 07 pool / kappa / qrels（模擬 Excel 的 BOM）→ 05 phone → check_data → demo build + 搜尋；不跑 08（需要 revisitop 程式碼）
  - `.github/workflows/ci.yml`：Ubuntu + Windows、Python 3.12，compileall → 單元測試 → 冒煙測試；只裝 `requirements-ci.txt`（不含 torch）
  - README / README.zh-TW：狀態、實驗與執行方式、目錄結構、快速開始（PyTorch 對照表、conda-forge、01–08、01 的檢查修復、Holidays FTP、手機照片標註流程）、Windows、Linux 伺服器（--host / --auth / tmux / ufw）、測試與 CI、壓縮檔、demo、時程
  - proposal.md 補上 PDF 的 Demo 一行

## 2026-11-24 伺服器實跑 log 修正（branch `claude/awesome-clarke-uchjdc`，基於 func_merge）

- SigLIP：`02_embed.py --models siglip` 因 `open_clip.get_tokenizer` 需要 `transformers` 而失敗。tokenizer 改成第一次 `encode_text` 才建（只有 CLIP 做 tag 會用到），SigLIP 抽圖片特徵不需要 transformers。
- IVF-PQ：3,491 張時 nbits=8（256 個 PQ centroid）訓練資料不足，FAISS 對每個 sub-quantizer 印警告（32 行）。nbits 改成不超過 log2(N/39)（3,491 張 → 6）。
- check_data：ROxford / RParis（選用）中斷的 `.part` 改為 skip，不算 fail。
- 01_download：小於 1 MB 的檔案顯示 KB（原本 gnd pkl 顯示 `0 MB / 0 MB`）；ROxford 圖片還沒解壓時顯示「not extracted yet; downloading the archives」，不再是「missing or broken; extracting again」。
- 待觀察：clip@ivfpq recall_loss@10=0.30、clip@cluster 0.21（3,491 張）；tags 的 top df 有 saucer / islet 等（Holidays 風景照 + 每張固定 15 個 tag），報告可討論。

## 2026-11-25 第二輪伺服器 log（siglip / dinov2 / phash 都跑完，05 全部有數字）

- ROxford 下載到 647 MB 時 `TimeoutError: The read operation timed out`，整個 01 traceback。`fetch` 改為遇到逾時 / 斷線就從 `.part` 接續重試（最多 5 次，間隔 10 秒；404 等 4xx 不重試）；仍失敗時 01 對該資料集印訊息、保留 `.part`，繼續下一個資料集（RParis），最後 exit 1，讓 `01 --with-roxford && 08` 不會接著跑 08。另修正 `revisited()` 後一個資料集成功會把前一個的失敗蓋成 ✓。
- `search.py my_photo.jpg`：README 的佔位檔名，使用者照抄。README 範例改成 `data/holidays/jpg/100000.jpg --task similar`；找不到檔案時 argparse 錯誤訊息，不再 traceback。
- Gradio 5（伺服器 5.x）：`gr.Blocks(js=)` 印 DeprecationWarning，但 5.50 的 `launch()` 還不收 js。改成 launch 收 js（Gradio 6）就放 launch，否則放 Blocks 並只忽略那一條警告。已用 gradio 5.50 venv 驗證 test_demo 通過、沒有 js 警告。
- 結果觀察（3,491 張）：semantic nDCG@10 siglip 0.648 > dinov2 0.637 > fusion 0.632 > tags 0.615 > clip 0.603；box 上 dinov2 0.745 最高；holidays mAP siglip 0.911；ivfpq recall_loss clip 0.371 / siglip 0.417（nbits 被壓到 6 的代價，40k 時應改善），hnsw 0.000；pairs 合成配對 dinov2 / clip 8/10。
- CI windows 失敗（run 45572248487 等）：冒煙測試在 `07_judging.py pool` 的 `os.path.relpath` 出 `ValueError: path is on mount 'C:', start on mount 'D:'`（runner 的暫存在 C:，repo 在 D:；真實 Windows 上資料與 repo 不同磁碟也會發生）。`_rel` 改為退回絕對路徑（CSV）/ file:// URL（HTML），加單元測試；actions 升到 checkout@v5、setup-python@v6（Node 20 警告）；`third_party/`（revisitop 程式碼）加入 .gitignore。
- 使用者流程：2000 張全部跑通、網頁測完回報正常後，才把預設改成 gallery 40000 / queries 1000，再從 01 重跑一遍。

## 2026-12-04 Windows 桌機完整重跑 40k、Holidays 的 Kaggle 備援

- 在 Windows 11（RTX 3060，Python 3.13，torch 2.11 cu128）從零建環境、01 → 05（含 `--experiments`）全部跑完；`results/summary.csv` 重新產生。和先前提交的數字比：139 個品質數值中 103 個完全相同、138 個差 ≤ 0.005，最大差 0.005（`dinov2@ivfpq`，IVF-PQ 訓練的隨機性）；7 列 holidays 完全相同。
- Holidays 的 FTP（ftp.inrialpes.fr）在這個網路：控制連線可登入，資料連線（被動模式的高埠）逾時，主動模式、IPv6 也一樣；同網路連其他主機的高埠正常，所以是伺服器端或路由問題。官方頁面沒有 HTTP 版本，pascal.inrialpes.fr 已不回應。
- 新增 Kaggle 備援：FTP 失敗時 01 改從 Kaggle 副本 `vadimshabashov/inria-holidays`（Hugging Face 上 `galilai-group/INRIA-holidays` 的載入程式也用它）以 HTTPS 下載單一 zip（2.65 GB，不需帳號）。`kaggle_download_url` 對 kagglehub 用的 DownloadDataset RPC 發 POST、不跟隨 302，拿到有時效的 GCS 簽章網址（每次執行重新取得，支援 HEAD 與 Range 接續）。這不是公開文件化的 API，失敗時照 README 手動放檔案。
  - 驗證：1,491 張、500 組、500 個 query，檔名與官方相同；groundtruth 與檔名分組一致；和官網 28 張縮圖比 pHash，27 張距離 0–6，另 1 張（131802）是同場景另一張照片；重跑後 holidays 七列與先前提交（官方檔案）完全相同。
  - `extract_jpgs` 支援 zip；成功後刪掉 FTP 留下的 `.part`（否則 check_data 會報中斷下載）。
- 下一步（建議）：README 的「Results so far」、照片配對（README 寫 10 組，`results/pairs.csv` 是 20 組）、leakage 段落仍是 2,000 張的數字，需換成 40k；40k 時 semantic mAP 約 0.04（深度 100 除以全部相關張數），報告要說明或加 R-precision；IVF-PQ recall_loss@10 在 40k 是 0.47（clip）/ 0.52（siglip），參數待調；手機照片與標註；hard-query 失敗分析。

## 2026-12-04 封頂 AP、IVF-PQ 調參、困難查詢診斷

- **封頂 AP。** 40k 時語意 mAP 失去意義：R 中位數 1,711.5（最少 81、最多 23,217），排序深度 100，AP 上限是 100/R（中位數 0.058）。新增 `ap@100_capped`（分母 min(R, 100)）與 `p@10`，summary 欄位 `map@100_capped`、`p@10`；`map` 沒有改。`eval.capped_ap_k: 100`，若 `search.eval_depth` 小於它就報錯。`05_evaluate.py --rescore` 用存好的 TREC run 與 qrels 補進既有的 summary 與逐 query CSV，不重新搜尋、不動其他數字。demo 的困難查詢面板與 `per_query_sort_key` 改依封頂 AP 排序，沒有這欄的舊 CSV 仍用 AP。README 的「scored with trec_eval」改成：指標用 Python 依 trec_eval 慣例計算，run 與 qrels 用 TREC 格式輸出。
- **舊數字留檔。** 調參前先存到 `results/archive/`：`summary_2026-11-30_committed.csv`（團隊已提交的版本，README 引用的舊 IVF-PQ 數字來自這份）、`summary_2026-12-04_before_tuning.csv`（這台機器完整重跑、調參前）。
- **IVF-PQ 調參**（`scripts/tune_ivfpq.py`、`src/ann_tuning.py`，全部數據在 `results/ann_tuning/ivfpq_sweep.csv`）。標準：`recall_loss@10` ≤ 0.10。
  - 不用 refine：`nprobe` 8–128 × `m` 32/64 都達不到。最好是 `m` 64：clip 0.316、siglip 0.380、dinov2 0.244；`nprobe` 幾乎沒影響，誤差來自 PQ 量化本身。
  - 用 refine（`IndexRefineFlat`）`k_factor` 2、`m` 32、`nbits` 8、`nprobe` 8，三個模型都達標：recall_loss@10 clip 0.042、siglip 0.034、dinov2 0.023，搜尋約 0.4 ms（flat 4–9 ms）。選 `k_factor` 2 是因為它是達標的最小值，且 refine 存完整向量，大小和 k 無關。
  - 代價：索引大小約等於 flat 加 PQ 編碼（clip 83.8 MB，flat 81.4 MB），不再是 2.8 MB。IVF-PQ 現在是加速選項，不是壓縮選項；報告要這樣說。舊值（m 32、nprobe 8、無 refine）recall_loss clip 0.472 / siglip 0.519 / dinov2 0.389（已提交的 11-30 檔）；README 舊列的搜尋時間改取調參前的檔（同機器）：0.23 / 0.27 / 0.29 ms。
  - 設定在 `configs/default.yaml` 的 `index.ivfpq`（`refine_k_factor: 2`）與 `ann_tuning`；`@ivfpq` 列已用新設定重跑，其他列沒動。
- **困難查詢診斷**（`scripts/diagnose.py traits|candidates|probes|report`、`src/diagnose.py`，輸出在 `results/diagnosis/`，CSV 進 git、`report.html` 不進）。
  - 融合下封頂 AP 最低的 50 個查詢對全部 1,000 個（中位數）：最小相關物件占圖比例 0.005 對 0.019、R 526.5 對 1,711.5、類別數 3.5 對 3；`tag_hit`（前 15 標籤命中 COCO 類別，平均）0.66 對 0.889。
  - Probe：最差的 5 個類別（cat、cow、boat、bird、broccoli）各 10 張 Wikimedia Commons 乾淨照片（作者與授權在 `data/diagnosis/manifest.json`，只當查詢）。融合封頂 AP，probe 對 COCO 單一類別查詢：cat 0.971 對 0.543、cow 0.915 對 0.614、bird 0.975 對 0.653、broccoli 0.882 對 0.785、boat 0.517 對 0.619。除了 boat，乾淨照片都高很多，所以失敗可能主要在 COCO 查詢照片（雜亂、物件小），不是類別；boat 本身就難。這是趨勢不是證明（乾淨的 Commons 照片分布本來就比較容易）。
  - `src/commons.py` 是 probe 照片的 Wikimedia Commons 下載（約每秒一個請求、標準縮圖寬度，避免 429）。
- README（英文與繁中）：「Results so far」換成 40k 數字（加 P@10、mAP@100 封頂，另有相似與 Holidays 表）、為什麼不只看 mAP、ANN 索引表（舊 IVF-PQ 對調參後）、照片配對 20 組、洩漏說明（標籤 nDCG@10 0.6609 → 0.6605、融合 0.6841 → 0.6836）、新增「Hard queries」一節、指令與目錄結構。
- 下一步：
  - **拉到新 config 後必須重建 IVF-PQ。** 設定改成 `refine_k_factor: 2`，舊的 IVF-PQ 索引（沒有 refine）會被當成純 PQ 默默評估，`05 --experiments` 還會把 @ivfpq 的 summary 列覆蓋成 ~0.47 的舊數字。步驟：`python scripts/04_build_index.py --index ivfpq`，再重跑 `python scripts/05_evaluate.py --configs clip@ivfpq siglip@ivfpq --tasks semantic` 與 `--configs dinov2@ivfpq --tasks similar`。`check_data.py` 現在會把 m 或 refine 與 config 不符的 IVF-PQ 索引標成 fail（訊息含 `rebuild with 04_build_index.py --index ivfpq`）。
  - 團隊：拍攝並標註手機照片（`07_judging.py`），做完 phone 的評估；demo 準備；12/23 簡報、1/8 期末報告。
  - 報告可用 `results/diagnosis/report.html` 的範例圖；probe 每類別只有約 10 張、COCO 單一類別查詢 6–9 個，結論要說是趨勢。
  - 可選：HNSW 與 cluster pruning 沒有調參。

## 2026-12-13 合併後驗證

- 拉取 PR #3 合併提交 `581781d`。非模型測試 258 項、真實模型測試 3 項均通過，資料與快取檢查 44 通過、手機照片跳過。
- 以 41,491 張圖庫重建三個 IVF-PQ 索引，各重跑 1,000 題。CLIP、SigLIP、DINOv2 的前十漏找比例依序為 4.20%、3.34%、2.30%。這次重跑的數據另存，原本同機比較仍使用 PR #3 的正式彙總。[驗證結果](../results/ann_tuning/verification_2026-12-13.csv)
- 另用 11 月排名重算 42 組設定，重跑特徵診斷，產生三個失敗案例與調參圖。[歷史重算](../results/archive/rescore_2026-12-13.csv) · [案例](../results/diagnosis/cases_2026-12-13.csv) · [期末報告](../report.md)
- 手機評估與正式展示仍需照片及雙人標註，相關項目保留於期末報告。

## 2026-12-16 Demo 比較分頁

- 新增 Compare 分頁（`app/app.py` `compare_tab`，邏輯在 `src/demo.py`）：同一張照片一次跑多組設定，一組一列；預設組合與範例放在 `demo.compare`、`demo.examples`。舊的「Compare with another representation」折疊區拿掉。
- 範例從 `results/per_query` 挑：67213 的狗框選前後融合 P@10 0→1；Holidays 500131700 只有 DINOv2 找得到；265748 旋轉後 pHash 找不到。
- 修了 Windows 上的 Gradio 6.33 問題（main 上就有）：程式把照片放進編輯器後，編輯器會自動重新上傳，Gradio 在背景覆寫內容雜湊相同的快取檔，同時開始的事件會讀到寫一半的檔（`cannot identify image file`），於是載入困難查詢後按 Search 會出錯。`app.py` 改寫 `gradio.routes.move_uploaded_files_to_cache`：目的檔已存在就不覆寫。另外編輯器自動重新上傳時也會觸發 upload 事件，原本會清掉已載入的評估查詢（✓／✗ 標記消失）；改成程式放入照片後 `demo.upload_echo_s` 秒內的 upload 不算新照片。編輯器改存 PNG，按 Compare 的結果和範例自動跑的一致。

- 同日追加：Compare 一次跑語意與相似兩組設定，用 Show 切換顯示；新增「Add photos to the gallery」可一次加入多張照片，加入的照片成為下一張上傳照片的目標；重排的列改畫重排前後的名次變化圖（`src/demo_flow.py`，縮圖走 Gradio 的 `/gradio_api/file=`），搜尋分頁開重排或 Rocchio 時也會顯示。Compare 也有 Rocchio 列：有已知答案時用答案判斷前 10 名當回饋（同評估），顯示重新搜尋的排名（不固定前 10）；新增範例 243204（融合 3/10 → alpha-QE 5/10 → Rocchio 6/10，從 60 題掃出來的）。範例改依功能分組（語意 vs 相似、裁切、重排、編輯），相似重排用 Holidays 500119100（從 200 題掃出：dinov2 #8、aqe #10、mmr #6、rocchio #2；Rocchio 的模擬回饋包含目標本身，所以升得最多）。

## 重要決策

- **data/ 結構與舊 branch 相容**：`data/coco/annotations`、`data/coco/{train2017,val2017}`、`data/holidays/jpg`、`data/datasets/<ds>` 都和舊 branch 一樣，伺服器上已下載的資料可以直接用；舊位置的 `data/coco/annotations_trainval2017.zip` 會自動搬到 zip 版本的位置 `data/annotations_trainval2017.zip`。
- **Holidays 併入圖庫**（依 zip 的 README）：`holidays.merge: true`。預設 2,000 張的小圖庫時 Holidays 佔比很高（1,491 張），擴大到 40k 時約 3.6%。Holidays 圖沒有 COCO 類別，semantic 評估中一律不相關。
- **使用者要求「download 先檢查 data 完不完整，再決定接續或重下」**（2026-11-23）：舊 branch 已先加上（commit b3344f6，讓伺服器馬上能用），新 branch 的 01 用同一套邏輯。
- **IVF-PQ 參數隨圖庫大小調整**：`nlist: null` = round(√N)（與 cluster pruning 的 leader 數同量級），nbits 不超過 log2(N)，m=32 可整除 384 / 512 / 768。預設圖庫只有 2,000 張，固定 nlist=256 會訓練不足。
- **ANN 索引延遲載入**：40k 張時每個 HNSW 約 100 MB，demo 啟動只載 flat；`_added` 紀錄 demo 加入的圖，延遲載入的索引會補上，結果才和 flat 一致。
- **Rocchio 沒有回饋時不報錯**：結果不變，`SearchResponse.notes` 說明。回饋中不在圖庫的 id 忽略。
- **dark mode**（使用者 2026-11-23 要求）：階段 4 在 demo 加切換。
- **新 branch**：伺服器正在用 `feat/zero-shot-search` 下載資料，避免中途改到它；新 branch 完成後再讓使用者切換。
- **cache / data 不進 git**：沿用 zip 的 `.gitignore`。

## 匯入階段的測試指令與結果

```bash
SP=/tmp/claude-1000/-home-user-projects-landmark-retrieval/f04e3a8f-3702-474e-8cc3-e040267ca451/scratchpad
PYTHONPATH=$SP/pylib:$SP/pylib_gr python3 -m pytest -q -p no:cacheprovider -m "not models"
```

- 階段 0（匯入後未修改）：132 passed、1 failed（`test_resolve_device_cpu_passthrough` 需要 torch，sandbox 沒有）。
- 階段 5：完整環境 197 passed + 冒煙 5 passed；只裝 `requirements-ci.txt` 的乾淨環境（沒有 torch）同樣 197 + 5 passed。冒煙測試的輸出檢查過：交叉表、experiments（含 Rocchio、ANN recall loss、index_mb）、pairs、kappa、phone 評估、check_data（39 passed / 2 skipped / 0 failed）都有實際數值。GitHub Actions 尚未實際跑過（branch 未 push）。
- 階段 4：197 passed（test_demo 新增 index / rerank / Rocchio / ✓✗ 標記 / launch 參數）。以假 engine 實際 `launch()`：`/` 200、`--auth` 時未登入的 `/config` 401、設定裡有 theme JS；直接呼叫 UI 事件函式（search + compare、rocchio、on_task、on_rep、on_add）結果正確。沒有瀏覽器，dark mode 的實際畫面未目視確認。
- 階段 3：193 passed（新增 `test_evaluate_extra.py`、`test_judging_revisited.py`）。05 / 07 / 08 的完整流程要等階段 5 的冒煙測試（假 encoder）才會實際跑過。
- 階段 2：181 passed（新增 `test_download.py`（本機 HTTP server：接續、過小 / 過大檔案、check-only、全 0 封存檔重試、圖片檢查）、`test_integrity.py`、test_data 的 boxes / Holidays / box query / gallery_path）。另以假的 HTTP server 跑完整的 `01_download.py --with-roxford`：全新下載 → 製造損壞（截斷的圖庫圖、空的 Holidays 圖、刪掉的 ROxford 圖、被截斷且已改名的標註 zip、截斷的 val JSON）→ `--check-only` 不改任何檔案 → 修復 → 再 check 全部完整、沒有 .part；`check_data.py` passed 22 / skipped 7 / failed 0。
- 階段 1：162 passed（新增 `test_index_kinds.py`、`test_engine_rerank.py`、re-ranker 與 SearchRequest 的測試）。zip 附的真實 cache（2,000 張 CLIP / DINOv2 / pHash）跑 `04_build_index.py --index flat cluster ivfpq hnsw` 成功（IVF-PQ 0.68 MB vs flat 3.9 MB）。

## 2026-11-24 交接時的待辦（歷史紀錄）

程式部分完成。需要使用者 / 真實環境做的：

- 伺服器：從 sandbox fetch `feat/ir-image-search`，在 Linux 伺服器建環境，跑 01（會沿用並修復舊 branch 下載的資料）→ 02 → 03 → 04 → 05，確認真實模型（open_clip SigLIP、timm DINOv2）與 08（revisitop）可以跑
- CI：
  - 第一次（run 45165055363，ab95e1a）：ubuntu 通過；windows 只有 test_demo::test_evaluation_query_results_are_marked 失敗（測試用 "/" 切路徑，Windows 是 "\\"），68894f7 改用 Path.stem
  - 第二次（run 45396359419）：仍是 failure，**原因未查**；也還沒確認它跑的是不是 68894f7。下一步先抓 log：
    `gh run view 45396359419 --json headSha,jobs`，再用 `gh api repos/hyouka0904/IR_final/actions/jobs/<job id>/logs` 看失敗的 job
  - sandbox 讀不到 GitHub API（401）；使用者在伺服器跑 `sbx secret set github --sandbox ir-final -t "$(gh auth token)"` 後，sandbox 才能自己讀 CI log、push
  - Windows 的測試只能在 GitHub windows runner 或 Windows 電腦上跑（`python -m pytest -q -m "not models"`）；Linux 部分在 sandbox 跑（PYTHONPATH 指到 scratchpad 的 pylib / pylib_gr）
- 拍手機照片、兩人標註、kappa
- 決定是否放大到 40k / 1,000 / 1,000（`data.*`），並調整 IVF-PQ / HNSW 參數
