# Zero-Shot 以圖搜圖引擎

[English](../README.md) | **繁體中文** | [期末報告](../report.md)

這是資訊檢索課程的期末專題：一個純以圖搜圖的引擎。使用者上傳任意一張自己拍的照片，系統從約 4 萬張日常照片的圖庫中回傳排序結果。同一個圖庫支援兩種任務：

- **語意搜尋：** 找「同一類」的影像。拿自家的貓去查，會回傳圖庫裡其他的貓，即使圖庫裡沒有這隻貓。
- **相似影像搜尋：** 找「看起來是同一張」的影像。包括被裁切、調色、壓縮或翻拍的版本，以及同一場景的其他照片。

系統不訓練、不 fine-tune 任何模型，所有元件都是預訓練的，任何照片都能直接查詢（zero-shot）。

> **狀態：** 搜尋與評估功能已實作：CLIP、SigLIP、DINOv2、pHash；FAISS Flat、HW2 cluster pruning、IVF-PQ、HNSW；CLIP zero-shot 標籤建成 HW1 格式的倒排索引並用 HW2 的 BM25 計分、RRF 融合；alpha-QE、Rocchio、MMR；合成編輯、INRIA Holidays、框選查詢、手機照片人工標註與 Cohen's kappa、ROxford／RParis 補充實驗；Gradio demo、照片配對檢查、資料完整性檢查，以及在 Windows 與 Linux 上跑的 CI。[4 萬張圖庫的完整評估](../results/summary.csv)與 [ROxford／RParis 補充評估](../results/roxford/summary.csv)已完成。手機照片的人工標註仍待進行（見「時程」）。

## 目錄

- [快速開始](#快速開始)
  - [1. 建立環境](#1-建立環境)
  - [2. 依序執行](#2-依序執行)
  - [Windows](#windows)
  - [在 Linux 伺服器上執行，從區網或 VPN 連線](#在-linux-伺服器上執行從區網或-vpn-連線)
  - [測試與 CI](#測試與-ci)
  - [用壓縮檔在別台電腦執行](#用壓縮檔在別台電腦執行)
- [為什麼分兩個任務](#為什麼分兩個任務)
- [系統架構](#系統架構)
- [資料集](#資料集)
- [評估](#評估)
- [目錄結構](#目錄結構)
  - [工程規範](#工程規範)
- [Demo](#demo)
- [時程](#時程)
- [專案文件](#專案文件)
- [團隊](#團隊)
- [致謝](#致謝)
- [授權](#授權)

## 快速開始

預設設定跑完整規模：圖庫共 41,491 張（COCO 40,000 張與 INRIA Holidays 1,491 張），語意查詢與相似查詢各 1,000 張。想先快速試跑，可以把 `configs/default.yaml` 裡的 `data.*` 調成 2,000／200／200。步驟 02、03、08 支援 GPU 推論，檢索與評估可以在 CPU 上執行。

### 1. 建立環境

需要 Python 3.11 以上。先依顯示卡驅動裝 PyTorch，再裝其他套件：

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows（PowerShell：.venv\Scripts\Activate.ps1）
source .venv/bin/activate         # Linux／macOS
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # 見下表
pip install -r requirements.txt
python -c "import torch, faiss, open_clip; print(torch.__version__, torch.cuda.is_available())"
```

| `nvidia-smi` 顯示的 `CUDA Version` | `--index-url` 結尾 |
|---|---|
| 12.8 以上（含 13.x） | `cu128` |
| 12.6、12.7 | `cu126` |
| 12.4、12.5 | `cu124`，並指定 `"torch==2.6.*" "torchvision==0.21.*"` |
| 更舊 | 先更新驅動（`cu121` 最高只有 torch 2.5.1，open_clip 不支援） |
| 沒有 NVIDIA 顯卡 | 拿掉 `--index-url`（裝 CPU 版） |

用 conda 的話，從 conda-forge 建環境就不需要同意 Anaconda 的服務條款：`conda create -n zsis -c conda-forge --override-channels python=3.12`。

### 2. 依序執行

```bash
python scripts/01_download.py --check-only --with-roxford   # 哪些完整、哪些下載到一半、哪些壞掉
python scripts/01_download.py            # 標註、COCO 子集、Holidays；會接續下載並修復
python scripts/check_data.py             # 資料完整性檢查（02–04 之後再跑一次：快取是否涵蓋整個圖庫）
python scripts/02_embed.py --models clip siglip dinov2 phash
python scripts/03_tag.py                 # CLIP zero-shot 標籤 -> cache/tags*/（HW1 postings 格式）
python scripts/04_build_index.py --index flat cluster ivfpq hnsw
python scripts/05_evaluate.py            # 所有查詢集的交叉表
python scripts/05_evaluate.py --experiments   # 消融、重排、索引比較
python scripts/05_evaluate.py --rescore  # 用存好的 run 把 map@100_capped、p@10 補進舊結果
python scripts/tune_ivfpq.py --refine    # IVF-PQ 參數掃描 -> results/ann_tuning/ivfpq_sweep.csv
python scripts/diagnose.py traits        # 困難查詢的特徵 -> results/diagnosis/（接著 probes、report）
python scripts/06_pairs.py               # 照片配對檢查 -> results/pairs.csv
python scripts/01_download.py --with-roxford && python scripts/08_roxford.py   # 補充實驗
python scripts/search.py data/holidays/jpg/100000.jpg --task similar --index hnsw --rerank aqe mmr
python run.py                            # 網頁 demo，開 http://127.0.0.1:7860
```

- **01 會先檢查再下載。** 完整的檔案跳過；中斷的下載（`.part`）接續；比遠端小的封存檔（舊版程式中斷留下的）也接續；比遠端大或解不開的重新下載；壞掉的圖（大小為 0、讀不出來、被截斷）刪掉後重新下載或解壓。中斷後直接重跑即可。`--check-only` 只回報、不改任何檔案；`--skip-holidays` 不下載 Holidays。
- **Holidays 放在 FTP 上**，有些網路會擋。FTP 傳輸放棄時（60 秒收不到資料，重試 5 次後），01 會改從 [Kaggle 的副本](https://www.kaggle.com/datasets/vadimshabashov/inria-holidays)以 HTTPS 下載同樣的 1,491 張圖（`sources.holidays_kaggle`，一個 2.65 GB 的 zip，不需要 Kaggle 帳號）。若也失敗，就不含 Holidays 繼續後面的步驟（之後 `holidays` 查詢集會略過）：可以在 `sources.holidays` 換成鏡像站，或在別的網路下載 `jpg1.tar.gz`／`jpg2.tar.gz` 放到 `data/holidays/` 再重跑 01。
- **05 的選項：** `--configs fusion+aqe clip@hnsw …` 跑指定的設定組合，`--tasks semantic box …` 跑指定的查詢集。搜尋一律在單一 CPU 執行緒上計時。
- **手機照片（使用者研究）：** 把約 100 張照片放到 `data/phone/`（HEIC 請先轉檔）。`07_judging.py pool` 會寫出 `results/phone/judgments.csv`（順序打亂、不含系統名稱）和看圖用的 `judgments.html`；兩位評審分別在 `judge_a`／`judge_b` 填 0／1／2（用 Excel 填也可以）。接著跑 `07_judging.py kappa`、`07_judging.py qrels`、`05_evaluate.py --tasks phone`。
- **`05 --rescore`** 用存好的 100 名深度 TREC run 與 qrels，把 `map@100_capped` 與 `p@10` 兩欄補進既有的 `summary.csv` 和逐 query CSV，不重新搜尋，也不改動任何其他數字。一般執行的 `05` 本來就會算這兩欄。
- **`tune_ivfpq.py`** 在真實圖庫上對 clip、siglip、dinov2 掃描 `nprobe`、`m`（加 `--refine` 再掃 refine 的 `k_factor`），和 `05` 一樣在單一 CPU 執行緒上計時；`--models`、`--limit N`（只用前 N 個查詢，試跑用）、`--out` 可改範圍與輸出位置。選定的設定請手動寫進 `index.ivfpq`（見「評估」）。
- **`diagnose.py`** 有四個階段：`traits`（逐 query 特徵、逐類別分數、困難查詢與全體的比較）、`candidates --category <id> --commons "<Commons 分類>"`（列出 Wikimedia Commons 的照片，供手選 probe）、`probes`（下載 `diagnosis.probes` 列出的 probe 照片並搜尋）、`report`。Probe 照片來自 Wikimedia Commons，作者與授權記在 `data/diagnosis/manifest.json`；這些照片只當查詢，不加入圖庫。
- 要用 `trec_eval` 重新計分 TREC run，請加 `-l 2`（等級 ≥ 2 的圖就是 mAP 算作相關的那些），例如 `trec_eval -l 2 -m map -m ndcg_cut.10 results/runs/semantic.qrels results/runs/semantic_clip.run`。trec_eval 的 nDCG 用的是 0–3 的整數等級，所以和 `summary.csv` 裡用小數增益算出的 nDCG 會有些微差距。

### Windows

全部都是 Python，不需要 bash、WSL、curl、wget、unzip 或 tar。路徑請用 `/`，同一份指令在兩個系統上都能用。

- repo 放在只有英數字、且不在 OneDrive 同步範圍內的路徑（FAISS 無法把索引寫到含中文的路徑，資料加快取也超過 10 GB），例如 `C:\work\ir_image_search`。
- 設定 `PYTHONUTF8=1`，讓 Python 用 UTF-8 而不是系統編碼（繁中是 cp950）讀寫檔案：`setx PYTHONUTF8 1`（之後開的終端機生效），用 conda 則是 `conda env config vars set PYTHONUTF8=1`。
- demo 請開 `http://127.0.0.1:7860`；`0.0.0.0` 是伺服器監聽的位址，瀏覽器打不開。

### 在 Linux 伺服器上執行，從區網或 VPN 連線

```bash
tmux new -s demo                                  # 登出後繼續執行（Ctrl+B 再按 D 離開）
python run.py --host 0.0.0.0 --auth 'team27:請換成你的密碼'
hostname -I                                       # 伺服器的 IP
sudo ufw allow from 192.168.0.0/16 to any port 7860 proto tcp   # 有開 ufw 才需要；網段依實際環境修改
```

其他電腦開 `http://<伺服器 IP>:7860`（走 VPN 時用 VPN 網卡的位址，例如 Tailscale 的 `100.x.x.x`）。請替換範例密碼，並透過 `--auth`（或環境變數 `IR_DEMO_AUTH=帳號:密碼`）啟用 Gradio 登入。`--port` 換 port，`--share` 另外產生暫時的 Gradio 公開網址。01–05 這些耗時的步驟也建議在 tmux 裡跑。

### 測試與 CI

```bash
python -m pytest -m "not models and not smoke"   # 單元測試，幾秒鐘
python -m pytest -m smoke                         # 用假資料把 01–07 從頭跑一遍
python -m pytest -m models                        # 真實的 CLIP／SigLIP／DINOv2 權重
```

冒煙測試用本機 HTTP server 提供一份很小的假 COCO／Holidays，並以假的 encoder 取代模型，所以不需要網路、GPU 或模型權重；過程中也會跑資料完整性檢查。GitHub Actions（`.github/workflows/ci.yml`）在每次 push 與 PR 時，於 Ubuntu 和 Windows 上跑語法檢查、單元測試和冒煙測試，只安裝 `requirements-ci.txt`（不含 torch）。 CI 一次執行所有不需要模型權重的測試，要求 `src` 與 `app` 的合計行覆蓋率至少達到 90%。

### 用壓縮檔在別台電腦執行

`python scripts/makezip.py` 會把專案打包成 `dist/ir_image_search-<日期>.zip`。裡面有程式碼、圖庫的圖（COCO 與 Holidays）、val 圖、manifest、標籤清單、照片配對、embedding／標籤／索引的快取，以及每個查詢的結果，所以拿到的人不用重新下載或重抽 embedding。加 `--code-only` 則只打包 git 裡的檔案。不會打包的有：`.venv`、`data/user/` 裡從 demo 加進去的照片，以及 `instances_train2017.json`（只有 `01_download.py` 用得到）。

拿到壓縮檔的電腦：

```bash
cd ir_image_search
python -m venv .venv && .venv/Scripts/activate   # Windows；其他系統用 .venv/bin/activate
pip install -r requirements.txt
python -m pytest -m "not models"       # 應該全部通過
python run.py                          # demo，開 http://127.0.0.1:7860
python scripts/05_evaluate.py          # 重現 results/summary.csv
```

首次載入模型時會從 Hugging Face 下載權重，啟動 Demo 的預熱也可能觸發下載。

### 打包離線 Demo 給講台電腦

若已有 `IR-Demo-Windows.zip`，請直接參閱 [Demo](#demo)。若要另外製作 `IR-Demo-Windows-x64-YYYYMMDD.zip`，請在備妥資料與索引的 Windows x64 電腦上執行下列指令。

```powershell
python -m pip install uv
python util/pack_demo.py
```

打包時需要上網取得獨立 Python 和 CPU 依賴。程式會沿用已準備好的圖庫、索引與本機模型權重，離線驗證權重，再把 ZIP 寫到 Git 忽略的 `dist/`。可先用 `python util/pack_demo.py --check` 檢查打包素材。

使用這份帶日期的壓縮檔時，請完整解壓縮到簡短且可寫的路徑，例如 `C:\Demo`。雙擊 `Start Demo.cmd`，等終端機顯示服務就緒後，用瀏覽器開啟 `http://127.0.0.1:7860`。在同一個終端機按 Ctrl+C 就會關閉前後端。Demo 使用壓縮檔內附的 Python 和權重在 CPU 執行。壓縮檔有數 GB，而且 CPU 第一次搜尋可能較慢，請在報告前用講台的 Windows x64 電腦試跑一次。

## 為什麼分兩個任務

同一張 query 在不同任務下，相關的結果不一樣。以一張「貓在沙發上」的照片為例，語意搜尋認為所有的貓都相關，相似影像搜尋則只認這張照片的副本。本專題的核心問題是：

> **哪一種影像表示適合哪一種檢索任務？**

兩個任務共用同一個圖庫、同一套索引和同一套評估框架，只替換影像表示和相關性的定義。

## 系統架構

```mermaid
flowchart LR
    subgraph 離線
        G[圖庫影像] --> C[CLIP / SigLIP embedding]
        G --> D[DINOv2 embedding]
        G --> H[pHash]
        C --> T[CLIP zero-shot 標籤]
        C --> FC[(FAISS 索引)]
        D --> FD[(FAISS 索引)]
        T --> II[(Inverted index)]
    end
    subgraph 線上
        Q[查詢照片] --> P["EXIF 轉正、縮放、框選裁切"]
        P --> S{任務}
        S -->|語意| R1["CLIP kNN + 標籤 BM25，RRF 融合"]
        S -->|相似| R2["DINOv2 kNN／pHash Hamming 距離"]
        R1 --> RR["Re-rank：Rocchio、alpha-QE、MMR"]
        R2 --> OUT[排序結果]
        RR --> OUT
    end
    FC -.-> R1
    II -.-> R1
    FD -.-> R2
```

| 元件 | 選擇 | 說明 |
|---|---|---|
| 語意表示 | CLIP（OpenCLIP ViT-B/32）、SigLIP | 以文字監督訓練，相似度接近人的類別概念；SigLIP 作為第二個語意模型，和 CLIP 比較 |
| 外觀表示 | DINOv2 | 只用影像自監督學習，對外觀和構圖敏感 |
| 經典基準 | pHash（64 位元） | 感知雜湊，以 Hamming 距離比對，只能處理輕微編輯 |
| Sparse 線 | CLIP zero-shot 標籤 → inverted index → BM25 | 每張圖取前 15 個概念標籤當作「文件」。詞表取自外部固定的類別名稱（COCO、Open Images、Places），不從圖庫學習 |
| 融合 | Reciprocal Rank Fusion | 合併 dense 和 sparse 的排序；共同標籤可以解釋結果為什麼相關 |
| 回饋 | Rocchio（使用者勾選）、alpha-QE（自動） | Rocchio 把 query 向量移向勾選的結果；alpha-QE 是 pseudo-relevance feedback |
| 多樣性 | MMR | 意圖不明確時（要找貓還是沙發？），讓前幾名涵蓋不同解讀 |
| 索引 | FAISS Flat、cluster pruning（≈ IVF）、IVF-PQ、HNSW | 量測 recall 損失、延遲和索引大小；IVF-PQ 多了向量壓縮 |

## 資料集

兩個任務共用主圖庫：

- **圖庫：** MS-COCO train2017 的 4 萬張子集。
- **語意 query：** val2017 的 1,000 張，都不在圖庫中。結果和 query 共有的 COCO 物體類別比例越高，相關程度越高（分級相關性）。
- **相似 query：**
  - 從圖庫抽 1,000 張，自動加上裁切、旋轉、調色、JPEG、模糊等編輯，正確答案就是原圖。
  - 併入 INRIA Holidays，提供真實的同場景照片。
- **人工評估：** 約 100 張手機照片，以 pooling 評分（見「評估」）。
- **外部 benchmark（補充實驗）：** [ROxford5k／RParis6k](https://github.com/filipradenovic/revisitop)，依 revisitop 官方協定評估，只用於相似影像任務。它們不併入共用圖庫，用途是讓相似任務的結果能和文獻對照。

候選的開源資料集，依本專題的適合度排序（2026-11-18 確認可取得）：

| # | 資料集 | 規模 | 標註 | 適用任務 | 取得方式／授權 |
|---|---|---|---|---|---|
| 1 | [MS-COCO 2017](https://cocodataset.org/)（[HF 鏡像](https://huggingface.co/datasets/detection-datasets/coco)） | train 117k、val 4.95k | 80 類物體，多標籤 | 語意 + 相似（合成編輯） | 直接下載；標註為 CC BY 4.0 |
| 2 | [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html)（子集） | val 41,620 張（全集 9.18M） | 20,638 類 image-level labels | 語意 + 相似（合成編輯） | `downloader.py` 或 FiftyOne；圖片多為 CC BY 2.0 |
| 3 | [Unsplash Lite](https://github.com/unsplash/datasets) | 約 25k | 只有關鍵字 | Demo；相似（合成編輯） | 約 700 MB；商用與非商用皆可，但不可重新散佈圖片 |
| 4 | [INRIA Holidays](https://thoth.inrialpes.fr/~jegou/data.php.html) | 1,491 張，500 個 query | 同場景分組 | 相似（真實） | FTP，失敗時由 01 改從 Kaggle 以 HTTPS 下載 |
| 5 | [INRIA Copydays](https://thoth.inrialpes.fr/~jegou/data.php.html) | 原圖 + 裁切／JPEG／強攻擊版 | 副本對應 | 相似（真實編輯） | 頁面列有 HTTP 壓縮檔 |
| 6 | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) | 30,607 張 | 256 類，單標籤 | 語意 + 相似（合成編輯） | 1.2 GB 直接下載；CC BY 4.0 |
| 7 | [Places365](https://github.com/CSAILVision/places365) | 365 類場景 | 場景標籤 | 語意（場景） | tar 檔放在 data.csail.mit.edu；確認時主站連線失敗 |
| 8 | [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k)（HF 鏡像） | 31,014 張 | 每張 5 句 caption，無類別 | 語意（需從 caption 推相關性） | 4.4 GB；限非商業研究 |
| 9 | [California-ND](https://sites.google.com/site/vonikakis/datasets) | 701 張個人照片 | 10 位標註者給的近似重複機率 | 相似（真實） | 壓縮檔加密，需 email 索取密碼 |
| 10 | [DISC21](https://ai.meta.com/datasets/disc21-dataset/) | 1M 參考圖 + 50k query | 副本對應 | 相似（真實編輯） | 約 350 GB；頁面未寫授權 |

## 評估

run 與 qrels 以 TREC 格式輸出；指標本身是用 Python 依 `trec_eval` 的慣例計算的。

| 任務 | 指標 |
|---|---|
| 語意搜尋 | nDCG@10、P@10、mAP 與封頂 AP（`map@100_capped`）；以共同 COCO 類別定義分級相關性 |
| 相似影像搜尋 | Recall@1、Recall@10、MRR，依編輯類型分開報告 |
| 手機照片 query | 每個系統取前 10 名合併成 pool，兩位標註者各給 0/1/2 分；計算 nDCG@10 和 Cohen's kappa |
| 效率 | 分 embedding、搜尋、re-rank 三段的延遲中位數，索引大小，ANN 相對於 Flat 的 recall 損失。搜尋一律在 CPU 上量，因為 FAISS 的 HNSW 只支援 CPU，這樣比較才公平 |
| 逐 query 診斷 | 記錄每個 query 在每組設定下的 AP、封頂 AP 與 P@10；依封頂 AP（欄位不存在時用 AP）由低到高列出困難 query，用於錯誤分析並顯示在 demo 中 |

**實驗**（執行方式見「快速開始」）

1. 4 種表示（CLIP、SigLIP、DINOv2、pHash）× 2 個任務的交叉表：`05_evaluate.py`。
2. 語意任務的消融實驗：只用 CLIP、只用標籤 BM25、RRF 融合，再分別加上 alpha-QE 和 MMR：`05_evaluate.py --experiments`（設定組合在 `eval.experiments`）。
3. 依編輯類型比較 DINOv2 和 pHash 的強健度：`similar` 那幾列的 `*_crop`、`*_rotation` 等欄位。
4. Flat、cluster pruning、IVF-PQ、HNSW 的比較：`@cluster`、`@ivfpq`、`@hnsw` 那幾列的 `recall_loss@10`、`index_mb` 和延遲。
5. 意圖消歧：`box`（查詢裁成單一物件）對照 `box_full`（同一批查詢不裁切），有無 MMR。
6. 真實的同場景配對：`holidays` 那幾列（mAP、Recall@1/10、MRR）。
7. 補充實驗：相似影像任務在 ROxford／RParis 上的表現（Easy／Medium／Hard mAP）：`08_roxford.py`。

設定組合的寫法是 `表示[@索引][+重排…]`，例如 `fusion`、`clip@hnsw`、`fusion+aqe+mmr`。Rocchio 用模擬使用者評估：以該查詢集自己的相關性判斷第一次排序的前 10 名，帶著這些回饋重新查詢，已判斷的結果維持原位（frozen ranking），所以只有 Rocchio 在它們之後帶進來的結果會影響分數。延遲包含兩輪查詢。

**目前結果**（完整規模：圖庫 41,491 張、語意查詢 1,000 張；`results/summary.csv`）

| 語意任務 | nDCG@10 | P@10 | mAP | mAP@100 封頂 |
|---|---|---|---|---|
| CLIP kNN | 0.679 | 0.750 | 0.0365 | 0.588 |
| SigLIP kNN | 0.719 | 0.798 | 0.0402 | 0.640 |
| DINOv2 kNN | 0.691 | 0.768 | 0.0388 | 0.629 |
| pHash | 0.140 | 0.144 | 0.0005 | 0.062 |
| 標籤 BM25 | 0.661 | 0.726 | 0.0373 | 0.599 |
| RRF 融合（CLIP＋標籤） | 0.684 | 0.761 | 0.0379 | 0.605 |
| RRF 融合＋alpha-QE | 0.682 | 0.757 | 0.0387 | 0.616 |
| RRF 融合＋Rocchio（模擬使用者） | 0.684 | 0.761 | 0.0394 | 0.626 |
| 標籤 BM25，不含 COCO 標籤 | 0.661 | 0.727 | 0.0372 | 0.598 |
| RRF 融合，不含 COCO 標籤 | 0.684 | 0.761 | 0.0379 | 0.605 |

| 相似任務 | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| CLIP（1,000 個編輯查詢） | 0.995 | 0.999 | 0.997 |
| SigLIP | 0.990 | 0.998 | 0.993 |
| DINOv2 | 0.993 | 0.999 | 0.995 |
| pHash | 0.607 | 0.621 | 0.612 |

| Holidays（500 個查詢） | mAP | Recall@1 | MRR |
|---|---|---|---|
| CLIP | 0.880 | 0.888 | 0.914 |
| SigLIP | 0.898 | 0.900 | 0.926 |
| DINOv2 | 0.870 | 0.872 | 0.900 |
| pHash | 0.043 | 0.046 | 0.056 |

**為什麼 4 萬張時不能只看 mAP。** 一個語意查詢的相關圖片數 R 中位數是 1,711.5 張（最少 81、最多 23,217），而排序只有 100 名深。一般的 AP 除以全部 R 張相關圖，所以就算前 100 名全中，最高也只有 100/R，在中位數時是 0.058。這就是上面每個 mAP 都在 0.04 附近、而且主要反映查詢類別有多常見的原因。`map@100_capped` 改除以 min(R, 100)：範圍是 0 到 1，反映的是排序品質（`eval.capped_ap_k` 預設 100）。`map` 照舊留在 `summary.csv`，沒有改。`p@10` 是前 10 名中相關結果的比例。

**ANN 索引**（41,491 張；`recall_loss@10` 是索引漏掉的 flat 前 10 名的比例；搜尋在單一 CPU 執行緒上）

| 索引 | 表示 | recall_loss@10 | 索引 MB | 搜尋 ms |
|---|---|---|---|---|
| Flat | CLIP / SigLIP / DINOv2 | 0 | 81.4 / 121.9 / 61.1 | 5.80 / 8.95 / 4.41 |
| Cluster pruning | CLIP / SigLIP / DINOv2 | 0.204 / 0.160 / 0.131 | 81.7 / 122.2 / 61.4 | 1.37 / 1.87 / 1.00 |
| HNSW | CLIP / SigLIP / DINOv2 | 0.0003 / 0.0008 / 0.0005 | 92.1 / 132.6 / 71.9 | 0.58 / 0.68 / 0.55 |
| IVF-PQ 舊（m 32、nprobe 8、無 refine） | CLIP / SigLIP / DINOv2 | 0.472 / 0.519 / 0.389 | 2.80 / 3.25 / 2.58 | 0.23 / 0.27 / 0.29 |
| IVF-PQ 調整後（加 refine `k_factor` 2） | CLIP / SigLIP / DINOv2 | 0.042 / 0.034 / 0.023 | 83.8 / 124.8 / 63.4 | 0.39 / 0.47 / 0.38 |

舊 IVF-PQ 那列的 `recall_loss@10` 與索引大小引自團隊已提交的 `results/archive/summary_2026-11-30_committed.csv`；搜尋時間改取 `results/archive/summary_2026-12-04_before_tuning.csv`（和其他列同一台機器、同樣未調參的設定，兩份的 recall 損失相差不到 0.005）。其餘來自目前的 `results/summary.csv`。調參掃描（`scripts/tune_ivfpq.py`，每一列都在 `results/ann_tuning/ivfpq_sweep.csv`）試了 `nprobe` 8 到 128、`m` 32 與 64，目標是 `recall_loss@10` 不超過 0.10。不用 refine 時沒有任何設定達標：最好的是 `m` 64，CLIP 0.316、SigLIP 0.380、DINOv2 0.244，而且 `nprobe` 幾乎沒有影響，表示誤差來自乘積量化本身，不是掃描哪些 cell。加上 `refine_k_factor` 2（FAISS `IndexRefineFlat`：用精確向量對 PQ 找出的 2k 個候選重新計分）後，三個模型在 `m` 32、`nbits` 8、`nprobe` 8 都達標，速度仍比 flat 快很多。代價是 refine 要存完整向量，索引大小約等於 flat 加上 PQ 編碼：IVF-PQ 現在是加速選項，不再是壓縮選項。選定的值寫在 `configs/default.yaml` 的 `index.ivfpq`。`summary.csv` 的 `@ivfpq` 列已用它們重跑，其他列沒有動。

**照片配對**（`scripts/06_pairs.py`、`results/pairs.csv`）。目前先用 20 組合成配對（COCO val 的原圖加進圖庫，經過裁切 0.6＋旋轉＋調色＋JPEG 壓縮的版本當查詢）。配對的另一張排第 1／進前 10 的組數（語意任務；相似任務的組數相同）：CLIP 16/20、18/20，SigLIP 14/20、16/20，DINOv2 17/20、19/20，融合 8/20、15/20，標籤 BM25 2/20、8/20，pHash 0/20、0/20。之後真的用手機拍的配對放到 `data/pairs/<名稱>/`，跑法一樣。

**資料洩漏說明。** 語意任務的正確答案來自 COCO 類別，所以標籤詞彙裡有 COCO 的 80 個類別名稱，會讓標籤這條線占便宜。`_nococo` 那幾列拿掉了只出現在 COCO 的詞，並用較小的詞彙重新幫圖庫貼標籤（971 → 955 個詞）。80 個 COCO 類別名稱裡只拿掉了 16 個，其餘 64 個在 Open Images 或 Places365 裡有一模一樣的詞，所以都還在。這個消融實驗只拿掉了一小部分優勢，它顯示的小差距（標籤 nDCG@10 0.6610 → 0.6603，融合 0.6840 → 0.6837）只是洩漏程度的下限，不能當成洩漏的大小。

### 困難查詢

`scripts/diagnose.py` 取融合（語意預設）下封頂 AP 最低的 50 個語意查詢，和全部 1,000 個比較（`results/diagnosis/trait_comparison.csv`，一列一個特徵，來自 `query_traits.csv`）。最難的 50 個對全體（中位數；最後一列是比例，即每個查詢 0/1 旗標的平均）：

| 特徵 | 最難的 50 個 | 全部 1,000 個 |
|---|---|---|
| 最小的相關物件（框面積／圖面積） | 0.005 | 0.019 |
| 相關圖庫圖片數 R | 526.5 | 1,711.5 |
| 查詢含的類別數 | 3.5 | 3 |
| 前 15 個 CLIP 標籤命中某個 COCO 類別的比例（平均） | 0.66 | 0.889 |

所以困難查詢多半含有很小的物件、相關圖片少、類別多，而且比較少被標籤說中。要分辨問題在類別還是在照片，用了 **probe 查詢**：對最差的 5 個類別（cat、cow、boat、bird、broccoli），各從 Wikimedia Commons 取 10 張乾淨的單一物件照片，用融合搜尋（不加入圖庫）。Probe 的平均封頂 AP，對照只含該類別的 COCO 查詢（各 6 到 9 個；`probes.csv`、`categories.csv`）：

| 類別 | Probe 照片 | COCO 查詢 |
|---|---|---|
| cat | 0.971 | 0.543 |
| cow | 0.915 | 0.614 |
| bird | 0.975 | 0.653 |
| broccoli | 0.882 | 0.785 |
| boat | 0.517 | 0.619 |

四個類別的乾淨照片分數高很多，這暗示失敗比較出在 COCO 的查詢照片（雜亂、物件小），而不是類別本身。船是例外：即使照片乾淨還是難。這只是趨勢，不是證明：每個類別只有 10 張乾淨照片，對照 6 到 9 個單一類別的 COCO 查詢，而且 Commons 的乾淨照片本來就比 COCO 的分布容易。HTML 報告（`results/diagnosis/report.html`）不進 git，CSV 會保留。

[診斷案例排名](../results/diagnosis/cases_2026-12-13.csv) · [探針照片來源與授權](../results/diagnosis/probe_sources.csv) · [IVF-PQ 重跑數據](../results/ann_tuning/verification_2026-12-13.csv)

## 目錄結構

```
.
├── configs/default.yaml      # 所有參數：模型、K、融合、索引、重排、下載來源
├── data/                     # [不進 git] COCO 子集、Holidays、ROxford／RParis、手機照片
├── cache/                    # [不進 git] embedding、雜湊、標籤、索引
├── src/
│   ├── encoders.py           # CLIP／SigLIP／DINOv2／pHash 的統一介面
│   ├── tagging.py            # 以固定詞表做 CLIP zero-shot 標籤
│   ├── sparse/               # inverted index + BM25（重用 HW1/HW2）
│   ├── index.py              # FAISS Flat／IVF-PQ／HNSW、HW2 cluster pruning
│   ├── rerank.py             # RRF、alpha-QE、Rocchio、MMR
│   ├── edits.py              # 產生相似任務的合成編輯 query
│   ├── data.py               # COCO 子集、Holidays、框選查詢、manifest
│   ├── rescore.py            # 用存好的 run 重算封頂 AP／P@10（05 --rescore）、summary 工具
│   ├── ann_tuning.py         # IVF-PQ 參數掃描（scripts/tune_ivfpq.py）
│   ├── diagnose.py           # 查詢特徵、逐類別分數、probe 計分
│   ├── commons.py            # 診斷 probe 照片用的 Wikimedia Commons 客戶端
│   ├── download.py           # 會先檢查並修復 data/ 的接續下載
│   ├── integrity.py          # 資料與快取檢查（scripts/check_data.py）
│   ├── schema.py             # SearchRequest／SearchResult，兩位組員共同定義
│   ├── pipeline.py           # 線上檢索流程，評估與 demo 共用
│   ├── evaluate.py           # 所有查詢集、設定組合、Rocchio 評估協定
│   ├── revisited.py          # ROxford／RParis（revisitop 官方協定）
│   └── demo.py               # demo 邏輯（介面在 app/app.py）
├── scripts/                  # 依編號執行的離線步驟 01–08、check_data.py、tune_ivfpq.py、diagnose.py、search.py、makezip.py
├── run.py                    # 在同一終端機啟停前後端
├── app/                      # Gradio 前端與搜尋 API
├── doc/                      # 專案文件、提案與歷史計畫
├── tests/                    # 單元測試、冒煙測試（假資料）、真實模型測試（-m models）
└── results/
    ├── summary.csv           # 每個查詢集 × 設定的指標、分段延遲、索引大小、recall 損失
    ├── per_query/            # 每組設定下每個 query 的 AP、封頂 AP、P@10，是困難 query 清單的來源
    ├── runs/                 # TREC run 與 qrels
    ├── archive/              # 較早的 summary（2026-11-30 已提交的版本、IVF-PQ 調參前）
    ├── ann_tuning/           # IVF-PQ 參數掃描
    ├── diagnosis/            # 困難查詢特徵、類別、probe
    ├── phone/                # 手機照片的標註表、kappa、qrels
    └── roxford/              # ROxford／RParis 補充實驗結果
```

### 工程規範

- 所有參數（模型、K、融合與回饋權重、索引設定）都寫在 `configs/default.yaml`，不寫死在程式裡。
- 評估腳本和 demo 呼叫同一份 `src/pipeline.py`，確保 demo 呈現的就是評估過的結果。
- `src/schema.py` 固定兩位組員模組之間傳遞的資料格式。
- 延遲分三段記錄，搜尋一律在 CPU 上量。

## Demo

**Windows x64 離線展示包**　將 `IR-Demo-Windows.zip` 完整解壓縮到可寫入的短路徑，例如 `C:\Demo`，雙擊 `Start Demo.cmd`。瀏覽器會自動開啟，連接埠由程式選定。若未開啟，請使用終端機顯示的 Demo address。保留終端機視窗，按 Ctrl+C 結束。包內含 Python、CPU 模型、索引與照片。壓縮檔與解壓後的檔案合計建議預留 30 GB，使用 USB 時請選 exFAT 或 NTFS。

**在同一個終端機啟停前後端。** 在專案根目錄執行 `python run.py`。啟動器會產生暫時的連線密鑰，先啟動搜尋 API 子程序（7861），確認後端回應後再啟動 Gradio 前端子程序。用瀏覽器開啟 http://127.0.0.1:7860，在原終端機按 Ctrl+C 就會關閉兩個子程序。可加 `--offline` 使用本機模型權重、`--no-warmup` 關閉預熱，或加 `--port 8080 --backend-port 8081` 更換連接埠。需要單獨重啟前端時，可使用下方雙終端機模式。

### 啟動與常駐後端

原本的 `python app/app.py` 仍可單獨使用。啟動時會平行準備圖庫路徑快取與預設語意模型。路徑快取存放於 `cache/demo/locations-v1.json`，圖庫清單內容改變時自動重建。預熱只對預設模型執行一次推論，可加 `--no-warmup` 關閉。使用者向量每 64 張一批還原。近似向量索引、Tagger 和 BM25 索引在首次使用時載入，並補入先前新增的照片。只有標籤索引時，新增或還原照片也需要載入倒排表檢查 ID。第一次選用新配置時可能需要多等一下。

若要離線載入權重，先在專案根目錄執行 `python -m app.backend --check-weights`。程式會用本機 Hugging Face 快取逐一測試 CLIP、SigLIP、DINOv2，每個模型各做一次推論。缺少權重時先連網補齊，通過後可用 `python run.py --offline`。這個選項只控制 Hugging Face 模型存取。

若希望重啟介面時沿用常駐後端，請在同一台主機開兩個終端機，共用專案、設定及圖庫路徑。先用 `python -c "import secrets; print(secrets.token_hex(32))"` 產生一組密鑰。兩個終端機要設定相同的 `IR_BACKEND_TOKEN`（Bash 用 `export IR_BACKEND_TOKEN='…'`，PowerShell 用 `$env:IR_BACKEND_TOKEN='…'`），不要提交密鑰。

1. 第一個終端機執行 `python -m app.backend --offline`，需要連網載入模型時省略 `--offline`。後端只監聽 127.0.0.1:7861。
2. 第二個終端機執行 `python app/app.py --backend-port 7861`。修改介面後只要重啟這個程序，模型、索引與圖庫會保留在後端。
3. 變更設定或替換基礎索引後，請重啟兩個程序。同一份可寫入的圖庫只開一個後端。對外開放介面時，仍要使用前述 Gradio 登入保護。

### 介面

Demo 有兩個分頁，簡報時用**比較（Compare）**：

- 選幾組設定（寫法和評估相同：`representation[@index][+reranker]`），同一張照片每組設定顯示一列結果，並附搜尋時間。
- **Compare (both tasks)** 一次搜尋語意和相似兩組設定；用 **Show** 切換顯示哪一組，不必重新搜尋。
- **預設組合**一鍵選好常用的比較：各種表示、融合與重排、各種索引、相似搜尋、相似搜尋的重排。列在設定檔的 `demo.compare`。
- **有重排的列**（alpha-QE、MMR、Rocchio）上面一排是重排前的結果，下面一排是重排後，每張照片從舊名次連一條線到新名次：綠色上升、紅色下降、灰色不變、橘色是新進前 k 名（標籤寫出原本的名次）。該列也會統計移動的張數、重排前後的相關張數，MMR 另外列出結果彼此相似度的變化。Rocchio 需要相關回饋：照片有已知答案時，會和評估一樣用答案判斷前 10 名當作回饋，並顯示重新搜尋後的排名（評估則固定已判斷的前 10 名）；沒有答案時，該列會提示需要回饋。重排範例中，語意查詢 243204 用融合是 3/10 相關，alpha-QE 5/10，Rocchio 6/10；Holidays 查詢 500119100 用 dinov2 時目標在 #8，alpha-QE #10，MMR #6，Rocchio #2（它的回饋直接標出了目標）。搜尋分頁開啟重排或 Rocchio 回饋時也會顯示同樣的圖。
- **範例**載入已知答案的照片並立刻比較，依要展示的功能分組（`demo.examples`，每組有 `feature`、`note` 和 `examples`）：*語意 vs 相似*（重拍的地標、熱鬧的街景）、*裁切*（街景中的狗，完整與裁切後）、*重排*（alpha-QE、MMR、Rocchio，語意與相似各一題）、*編輯*（圖庫照片旋轉、裁切、模糊：神經網路模型 vs pHash）。語意搜尋的每列會標出 ✓／✗ 並計算相關張數；相似搜尋會用 ★ 標出目標並列出它的名次。最好的一列標 🏆。
- **編輯按鈕**把評估用的裁切、旋轉、調色、JPEG、模糊套用到目前的照片。照片來自圖庫時，原圖就是目標。自己的照片可以按 **Add this photo as the target** 先加入圖庫，再上傳同一場景的另一張照片。
- **Add photos to the gallery** 可以一次加入多張照片：馬上搜得到、重新啟動也會保留，但不會進入評估。剛加入的照片會成為下一張上傳照片的目標（★）。
  Demo 在背景還原使用者圖庫，搜尋和新增照片會等待還原完成。每張 JPEG 的特徵快取存放在 `data/user/vectors/`。升級後首次啟動會補建缺少的快取，圖片、前處理或使用中的模型設定變更時會重新編碼。Flat 索引在首次搜尋或加入向量時載入。

**搜尋（Search）**分頁一次看一組設定：

- 上傳照片，可以先框選裁切，並在**語意**和**相似**搜尋之間切換。
- 選擇**表示**、**索引**（flat 或已建好的近似索引）和**重排**（alpha-QE、MMR）。
- 結果以縮圖網格呈現。語意搜尋的結果會標出和查詢共有的標籤；下方顯示 embedding／搜尋／重排三段的耗時。
- **Rocchio 回饋：** 勾選相關或不相關的結果，重新查詢。
- **把這張照片加入圖庫**（照片配對的 demo）：加入後馬上搜得到，重新啟動也會保留，但不會進入評估。
- **困難查詢**面板列出封頂 AP（AP@100 封頂；舊的逐 query CSV 沒有這欄時用 AP）最低的評估查詢；載入後，結果會依評估的相關性標上 ✓／✗，方便分析失敗原因。
- **🌓 Light / dark** 按鈕切換淺色／深色主題（瀏覽器會記住；還沒選過時跟作業系統設定）。

## 時程

- [x] 第一週：下載 COCO；CLIP 和 DINOv2 embedding、pHash、FAISS Flat；兩個任務都能用腳本查詢
- [x] 第二週：CLIP 標籤建成倒排索引、BM25、RRF 融合；合成編輯查詢；網頁 demo
- [x] 第三週（程式）：Rocchio、alpha-QE、MMR；cluster pruning、IVF-PQ、HNSW；SigLIP；所有查詢集的評估；標註腳本
- [ ] 第三週（資料）：拍攝並標註手機照片
- [x] 第四週（評估）：4 萬張圖庫的完整實驗與 ROxford／RParis 補充實驗
- [x] 第四週（分析）：IVF-PQ 調參與困難查詢的錯誤分析
- [x] 第四週（收尾）：報告與 demo

## 專案文件

- [期末報告](../report.md)與[實驗設計及重跑方式](experiment-design.md)
- [期末簡報](../IR_Final_Presentation.pptx)
- [課程提案](proposal.md)、[提案 PDF](team27_proposal.pdf)與[報告架構草稿](report-outline.md)
- 歷史開發文件：[實作計畫](superpowers/plans/)與[設計規格](superpowers/specs/)

## 團隊

| 組員 | 負責項目 |
|---|---|
| 陳長壻 | 語意搜尋：CLIP 標籤、標籤的 inverted index 與 BM25、RRF 融合、Rocchio 與 alpha-QE、MMR；語意任務的評估 |
| 鄧存正 | 相似影像搜尋：DINOv2 與 pHash、合成編輯；FAISS 與 cluster pruning；網頁 demo；相似任務與效率的評估 |

共同負責：資料前處理、`src/pipeline.py` 與 `src/schema.py`、手機照片的人工評分、期末報告。

## 致謝

- [ImgSearch](https://github.com/seamile/ImgSearch)：本專題的參考專案，證明了 CLIP embedding 加最近鄰搜尋可以在單機上運作。
- [OpenCLIP](https://github.com/mlfoundations/open_clip)、[DINOv2](https://github.com/facebookresearch/dinov2)、[FAISS](https://github.com/facebookresearch/faiss)、[ImageHash](https://github.com/JohannesBuchner/imagehash)。
- 排序、inexact top-k 與評估方法參考 Manning、Raghavan、Schütze 的 *Introduction to Information Retrieval*。

## 授權

尚未決定。各資料集沿用其原本的授權（見上方資料集表），本 repo 不重新散佈任何圖片。
