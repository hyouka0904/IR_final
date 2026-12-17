# 零樣本以圖搜圖｜實驗設計

本文件以[課程提案](proposal.md)為範圍，整理已完成的評估指標、IVF-PQ 調校和失敗分析。手機照片評估仍待收集與標註。現有 4 萬規模結果見 [summary.csv](../results/summary.csv)，外部基準見 [ROxford／RParis 結果](../results/roxford/summary.csv)。

## 先做什麼

1. **A–E 已填入正式結果。** 原始資料可從 `results/summary.csv` 和 `results/roxford/summary.csv` 匯入試算表，分隔符號為逗號。
2. **只有缺資料或需要重現時才重跑。** 下方指令從 repo 根目錄執行。評估會更新 `summary.csv` 中相同 `task + config` 的列，其他列保留。跑不同規模前先備份 results，並分開保存，不要混用兩個規模的數字。
3. **F–G 已完成新版評分、調校與探針統計。** 手機評估仍缺照片與雙人標註。

## 重跑前準備

在已裝好專案依賴的環境檢查資料。已有符合本次資料規模的圖庫、向量、標籤和索引時，直接執行各實驗的評估指令。

```bash
python scripts/01_download.py --check-only
python scripts/check_data.py
```

在新環境或缺快取時，按順序準備以下項目。完整圖庫下載與嵌入耗時，先確認你需要重跑的資料集。

```bash
python scripts/01_download.py
python scripts/02_embed.py --models clip siglip dinov2 phash
python scripts/03_tag.py
python scripts/04_build_index.py --index flat cluster ivfpq hnsw
python scripts/check_data.py
```

## 1. 資料與共同設定

| 查詢集 | 查詢與相關性 |
|---|---|
| 語意 | 1,000 張 COCO val2017 圖片。相關分數為圖庫圖片涵蓋查詢類別的比例，二元評分以 0.5 為門檻。 |
| 相似 | 1,000 筆以圖庫原圖產生的合成編輯查詢，原圖是正解。按裁切、旋轉、調色、JPEG 壓縮、模糊分組。 |
| 框選 | 同一批多類別照片分別以目標物件裁切與完整圖查詢，兩者都依該目標類別判定相關性。 |
| Holidays | 依資料集的同場景群組判定相關性，排除查詢圖自身。 |
| ROxford／RParis | 使用各自圖庫及官方協定，分別報告 Easy、Medium、Hard mAP。 |

共用圖庫以 40,000 張 COCO train2017 圖片為主，設定允許合併 1,491 張 Holidays 圖片。比較時固定實際圖庫清單、查詢 ID、相關性判定、隨機種子與模型版本。報告記錄實際圖庫張數、查詢數、跳過數與執行環境。排名深度為 100，畫面展示前 10 筆。

## 2. 排名品質與方法比較

| 問題 | 對照 | 指標 |
|---|---|---|
| 哪種表示適合哪個任務？ | 在語意和相似查詢上，比較 CLIP、SigLIP、DINOv2 和 pHash 的精確搜尋。 | 語意用 nDCG@10、mAP，補 capped mAP@100 和 P@10。相似用 Recall@1／10、MRR。 |
| 標籤與重排是否有幫助？ | 比較 CLIP 向量、標籤 BM25、兩者的 RRF 融合；在同一基線上分別加入 alpha-QE、Rocchio、MMR。Rocchio 結果標明採模擬回饋。 | 報告排序指標與各階段延遲。保留移除 COCO 專屬詞的消融，說明跨詞表重疊仍存在。 |
| 哪些影像變換最容易造成失敗？ | DINOv2 對 pHash，各編輯類型分開比較。同場景能力另看 Holidays。 | Recall@1／10、MRR，附各編輯類型的查詢數。 |
| 框選能否改善意圖消歧？ | 相同查詢及目標物件，比較框選和完整圖，以及加 MMR 前後。 | nDCG@10、capped mAP@100、P@10。 |

保留原 mAP。新增的 `ap@100_capped` 將前 100 名中每個相關名次的 Precision@i 加總，再除以 min(R, 100)，R 是全圖庫相關圖數。R 為 0 的查詢跳過並記錄，平均得到 `map@100_capped`。評估深度須至少 100。P@10 為前十筆中的相關比例。新增指標適用語意、框選、完整圖與有人工標註的手機照片查詢；有保存排名和相關性檔時從原資料補算，缺少時記錄缺口。

## 3. 索引比較與 IVF-PQ 調校

- **共同基準。** 對同一模型和查詢比較 Flat、cluster pruning、IVF-PQ、HNSW。用 Flat 的前 10 筆計算近似索引的 `recall_loss@10`，同時列出任務排名品質。以同一台機器、單 CPU 執行緒測量搜尋延遲，分開報告嵌入、搜尋和重排。
- **參數掃描。** CLIP 和 SigLIP 使用語意查詢，DINOv2 使用合成編輯查詢。每組重用查詢向量，掃描 `m ∈ {32, 64}`、`nprobe ∈ {8, 16, 32, 64, 128}`，固定 `nbits=8`、`nlist≈√N`。記錄前十名漏找比例、搜尋中位數與 p95、索引大小和建置時間。保留調校前的 `m=32, nprobe=8` 作為比較。
- **選擇設定。** 各模型優先考慮漏找比例 ≤ 10%、搜尋中位數低於 Flat 的未重排設定，取其中最快者。若沒有符合條件的設定，測試保留完整向量的精確重排（`k_factor ∈ {2, 4, 8}`），同時呈現空間與速度代價。若仍無法達到 10% 漏找門檻，記錄最低漏找比例及實測速度。保留調校前結果，只重跑受新索引影響的 IVF-PQ 評估列。用於選參的查詢結果標明為同一批資料上的調校結果。

## 4. 失敗分析與人工評估

1. 以語意搜尋預設的 RRF 融合排名，取 capped AP 最低的 50 題，與全部 1,000 題比較。整理物件框面積比例、物件與類別數、相關圖數、類別頻率、灰階，以及 CLIP 前 15 個標籤是否命中查詢類別。對照 CLIP、SigLIP 和 DINOv2 的逐題分數。
2. 按類別彙整 capped AP、nDCG@10 與樣本數，分別列單類別題與所有含該類別的題目。從有至少 5 筆單類別查詢的低分群選 5 類，每類挑約 10 張單物件照片作為探針。保留圖片來源與授權，固定圖庫，只新增查詢。探針分數較高可支持畫面條件影響搜尋的解釋，因來源和構圖也可能不同，僅作探索性證據。
3. 選 2–3 組案例列出查詢、前十結果和相關性標記，對照物件過小、背景雜亂或標籤偏移等觀察。若進行提案中的手機照片評分，收集約 100 題，各系統前十結果合併去重，由兩位標註者獨立給 0／1／2 分，報告 nDCG@10 與 Cohen’s kappa。

## 5. 報告產出

準備任務品質表、消融與編輯類型比較表、索引速度與容量表、IVF-PQ 調校前後對照，以及失敗案例圖。每張表註明資料集、樣本數及結果版本。調校掃描、逐題特徵、類別表及探針結果以 CSV 保存；含縮圖的診斷 HTML 作為整理案例的依據。數字以實際執行輸出為準。

A–G 的正式結果以 PR #3 交付的實驗版本為準。早期基準保留在 `results/archive/`。共用圖庫有 41,491 張圖片（40,000 張 COCO 與 1,491 張 Holidays），種子為 27，評估深度為 100。搜尋延遲以單 FAISS 執行緒量測。

## A. 四種表示的搜尋品質

```bash
python scripts/05_evaluate.py --tasks semantic similar --configs clip siglip dinov2 phash
```

**填表。** 以 `config` 為列。從 `task=semantic` 抄 `ndcg@10`、`map`，從 `task=similar` 抄 `recall@1`、`recall@10`、`mrr`。表註加上各任務的 `n_queries`、`n_skipped`。

| 表示 | 語意 nDCG@10 | 語意 mAP | 語意封頂 mAP@100 | 語意 P@10 | 相似 Recall@1 | 相似 Recall@10 | 相似 MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CLIP | 0.6786 | 0.0365 | 0.5878 | 0.7501 | 0.9950 | 0.9990 | 0.9968 |
| SigLIP | 0.7193 | 0.0402 | 0.6397 | 0.7983 | 0.9900 | 0.9980 | 0.9931 |
| DINOv2 | 0.6910 | 0.0388 | 0.6289 | 0.7681 | 0.9930 | 0.9990 | 0.9951 |
| pHash | 0.1396 | 0.0005 | 0.0623 | 0.1440 | 0.6070 | 0.6210 | 0.6118 |

**作圖與觀察。** 分成兩張長條圖，X 軸是模型，Y 軸分別是 nDCG@10 與 Recall@1。各自找最高模型，再看兩任務的名次是否互換。語意 mAP 受前 100 名截斷和相關圖數影響，解讀排名前段時搭配 nDCG@10。

語意與合成相似查詢各 1,000 題，皆跳過 0 題。SigLIP 的語意 nDCG@10 最高，CLIP 的相似 Recall@1 最高。

2026-12-09 在 `f417954` 以 Python 3.11.18、PyTorch 2.11.0+cu128、FAISS 1.16.0 與 GTX 1660 Ti 重跑 CLIP。兩項任務各 1,000 題，表列品質指標均與正式結果一致至小數點後四位。重跑的搜尋中位數為語意 4.65 ms、相似 4.61 ms。原始輸出位於本機 `results/runs/reproduction-f417954-JvZ0GK/`。

## B. 標籤、融合與重排

```bash
python scripts/05_evaluate.py --tasks semantic --configs clip tags fusion fusion+aqe fusion+rocchio fusion+mmr tags_nococo fusion_nococo
```

**填表。** 篩 `task=semantic`。每個 `config` 一列，欄位填 `ndcg@10`、`map`、`coverage@10`、`embed_ms`、`search_ms`、`rerank_ms`。算「相對基線的 nDCG 差值」時，融合減 CLIP 或 BM25，重排則減 `fusion`。

**作圖與觀察。** 用橫向長條圖畫各設定的 nDCG@10，另列重排時間。找出最高分的設定，寫出它相對基線的分數變化與額外時間。比較 `tags` 和 `tags_nococo` 時，記得其他詞表仍含部分 COCO 類別名稱。

| 設定 | nDCG@10 | mAP | 封頂 mAP@100 | P@10 | Coverage@10 | 嵌入 ms | 搜尋 ms | 重排 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clip` | 0.6786 | 0.0365 | 0.5878 | 0.7501 | 0.9200 | 13.1492 | 5.8013 | 0.0011 |
| `tags` | 0.6609 | 0.0373 | 0.5985 | 0.7264 | 0.9000 | 20.0562 | 13.4856 | 0.0009 |
| `fusion` | 0.6841 | 0.0379 | 0.6048 | 0.7605 | 0.9131 | 25.1030 | 19.7847 | 0.0010 |
| `fusion+aqe` | 0.6820 | 0.0387 | 0.6163 | 0.7573 | 0.9019 | 28.8711 | 19.5796 | 19.1245 |
| `fusion+rocchio` | 0.6841 | 0.0394 | 0.6255 | 0.7605 | 0.9131 | 58.0699 | 39.3259 | 30.0877 |
| `fusion+mmr` | 0.6829 | 0.0378 | 0.6033 | 0.7582 | 0.9122 | 20.0359 | 19.5237 | 0.9071 |
| `tags_nococo` | 0.6605 | 0.0372 | 0.5980 | 0.7267 | 0.8981 | 20.1549 | 14.0815 | 0.0011 |
| `fusion_nococo` | 0.6836 | 0.0379 | 0.6048 | 0.7605 | 0.9131 | 19.1811 | 20.1613 | 0.0010 |

各設定 1,000 題，跳過 0 題。融合比 CLIP 提升 0.0054、比 BM25 提升 0.0227 nDCG@10。Rocchio 使用模擬回饋，mAP 從 0.0379 升到 0.0394，nDCG@10 同為 0.6840，搜尋與重排時間都增加。

## C. 編輯強健性與框選意圖

```bash
python scripts/05_evaluate.py --tasks similar --configs dinov2 phash
python scripts/05_evaluate.py --tasks box box_full --configs clip fusion clip+mmr fusion+mmr
```

**填表與作圖。**

- 編輯表篩 `task=similar`，以 crop、rotation、color、jpeg、blur 為列，分別從 DINOv2、pHash 抄 `recall@1_<類型>`、`recall@10_<類型>`。用分組長條圖畫各類型的 Recall@1。找出差距最大的一類，再看 Recall@10 是否縮小差距。若縮小，代表原圖較常進候選，但排不到第一。
- 框選表按 `config` 將 `box` 與 `box_full` 配成一列，填兩個 nDCG@10 和「框選減完整圖」的差。作圖時 X 軸為設定、兩根柱代表有無框選。先核對兩組 `n_queries`，再比較框選的影響，以及 MMR 是否改變這個差距。

| 編輯 | 題數 | DINOv2 Recall@1 | DINOv2 Recall@10 | pHash Recall@1 | pHash Recall@10 |
| --- | --- | --- | --- | --- | --- |
| crop | 200 | 0.9800 | 1.0000 | 0.0150 | 0.0300 |
| rotation | 200 | 0.9850 | 0.9950 | 0.0200 | 0.0750 |
| color | 200 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| jpeg | 200 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| blur | 200 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

| 設定 | 框選 nDCG@10 | 完整圖 nDCG@10 | 差值 | 框選封頂 mAP@100 | 完整圖封頂 mAP@100 | 框選 P@10 | 完整圖 P@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `clip` | 0.8131 | 0.7872 | +0.0259 | 0.6707 | 0.6299 | 0.8062 | 0.7799 |
| `fusion` | 0.8351 | 0.7856 | +0.0495 | 0.6995 | 0.6388 | 0.8308 | 0.7820 |
| `clip+mmr` | 0.8125 | 0.7867 | +0.0258 | 0.6694 | 0.6289 | 0.8057 | 0.7794 |
| `fusion+mmr` | 0.8333 | 0.7857 | +0.0476 | 0.6983 | 0.6379 | 0.8289 | 0.7813 |

框選與完整圖共用同一批 646 題，皆跳過 0 題。

## D. 索引速度、空間與品質

```bash
python scripts/05_evaluate.py --tasks semantic --configs clip clip@cluster clip@ivfpq clip@hnsw siglip siglip@cluster siglip@ivfpq siglip@hnsw
python scripts/05_evaluate.py --tasks similar --configs dinov2 dinov2@cluster dinov2@ivfpq dinov2@hnsw
```

**填表。** 每個模型做一小表，四種索引各一列。抄 `index`、`index_mb`、`search_ms`、`recall_loss@10`，再加語意的 `ndcg@10` 或相似的 `recall@10`。若要算搜尋加速倍率，用同模型 Flat 的 `search_ms` 除以該列 `search_ms`。

**作圖與觀察。** 每個模型畫一張散點圖，X 軸為搜尋中位數（ms），Y 軸為 `recall_loss@10`，點標註索引和 MB。左下代表搜尋快且較接近 Flat 的結果。寫出各索引比 Flat 快多少、節省多少 MB、少找回多少 Flat 的前十結果，再看任務品質是否也有下降。兩種 recall 的意義不同，與 Flat 重合率不等於原圖命中率。

**CLIP**

| 索引 | MB | 嵌入 ms | 搜尋 ms | 重排 ms | 前十漏找比例 | ndcg@10 | 搜尋倍率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flat | 81.3538 | 13.1492 | 5.8013 | 0.0011 | 0.0000 | 0.6786 | 1.00 |
| cluster | 81.6745 | 11.2471 | 1.3676 | 0.0006 | 0.2040 | 0.6727 | 4.24 |
| hnsw | 92.1243 | 11.4651 | 0.5826 | 0.0006 | 0.0003 | 0.6787 | 9.96 |
| ivfpq | 83.8369 | 14.7132 | 0.3945 | 0.0007 | 0.0419 | 0.6791 | 14.71 |

**SigLIP**

| 索引 | MB | 嵌入 ms | 搜尋 ms | 重排 ms | 前十漏找比例 | ndcg@10 | 搜尋倍率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flat | 121.8724 | 16.8325 | 8.9549 | 0.0012 | 0.0000 | 0.7193 | 1.00 |
| cluster | 122.1930 | 13.6897 | 1.8687 | 0.0008 | 0.1598 | 0.7159 | 4.79 |
| hnsw | 132.6429 | 14.6660 | 0.6785 | 0.0006 | 0.0008 | 0.7195 | 13.20 |
| ivfpq | 124.8047 | 15.8992 | 0.4661 | 0.0007 | 0.0342 | 0.7206 | 19.21 |

**DINOv2**

| 索引 | MB | 嵌入 ms | 搜尋 ms | 重排 ms | 前十漏找比例 | recall@10 | 搜尋倍率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flat | 61.0946 | 14.5104 | 4.4086 | 0.0010 | 0.0000 | 0.9990 | 1.00 |
| cluster | 61.4152 | 13.3715 | 0.9953 | 0.0005 | 0.1312 | 0.9730 | 4.43 |
| hnsw | 71.8650 | 12.6617 | 0.5497 | 0.0007 | 0.0005 | 0.9990 | 8.02 |
| ivfpq | 63.3530 | 14.6758 | 0.3799 | 0.0007 | 0.0233 | 0.9980 | 11.60 |

各設定使用 1,000 題，無跳過。調校後的 IVF-PQ 包含精確重排，歷史壓縮設定請見 F。

## E. 同場景與外部基準

```bash
python scripts/05_evaluate.py --tasks holidays --configs clip siglip dinov2 phash
python scripts/01_download.py --with-roxford
python scripts/08_roxford.py --models clip siglip dinov2 phash
```

**填表。** Holidays 用主 summary 中 `task=holidays` 的 `map`、`recall@1`、`recall@10`、`mrr`。外部基準改用 `results/roxford/summary.csv`，按 `dataset + model` 抄 `E_mAP`、`M_mAP`、`H_mAP`，這份 CSV 已是百分數（如 43.69 就是 43.69%）。

**作圖與觀察。** ROxford、RParis 各一張分組長條圖，X 軸為模型、各組為 Easy／Medium／Hard。比較同一模型從 Easy 到 Hard 的降幅，再看兩個資料集的最佳模型是否一致。Holidays 使用不同相關性協定，結果另列表。

**Holidays（500 題，跳過 0 題）**

| 表示 | mAP | Recall@1 | Recall@10 | MRR |
| --- | --- | --- | --- | --- |
| CLIP | 0.8800 | 0.8880 | 0.9640 | 0.9143 |
| SigLIP | 0.8975 | 0.9000 | 0.9640 | 0.9257 |
| DINOv2 | 0.8697 | 0.8720 | 0.9500 | 0.8998 |
| pHash | 0.0430 | 0.0460 | 0.0700 | 0.0558 |

**外部基準 mAP（%，各 70 題）**

| 資料集 | 表示 | Easy | Medium | Hard |
| --- | ---: | ---: | ---: | ---: |
| roxford5k | CLIP | 43.69 | 29.34 | 7.21 |
| roxford5k | SigLIP | 51.94 | 34.83 | 8.05 |
| roxford5k | DINOv2 | 71.43 | 56.79 | 34.66 |
| roxford5k | pHash | 1.94 | 2.39 | 0.78 |
| rparis6k | CLIP | 81.11 | 68.03 | 45.66 |
| rparis6k | SigLIP | 81.26 | 67.67 | 45.58 |
| rparis6k | DINOv2 | 91.20 | 81.70 | 64.66 |
| rparis6k | pHash | 3.29 | 4.90 | 2.51 |

SigLIP 的 Holidays mAP 最高（0.8975）。DINOv2 在兩個外部基準的三種難度都最高，Hard mAP 分別為 34.66% 與 64.66%。

## F. 新指標與 IVF-PQ 調校

新版評分使用 `python scripts/05_evaluate.py --rescore`。正式封頂 mAP@100 與 P@10 已寫入 [summary.csv](../results/summary.csv)。

**填表。** 用隊友交付的 `results/ann_tuning/ivfpq_sweep.csv` 逐模型找出最終選定設定。每模型列「原始 IVF-PQ／新 IVF-PQ／同批 Flat」，填 `m`、`nprobe`、是否 refine、前十漏找比例、搜尋中位數與 p95、索引 MB、建置時間。p95 和建置時間從掃描取值，缺值留空。原始與新設定優先用同批掃描數字；報告另外引用舊版正式結果時標清版本。新索引需要重現時，先確認已套用選定參數，再跑：

```bash
python scripts/04_build_index.py --index ivfpq
python scripts/05_evaluate.py --tasks semantic --configs clip@ivfpq siglip@ivfpq
python scripts/05_evaluate.py --tasks similar --configs dinov2@ivfpq
```

| 表示 | 設定 | m | nprobe | 重排倍率 | 前十漏找比例 | 中位數 ms | p95 ms | MB | 建置秒數 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CLIP | Flat | — | — | — | 0.0000 | 4.9920 | 5.6711 | 81.3538 | — |
| CLIP | 原始 IVF-PQ | 32 | 8 | — | 0.4751 | 0.0732 | 0.0932 | 2.7997 | 14.4398 |
| CLIP | 精確重排 IVF-PQ | 32 | 8 | 2 | 0.0419 | 0.1329 | 0.1688 | 83.8369 | 13.6223 |
| SigLIP | Flat | — | — | — | 0.0000 | 7.6054 | 8.4115 | 121.8724 | — |
| SigLIP | 原始 IVF-PQ | 32 | 8 | — | 0.5223 | 0.0849 | 0.1048 | 3.2489 | 14.4316 |
| SigLIP | 精確重排 IVF-PQ | 32 | 8 | 2 | 0.0342 | 0.1575 | 0.2023 | 124.8047 | 14.4128 |
| DINOv2 | Flat | — | — | — | 0.0000 | 3.3739 | 3.9462 | 61.0946 | — |
| DINOv2 | 原始 IVF-PQ | 32 | 8 | — | 0.3926 | 0.0743 | 0.0866 | 2.5751 | 13.4156 |
| DINOv2 | 精確重排 IVF-PQ | 32 | 8 | 2 | 0.0233 | 0.1231 | 0.1517 | 63.3530 | 13.4746 |

三個模型採用的精確重排設定都通過 10% 漏找門檻，需存完整向量。[調參圖](../results/figures/ivfpq-tradeoff.svg)

## G. 失敗案例與手機照片

診斷流程為 `python scripts/diagnose.py traits`、`probes`、`report`。正式結果位於 [results/diagnosis](../results/diagnosis/)。

**填表與作圖。** 用 `qid` 對上圖片和逐題分數。第一張表每列一項特徵，比較最差 50 題與全體的中位數或比例，兩組都填樣本數。第二張表每類一列，填原始 COCO 查詢和探針各自的樣本數、平均 capped AP、nDCG@10。案例圖選 2–3 題，放查詢圖、前十結果、相關性標記和一句觀察。若單物件探針分數較高，寫成對構圖或物件大小可能有影響的證據。

| 特徵 | 最差 50 題 | 全部 1,000 題 |
| --- | --- | --- |
| 最小類別物件面積比例（中位數） | 0.48% | 1.91% |
| 相關圖數（中位數） | 526.5 | 1711.5 |
| 類別數（中位數） | 3.5 | 3.0 |
| 物件數（中位數） | 6.5 | 5.0 |
| 最常見查詢類別的圖庫頻率（中位數） | 10.32% | 52.38% |
| 灰階查詢比例 | 2.00% | 3.10% |
| 前 15 個標籤至少命中一個類別 | 66.00% | 88.90% |

| 類別 | COCO 題數 | COCO 封頂 AP | COCO nDCG@10 | 探針題數 | 探針封頂 AP | 探針 nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| cat | 7 | 0.5434 | 0.7326 | 10 | 0.9712 | 0.9931 |
| cow | 8 | 0.6138 | 0.7024 | 10 | 0.9150 | 0.9915 |
| bird | 9 | 0.6527 | 0.8226 | 10 | 0.9749 | 1.0000 |
| broccoli | 6 | 0.7853 | 0.8491 | 10 | 0.8820 | 1.0000 |
| boat | 8 | 0.6190 | 0.8738 | 10 | 0.5166 | 0.7662 |

**若要做手機評分。** 將圖片放入 `data/phone/` 後執行第一行，由兩位評分者完成 `results/phone/judgments.csv` 再執行其餘三行。從 `results/phone/kappa.json` 取評分一致性，從主 summary 中 `task=phone` 取各方法的 nDCG@10。

```bash
python scripts/07_judging.py pool
python scripts/07_judging.py kappa
python scripts/07_judging.py qrels
python scripts/05_evaluate.py --tasks phone
```
