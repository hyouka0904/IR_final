# 專案交接

## 目標與進度

維護可重現的影像檢索實驗、課堂簡報與 Windows 離線展示。41,491 張圖庫的正式評估、IVF-PQ 調校與失敗分析已完成，詳見[期末報告](report.md)與[實驗設計](doc/experiment-design.md)。

- [正式簡報](IR_Final_Presentation.pptx)共 29 頁，第 4 頁是架構圖，第 6–13 頁說明檢索、融合、重排與索引。後續直接更新原檔，避免留下多份版本。
- 保留本機的 `IR-Demo-Windows.zip`（13.66 GB，Git 忽略）。此包使用動態連接埠。`util/pack_demo.py` 另建帶日期的版本，使用 7860。`scripts/makezip.py` 只打包專案。詳見[離線展示說明](doc/README.zh-TW.md#demo)。
- 根目錄維護目前交接，[歷史紀錄](doc/HANDOFF.md)保留過往實驗。提交前完成交接並隨相關變更提交，Git 結果在對話回報。

## 驗證紀錄

- `python -m zipfile -t IR_Final_Presentation.pptx` 通過。先前已渲染 29 頁並核對頁碼與講者備註。
- `Start Demo.cmd` 在離線設定下啟動，首頁 HTTP 200。透過 Gradio API 以同一張照片測試語意搜尋（Fusion、SigLIP、CLIP）和相似搜尋（DINOv2），各回傳 10 張，40 次圖片請求皆成功。未實體斷網。
- 本次以 Python 核對中英文 README 的四筆消融數據與 [summary.csv](results/summary.csv) 一致，並檢查兩種啟動器及 Demo 章節連結，均通過。

## 未完成事項與下一步

1. 在講台電腦用 PowerPoint 排練，實體斷網後重測兩種搜尋。
2. 收集手機照片，安排兩人獨立標註並計算評分一致性。30 組合成配對的結果僅適用於合成編輯。
