# 專案交接

## 目前狀態

41,491 張圖庫的正式評估已完成，結果見[期末報告](report.md)。目前要確認講台電腦能放映簡報、離線展示兩種搜尋，另有手機照片評估待完成。

## 展示前要確認的事項

- **簡報**　只維護 [IR_Final_Presentation.pptx](IR_Final_Presentation.pptx)，直接覆寫，不另存版本。29 頁已渲染，`python -m zipfile -t IR_Final_Presentation.pptx` 通過。尚未在 PowerPoint 實機放映。若第 4 頁仍是三欄文字，請核對開啟的檔案，正式版應有離線與線上流程圖。
- **離線包**　保留本機的 `IR-Demo-Windows.zip`（13.66 GB）。Git 不包含此檔，換機要另外複製。請依[離線展示說明](doc/README.zh-TW.md#demo)使用啟動器顯示的網址，不要假定連接埠是 7860。
- **已驗證範圍**　在離線設定下執行 `Start Demo.cmd`，透過 Gradio API 測試語意搜尋（Fusion、SigLIP、CLIP）和相似搜尋（DINOv2），各回傳 10 張，40 次圖片請求均成功。沙箱曾阻擋本機通訊，若遇到通訊端權限錯誤，先確認環境允許前後端透過 localhost 連線。
- **仍待驗證**　在講台電腦實體斷網後啟動，從瀏覽器上傳照片，分別執行兩種搜尋，確認結果圖片可見。上述 API 測試未涵蓋此情境。

## 手機照片評估

仍需收集實拍照片，交由兩人獨立標註並計算評分一致性。已有的 30 組合成配對只測試影像編輯，不能代替實拍評估。流程見[實驗設計](doc/experiment-design.md)。
