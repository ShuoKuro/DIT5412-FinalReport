# DIT5412-FinalReport

本地 PhiUSIIL Phishing URL Dataset 分析流程：第一步完成全量審核、特徵分類與固定切分；第二步完成 EDA 與防洩漏 K-means 風險剖析。流程不會連網抓取網頁或下載資料集。

## 執行

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_audit.py
```

程式會在目前目錄及 `data/` 自動尋找唯一的 `.csv`／`.zip`。若有多個候選檔，會停止並要求明確指定，避免誤用資料：

```bash
python run_audit.py --data-path data/PhiUSIIL_Phishing_URL_Dataset.zip
```

預設為 `RANDOM_SEED = 42`、去重後分層抽取 30,000 筆，再分層切成 80/20 train/test。ZIP 必須只含一個 CSV。原始 CSV 的零起算列位置會保存為 `_source_row_id`，三份切分索引可用它追溯到原資料。

也可從 Notebook 呼叫：

```python
from phishing_url import run_pipeline

result = run_pipeline(project_root=".", data_path=None)
display(result.audit.columns)
display(result.features.table)
```

## 模組

- `phishing_url/data.py`：本地路徑偵測、CSV/ZIP 讀取與 SHA-256。
- `phishing_url/audit.py`：欄位、標籤、缺失、重複與數值異常審核。
- `phishing_url/features.py`：`full_features` 與 `url_only_features` 分類。
- `phishing_url/split.py`：先去重、分層抽樣、分層切分與索引驗證。
- `phishing_url/pipeline.py`：可重用的流程入口與報表輸出。
- `phishing_url/reporting.py`：終端機摘要輸出。

## 輸出

- `artifacts/audit/`：`audit_summary.json`、`column_audit.csv`、`numeric_anomalies.csv`、`label_distribution.csv`。
- `artifacts/`：`feature_config.json`、`feature_classification.csv`，包含入選、排除原因與人工確認項目。
- `processed/`：`split_indices.csv`、`train.csv`、`test.csv`、`split_metadata.json`。

數值異常規則只作篩檢：名稱推定的 0/1、比例與非負欄位會檢查範圍，另統計負值、無限值及 3 × IQR 極端值；這一步不會自動刪除異常值。後續模型應直接讀取固定切分，並且只在 train 上 fit scaler，再 transform test。

## 第二步：EDA 與 K-means

先確認第一步已產生 `processed/` 與 `artifacts/`，再執行：

```bash
source .venv/bin/activate
python run_stage2.py
```

程式讀取固定 train/test、特徵設定與全量審核摘要。EDA 特徵排行和圖表只使用 train；全量與 modeling sample 的背景統計另列於摘要表。K-means 預設評估 `k = 2…8`，以 Elbow 與 Silhouette 共同建議 k，也可人工指定：

```bash
python run_stage2.py --k 4
```

Notebook 入口：

```python
from phishing_url.stage2_pipeline import run_stage2_pipeline

stage2 = run_stage2_pipeline(project_root=".")
display(stage2.evaluation.metrics)
display(stage2.profiles.risk_rates)
```

第二步輸出：

- `artifacts/eda/`：類別分布、數值摘要、類別效果量、相關矩陣與高共線配對，以及分布圖、分類箱型圖、相關性熱圖。
- `artifacts/kmeans/`：候選 k 指標、Elbow／Silhouette 圖、群集大小、原始與標準化尺度均值、事後 phishing rate、關鍵群集特徵及列級群集指派。

K-means 的無限值處理、train 中位數補值與 StandardScaler 都只在 train 上 fit，test 僅 transform／predict。標籤完全不參與分群擬合，只在指派完成後用於風險剖析。Silhouette 預設以固定種子抽樣最多 5,000 筆估算；建議 k 的規則與所有前處理參數保存於 `kmeans_metadata.json`。

## 第三步：監督式分類

使用同一份固定 train/test，對 `full_features` 與 `url_only_features` 分別擬合 train-only 補值與 StandardScaler，再訓練 Linear Regression、Logistic Regression 與 RBF SVM：

```bash
source .venv/bin/activate
python run_stage3.py
```

Notebook 入口：

```python
from phishing_url.supervised_pipeline import run_supervised_pipeline

stage3 = run_supervised_pipeline(project_root=".", progress=True)
display(stage3.comparison)
display(stage3.linear_diagnostics)
```

輸出位於 `artifacts/models/` 與 `artifacts/evaluation/`：六份列級預測、整合指標、雙特徵集差異、混淆矩陣、ROC 圖、Logistic 標準化係數表／圖，以及 Linear Regression 越界診斷。RBF SVM 預設不進行額外機率校準，ROC-AUC 使用 decision score；訓練耗時與支援向量數量記錄於 `model_training_metadata.json`。FN 為漏報釣魚，FP 為誤殺合法網站，均保留於整合表供成本分析。

## 最終整合交付

在已安裝依賴的虛擬環境中，可用單一命令重建 Notebook、全量執行三階段、匯出 PDF／PPTX 並驗證：

```bash
source .venv/bin/activate
python build_final_delivery.py
```

主要交付物：

- `Phishing_URL_Detection_Final_Report.ipynb`：依序執行三個既有 pipeline，展示真實表格與圖片，並驗證凍結雜湊、指標及 Markdown 英文字數。
- `Final_Report.pdf`：由完整執行後的 Notebook 產生，在每個儲存格的輸出前呈現 Python 程式碼，並保留學術說明、17 個編號表格與圖片。
- `Presentation.pptx`：19 張投影片，涵蓋四種演算法、UCI 資料來源、關鍵發現、雙特徵集取捨、兩階段建議與限制。
- `Speaker_Notes.md`：19 張投影片的簡單英語講稿、18 分鐘 pacing、四人交棒建議與 Q&A 摘要。
- `artifacts/final_delivery/frozen_reference.json`：真實資料與結果的凍結基準。
- `artifacts/final_delivery/execution_report.json`：nbconvert 執行時間、錯誤數與 Markdown 字數。
- `artifacts/final_delivery/validation_report.json`：PDF 頁數與邊界、PPTX 張數與結構、Notebook 零錯誤等驗收結果。

PDF 使用 ReportLab 直接解析已執行 Notebook，不需 LaTeX 或系統級 GUI 函式庫。若需更新凍結基準，應先確認新結果合理，再明確更新 `frozen_reference.json`，避免無意間覆蓋原有證據。

## 標籤語意與 URL-only 邊界校正

本專案保留 UCI 原始 `label`：`1 = Legitimate`、`0 = Phishing`。所有模型與評估使用另行建立的 `is_phishing = 1 - label`，因此正類別 `1` 一律代表 Phishing。分層沿用原始 label 群組以保存凍結切分，模型擬合則只使用 is_phishing。

`url_only_features` 現為 22 欄；`URLTitleMatchScore` 與 `DomainTitleMatchScore` 因需要網頁 `<title>`，明確歸類為網頁內容衍生特徵並排除於 URL-only 之外。最終驗證會逐筆檢查 train/test 的 raw label 與 is_phishing 映射，以及此 22 欄邊界。
