# Reproducing and Improving CHI-REV on CICIDS-2017

書報討論（一）Seminar (I) Final Report 程式碼與可追溯實驗紀錄  
國立雲林科技大學 資訊工程系｜黃永升 (`M11517041`)｜指導教授：郭文中

- **原論文**：G. Tripathi, V. K. Singh, V. Sharma, and M. V. Vinodbhai, *"Weighted Feature Selection for Machine Learning Based Accurate Intrusion Detection in Communication Networks,"* IEEE Access, vol. 12, pp. 20973–20982, 2024. (`doi: 10.1109/ACCESS.2024.3362794`)
- **資料集**：CICIDS-2017 (`MachineLearningCVE` CSV files，透過 Kaggle 鏡像 `chethuhn/network-intrusion-dataset` 自動下載，本專案不含原始大型資料檔與任何金鑰)

---

## 檔案與修改說明

因原論文未釋出官方程式碼，本專案所有程式碼皆為依原論文第五節與 Algorithm 1 重新實作並記錄：

| 路徑 | 說明 |
| :--- | :--- |
| `src/run_experiment.py` | 核心程式：CICIDS-2017 資料清理、`CHI-REV` 特徵選擇（已修正 Algorithm 1 第 16 行瑕疵，且嚴格僅於訓練集 fit）、RF/DT 訓練評估、單一改動 `class_weight='balanced'` 與 $\beta=0.50$ 消融實驗 |
| `colab/CHI_REV_Reproduction.ipynb` | Google Colab 複現實驗筆記本（支援 5% 小量測試與 100% 完整 3-seed 複現） |
| `colab/CHI_REV_Progress3_Improve.ipynb` | Google Colab 改善與消融實驗一鍵筆記本（與複現完全相同之 3 seeds 與切分） |
| `requirements.txt` | Python 套件相依設定檔 |
| `logs/results_repro_3seeds.json` | 完整 3-seed（0, 1, 2）複現實驗原始紀錄（含環境規格、各類別召回率與混淆矩陣） |
| `logs/results_improve_only.json` | 完整 3-seed（0, 1, 2）改善與消融實驗原始紀錄 |
| `figures/*.pdf` | 由實驗腳本直接輸出之 PDF 向量圖（累積分數曲線、Baseline 與改善後混淆矩陣） |

---

## 測試環境

- **硬體**：Google Colab 高 RAM CPU (`Intel(R) Xeon(R) CPU @ 2.20GHz`, 8 cores, 50.99 GB RAM)
- **軟體**：Linux 6.6.159, Python 3.13.18, NumPy 2.4.6, Pandas 2.2.3, scikit-learn 1.6.1

---

## 重現步驟

### 方法一：Google Colab 一鍵執行（推薦）

1. 開啟 Google Colab，將執行階段設為 **CPU ＋ 高 RAM**。
2. 上傳 `colab/CHI_REV_Reproduction.ipynb`，點選「全部執行」完成 3-seed（`0, 1, 2`）完整複現。
3. 上傳 `colab/CHI_REV_Progress3_Improve.ipynb`，點選「全部執行」完成改善與消融實驗。

### 方法二：命令列執行

```bash
pip install -r requirements.txt

# 1. 下載 CICIDS-2017（或自行準備 8 個 CSV 至 ./data）
python -c "import kagglehub; print(kagglehub.dataset_download('chethuhn/network-intrusion-dataset'))"

# 2. 完整 3-seed 複現實驗（對應報告 Table III、Table IV）
python src/run_experiment.py --data-dir <DATA_DIR> --out-dir outputs_repro --mode repro --seeds 0 1 2

# 3. 改善與消融實驗（對應報告 Table V，與複現共用相同 3 seeds 與 7:3 切分）
python src/run_experiment.py --data-dir <DATA_DIR> --out-dir outputs_improve --mode improve_only --seeds 0 1 2
```

---

## 主要實驗結果摘要（CICIDS-2017 Multi-class 7 類，3 seeds mean ± std）

| 實驗設定 | Accuracy (%) | Macro-F1 (%) | Web attack R (%) | Botnet R (%) | 訓練時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原論文 RF + CHI-REV (Table 7/8) | 99.89 | 95.23 | — | 57.2 (Fig. 8b) | 928 → 495 (-46.66%) |
| 本複現 RF（篩選前 69 特徵） | 99.87 ± 0.00 | 96.95 ± 0.08 | 97.58 ± 0.32 | 75.81 ± 0.29 | 220.1 ± 9.6 |
| 本複現 RF + CHI-REV（40 特徵, β=0.75） | 99.87 ± 0.00 | 96.49 ± 0.11 | 92.85 ± 0.09 | 77.11 ± 1.16 | 185.7 ± 10.8 (-15.64%) |
| 改善：+ `class_weight='balanced'` | 99.88 ± 0.00 | **96.80 ± 0.11** (+0.31) | **95.32 ± 0.63** | 76.32 ± 0.90 | **158.3 ± 2.3** (-28.11%) |
| 消融：標準卡方（40 特徵, β=0.50） | 99.88 ± 0.00 | **97.05 ± 0.07** (+0.56) | **97.27 ± 0.09** | 77.63 ± 1.14 | 189.2 ± 3.5 (-14.06%) |
