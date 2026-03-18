# OCR Benchmark

比較傳統 OCR 引擎與 VLM (Vision Language Model) 在文件問答任務上的表現。

## 結果總覽

### ANLS 分數 (20 samples each)

| 方法 | DocVQA | InfographicVQA | ChartQA |
|------|--------|----------------|---------|
| **Gemini 2.0 Flash** (VLM) | **0.9947** | **0.9947** | **0.8217** |
| **Qwen2.5-VL-7B** (VLM, 免費) | 0.9083 | 0.9000 | - |
| EasyOCR + Gemini (OCR+LLM) | - | - | 0.7833 |
| Tesseract (OCR) | 0.8100 | 0.9477 | 0.7467 |
| EasyOCR (OCR) | 0.8502 | 0.9413 | 0.5519 |

### 關鍵發現

- **VLM 直接看圖 > OCR + LLM**：多加 OCR 文字沒有幫助，VLM 本身已能讀取文字
- **圖表問答差距最大**：ChartQA 需要數值推理，純 OCR + 字串比對做不到
- **視覺結構是關鍵**：純文字 OCR + LLM (無圖) 只有 0.16，丟失空間資訊是致命傷

詳細分析見 [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md)。

## OCR 技術分類

| 類別 | 做什麼 | 代表工具/模型 | 適用場景 |
|------|--------|--------------|----------|
| **傳統 OCR** | 把圖片裡的字抓出來 | Tesseract、EasyOCR、PaddleOCR | 只需要文字輸出，文件格式單純 |
| **OCR + 文件理解模型** | 讀字 + 理解版面、表格、欄位結構 | LayoutLM、Donut、Nougat、Pix2Struct | Invoice parsing、表格抽取、key-value extraction |
| **OCR LLM / VLM** | 看圖讀字 + 語意理解，直接回答問題 | Gemini、Qwen-VL、InternVL、GOT-OCR | 問答（「總金額多少？」）、摘要、轉 JSON |

### 架構差異

```
傳統 OCR:        影像 → OCR engine → 文字
OCR + LLM:       影像 → OCR engine → 文字 → LLM 整理/理解
VLM (端到端):    影像 → VLM → 直接回答
```

> **本專案的核心發現**：VLM 端到端直接看圖 > OCR + LLM 管線。多加 OCR 文字不但沒有幫助，反而可能引入雜訊（見 [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md)）。

## 支援的方法

### 傳統 OCR
- **EasyOCR** — 深度學習 OCR，支援多語言
- **Tesseract** — 開源經典 OCR 引擎
- **PaddleOCR** — 百度開源，含 layout analysis（需 GPU）

### VLM (Vision Language Model)
- **Gemini 2.0 Flash** — Google VLM，透過 API 呼叫
- **Qwen2.5-VL-7B** — 開源 VLM，透過 HuggingFace Inference API 免費使用

### 混合模式
- **OCR + LLM** — 先用 OCR 抽文字，再搭配 LLM 回答問題（如 `easyocr+gemini`）

## Benchmark Datasets

| Dataset | 說明 | 來源 |
|---------|------|------|
| DocVQA | 文件視覺問答 | [lmms-lab/DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA) |
| InfographicVQA | 資訊圖表問答 | [lmms-lab/DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA) |
| ChartQA | 圖表問答 | [HuggingFaceM4/ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) |

## 安裝

```bash
pip install -r requirements.txt
```

## 使用方式

### 跑 Benchmark

```bash
# 傳統 OCR
python -m benchmark.evaluate --engine easyocr --dataset docvqa --num-samples 20
python -m benchmark.evaluate --engine tesseract --dataset chartqa --num-samples 20

# VLM
export GEMINI_API_KEY="your_key"
python -m benchmark.evaluate --engine gemini --dataset docvqa --num-samples 20

# OCR + LLM 混合模式
python -m benchmark.evaluate --engine easyocr+gemini --dataset chartqa --num-samples 20
```

### Streamlit Web App

上傳文件進行 OCR 辨識，或在介面上跑 benchmark。

```bash
streamlit run app.py
```

## 評估指標

**ANLS (Average Normalized Levenshtein Similarity)** — DocVQA 官方指標

- 基於編輯距離的文字相似度 (0~1)
- 門檻值 0.5，相似度太低直接給 0 分
- 1.0 = 完全正確，0.0 = 完全錯誤

## 專案結構

```
OCR_Project/
├── app.py                  # Streamlit Web App
├── config.py               # 設定（引擎、資料集、路徑）
├── ocr_engine.py           # OCR/VLM 引擎封裝
├── requirements.txt        # 依賴套件
├── BENCHMARK_RESULTS.md    # 完整評估結果與分析
├── benchmark/
│   ├── evaluate.py         # Benchmark 評估主程式
│   └── metrics.py          # ANLS、Exact Match 等指標
├── results/                # 評估結果 JSON
├── uploads/                # 上傳的文件
└── datasets/               # 快取的 benchmark 資料集
```
