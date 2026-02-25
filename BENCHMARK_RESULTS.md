# OCR Benchmark 評估結果

## 實驗設定
- **日期**: 2026-02-25
- **樣本數**: 每個 dataset 20 samples
- **評估指標**: ANLS (Average Normalized Levenshtein Similarity)
- **硬體**: Mac (CPU only, no GPU)

## 方法說明

| 方法 | 類型 | 說明 |
|------|------|------|
| EasyOCR | 傳統 OCR | 2 個模型 (偵測+辨識)，CPU 可跑 |
| Tesseract | 傳統 OCR | 傳統 CV 方法，不吃 GPU |
| Gemini 2.0 Flash | VLM | Google 視覺語言模型，直接看圖回答問題 |
| EasyOCR + Gemini | OCR + LLM | EasyOCR 抽文字 + 圖片一起給 Gemini 回答 |
| PaddleOCR | 傳統 OCR | 5 個模型 pipeline，CPU 太慢無法完成 |

## ANLS 分數總表

### 傳統 OCR vs VLM

| 方法 | DocVQA | InfographicVQA | ChartQA |
|------|--------|----------------|---------|
| **Gemini 2.0 Flash** (VLM) | **0.9604** | **0.9947** | **0.8217** |
| EasyOCR (OCR + 字串比對) | 0.8502 | 0.9413 | 0.5519 |
| Tesseract (OCR + 字串比對) | 0.8100 | 0.9477 | 0.7467 |

### OCR + LLM vs 單一 VLM (ChartQA)

| 方法 | ANLS | Tokens | 說明 |
|------|------|--------|------|
| **Gemini VLM** (圖片→LLM) | **0.8217** | ~52K | 直接看圖回答，最強 |
| **EasyOCR + Gemini** (圖片+OCR文字→LLM) | 0.7833 | ~31K | OCR 輔助但沒加分，反而多一步 |
| Tesseract (OCR + 字串比對) | 0.7467 | 0 | 不用 LLM，純比對 |
| EasyOCR (OCR + 字串比對) | 0.5519 | 0 | 不用 LLM，純比對 |
| EasyOCR + Gemini (純文字→LLM) | 0.1625 | ~4K | 只給文字沒給圖，最差 |

## Dataset 說明

| Dataset | 來源 | 說明 |
|---------|------|------|
| DocVQA | lmms-lab/DocVQA | 文件視覺問答，掃描文件 + QA |
| InfographicVQA | lmms-lab/DocVQA (InfographicVQA) | 資訊圖表問答 |
| ChartQA | HuggingFaceM4/ChartQA | 圖表問答，需要數值推理 |

## Token 用量

### Gemini VLM (直接看圖)
| Dataset | Prompt Tokens | Completion Tokens | Total |
|---------|--------------|-------------------|-------|
| DocVQA | 52,616 | 126 | 52,742 |
| InfographicVQA | 55,666 | 56 | 55,722 |

平均每張圖約 2,600~2,800 prompt tokens（大部分是圖片 token）。

### EasyOCR + Gemini (ChartQA)
| 模式 | Prompt Tokens | Completion Tokens | Total |
|------|--------------|-------------------|-------|
| 圖片 + OCR 文字 | 30,654 | 52 | 30,706 |
| 純 OCR 文字（無圖） | 3,642 | 98 | 3,740 |

OCR + 圖片模式比純 VLM 省約 40% tokens。

## 觀察與分析

### 傳統 OCR 比較
1. **Gemini VLM 全面領先**: 在所有 dataset 上都是最高分，尤其 InfographicVQA 接近滿分 (0.9947)
2. **ChartQA 差距最大**: 圖表問答需要數值推理（加減、比較），純 OCR + 字串比對做不到
3. **Tesseract vs EasyOCR**: ChartQA 和 InfographicVQA 上 Tesseract 反而贏 EasyOCR，圖表文字較工整，傳統方法夠用

### OCR + LLM vs 純 VLM (關鍵發現)
4. **VLM 直接看圖 > OCR + LLM**: Gemini VLM (0.82) > EasyOCR + Gemini (0.78)，多加 OCR 文字沒有幫助，反而可能引入雜訊
5. **視覺結構是關鍵**: 純文字 OCR + LLM 只有 0.16，丟失圖表的空間/顏色/位置資訊是致命傷
6. **圖片必須給**: 沒有圖片的 OCR + LLM 比有圖片的差 5 倍 (0.16 vs 0.78)
7. **Token 效率**: OCR + 圖片 (31K) 比純 VLM (52K) 省 40% tokens，但分數略低

### 結論
- 對於需要視覺理解的任務（圖表、infographic），**VLM 直接看圖是最佳方案**
- OCR 抽文字作為輔助資訊**沒有帶來額外收益**，VLM 本身已經能很好地讀取文字
- 如果不用 LLM，Tesseract 在圖表場景意外地比 EasyOCR 好

## 下一步

- [x] OCR + LLM QA vs 單一 VLM 的公平比較
- [ ] 加大樣本數 (100+) 做更可靠的評估
- [ ] 在 GPU 環境跑 PaddleOCR
- [ ] 加入更多 dataset (TextVQA, SROIE)
- [ ] 加入更多 VLM (Qwen-VL, InternVL, GOT-OCR)
- [ ] 測試 OCR + LLM 在 DocVQA/InfographicVQA 上的表現
