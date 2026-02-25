"""OCR Project - Streamlit Web App
支援文件上傳 OCR 辨識 + Benchmark QA 評估
"""

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from config import UPLOAD_DIR, SUPPORTED_FORMATS, ALL_ENGINES, VLM_MODELS, BENCHMARK_DATASETS
from ocr_engine import OCREngine

st.set_page_config(page_title="OCR 文件辨識系統", page_icon="📄", layout="wide")
st.title("📄 OCR 文件辨識與 Benchmark 評估系統")

# --- Sidebar ---
st.sidebar.header("⚙️ 設定")
engine_name = st.sidebar.selectbox(
    "OCR 引擎",
    ALL_ENGINES,
    index=0,
    format_func=lambda x: f"{x} - {VLM_MODELS[x]['description']}" if x in VLM_MODELS else x,
)
languages = st.sidebar.multiselect("辨識語言", ["ch_tra", "ch_sim", "en", "ja", "ko"], default=["ch_tra", "en"])

tab1, tab2 = st.tabs(["📤 上傳文件 OCR", "📊 Benchmark 評估"])

# ============================================================
# Tab 1: Upload & OCR
# ============================================================
with tab1:
    st.header("上傳文件進行 OCR 辨識")

    uploaded_file = st.file_uploader(
        "選擇圖片或 PDF 檔案",
        type=["png", "jpg", "jpeg", "bmp", "tiff", "pdf"],
    )

    if uploaded_file:
        # Save uploaded file
        save_path = UPLOAD_DIR / uploaded_file.name
        save_path.write_bytes(uploaded_file.getvalue())

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("原始文件")
            if uploaded_file.type == "application/pdf":
                st.info("PDF 檔案已上傳，將轉換第一頁進行 OCR")
                from pdf2image import convert_from_bytes
                images = convert_from_bytes(uploaded_file.getvalue(), first_page=1, last_page=1)
                image = images[0]
            else:
                image = Image.open(uploaded_file).convert("RGB")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("OCR 辨識結果")

            if st.button("🔍 開始辨識", key="ocr_btn"):
                with st.spinner(f"使用 {engine_name} 辨識中..."):
                    engine = OCREngine(engine_name=engine_name, languages=languages)
                    result = engine.recognize(image)

                st.text_area("辨識文字", result["text"], height=300)

                if result["confidences"]:
                    avg_conf = sum(result["confidences"]) / len(result["confidences"])
                    st.metric("平均信心分數", f"{avg_conf:.2%}")

                st.info(f"偵測到 {len(result['confidences'])} 個文字區域")

# ============================================================
# Tab 2: Benchmark Evaluation
# ============================================================
with tab2:
    st.header("Benchmark QA 評估")
    st.markdown("使用公開 benchmark dataset 評估 OCR 引擎效能")

    dataset_name = st.selectbox(
        "選擇 Benchmark Dataset",
        list(BENCHMARK_DATASETS.keys()),
        format_func=lambda x: f"{x} - {BENCHMARK_DATASETS[x]['description']}",
    )

    num_samples = st.slider("評估樣本數", min_value=5, max_value=200, value=20, step=5)

    if st.button("🚀 開始評估", key="benchmark_btn"):
        with st.spinner(f"正在載入 {dataset_name} 並使用 {engine_name} 評估..."):
            try:
                from benchmark.evaluate import run_docvqa_benchmark

                if dataset_name == "docvqa":
                    results = run_docvqa_benchmark(engine_name, num_samples)

                    st.success("評估完成！")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("ANLS 分數", f"{results['average_score']:.4f}")
                    col2.metric("評估樣本數", results["num_samples"])
                    col3.metric("OCR 引擎", results["engine"])

                    # Show score distribution
                    import pandas as pd
                    scores_df = pd.DataFrame({
                        "sample": range(len(results["scores"])),
                        "ANLS": results["scores"],
                    })
                    st.bar_chart(scores_df.set_index("sample"))
                else:
                    st.warning(f"{dataset_name} benchmark 尚未實作，目前支援: docvqa")

            except Exception as e:
                st.error(f"評估過程發生錯誤: {e}")
                st.info("請確認已安裝所需套件: pip install -r requirements.txt")

    # --- Show previous results ---
    st.subheader("歷史評估結果")
    from config import RESULTS_DIR
    result_files = sorted(RESULTS_DIR.glob("*.json"), reverse=True)
    if result_files:
        import json
        for rf in result_files[:5]:
            with open(rf) as f:
                data = json.load(f)
            with st.expander(rf.name):
                st.json(data)
    else:
        st.info("尚無評估結果，請先執行 benchmark 評估。")
