from pathlib import Path

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
DATASETS_DIR = BASE_DIR / "datasets"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
DATASETS_DIR.mkdir(exist_ok=True)

# Supported OCR engines
OCR_ENGINES = ["easyocr", "paddleocr", "tesseract"]

# VLM engines (vision-language models via API)
VLM_ENGINES = ["gemini", "qwen-vl-hf", "got-ocr", "glm-ocr", "glm-ocr-ollama"]

ALL_ENGINES = OCR_ENGINES + VLM_ENGINES

# VLM model configurations
VLM_MODELS = {
    "gemini": {
        "model_id": "gemini-2.0-flash",
        "provider": "google",
        "env_key": "GEMINI_API_KEY",
        "description": "Google Gemini 2.0 Flash",
    },
    "qwen-vl": {
        "model_id": "Qwen/Qwen2.5-VL-72B-Instruct",
        "provider": "together",
        "env_key": "TOGETHER_API_KEY",
        "base_url": "https://api.together.xyz/v1",
        "description": "Qwen2.5-VL-72B (Together AI)",
    },
    "internvl": {
        "model_id": "OpenGVLab/InternVL2_5-78B",
        "provider": "together",
        "env_key": "TOGETHER_API_KEY",
        "base_url": "https://api.together.xyz/v1",
        "description": "InternVL 2.5 78B (Together AI)",
    },
    "got-ocr": {
        "model_id": "stepfun-ai/GOT-OCR-2.0-hf",
        "provider": "huggingface",
        "env_key": "HF_API_KEY",
        "description": "GOT-OCR 2.0 (HuggingFace - 純 OCR)",
    },
    "qwen-vl-hf": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "provider": "huggingface",
        "env_key": "HF_API_KEY",
        "description": "Qwen2.5-VL-7B (HuggingFace 免費)",
    },
    "glm-ocr": {
        "model_id": "glm-ocr",
        "provider": "zhipu",
        "env_key": "ZHIPU_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "description": "GLM-OCR 0.9B (智譜 API)",
    },
    "glm-ocr-ollama": {
        "model_id": "glm-ocr",
        "provider": "ollama",
        "env_key": "",
        "base_url": "http://localhost:11434/v1",
        "description": "GLM-OCR 0.9B (Ollama 本地免費)",
    },
}

# Supported file types
SUPPORTED_FORMATS = [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".pdf"]

# Benchmark datasets (from HuggingFace)
BENCHMARK_DATASETS = {
    "docvqa": {
        "hf_path": "lmms-lab/DocVQA",
        "hf_config": "DocVQA",
        "split": "validation",
        "description": "Document Visual Question Answering - 文件視覺問答",
    },
    "infographicvqa": {
        "hf_path": "lmms-lab/DocVQA",
        "hf_config": "InfographicVQA",
        "split": "validation",
        "description": "Infographic Visual Question Answering - 資訊圖表問答",
    },
    "chartqa": {
        "hf_path": "HuggingFaceM4/ChartQA",
        "hf_config": None,
        "split": "test",
        "image_key": "image",
        "question_key": "query",
        "answers_key": "label",
        "description": "Chart Question Answering - 圖表問答",
    },
    "textvqa": {
        "hf_path": "lmms-lab/textvqa",
        "hf_config": None,
        "split": "validation",
        "description": "Text VQA - 自然場景文字問答",
    },
}
