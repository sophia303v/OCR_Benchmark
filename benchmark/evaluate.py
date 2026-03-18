"""Benchmark evaluation: download datasets and run OCR + QA evaluation."""

import json
from pathlib import Path
from datetime import datetime

import pandas as pd
from datasets import load_dataset

from config import BENCHMARK_DATASETS, RESULTS_DIR
from ocr_engine import OCREngine
from benchmark.metrics import compute_metrics


def load_benchmark(dataset_name: str, num_samples: int = 50):
    """Load a benchmark dataset from HuggingFace."""
    if dataset_name not in BENCHMARK_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from: {list(BENCHMARK_DATASETS.keys())}")

    info = BENCHMARK_DATASETS[dataset_name]
    hf_config = info.get("hf_config")
    ds = load_dataset(info["hf_path"], hf_config, split=info["split"])

    if num_samples and num_samples < len(ds):
        ds = ds.select(range(num_samples))

    return ds


def run_vqa_benchmark(dataset_name: str = "docvqa", engine_name: str = "easyocr", num_samples: int = 50) -> dict:
    """Run any VQA benchmark (DocVQA, InfographicVQA, etc.)."""
    print(f"Loading {dataset_name} dataset ({num_samples} samples)...")
    ds = load_benchmark(dataset_name, num_samples)

    engine = OCREngine(engine_name=engine_name, languages=["en"])

    # Get field name mapping from config (different datasets use different keys)
    ds_info = BENCHMARK_DATASETS[dataset_name]
    image_key = ds_info.get("image_key", "image")
    question_key = ds_info.get("question_key", "question")
    answers_key = ds_info.get("answers_key", "answers")

    # Collect all images, questions, answers
    images = [sample[image_key] for sample in ds]
    questions = [sample[question_key] for sample in ds]
    raw_answers = [sample[answers_key] for sample in ds]
    # Normalize answers to list[str]
    ground_truths = [a if isinstance(a, list) else [a] for a in raw_answers]

    predictions = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    # VLM engines that support direct QA via API
    vlm_qa_methods = {
        "gemini": "gemini_qa",
        "qwen-vl": "vlm_qa",
        "internvl": "vlm_qa",
        "got-ocr": "hf_vlm_qa",
        "qwen-vl-hf": "hf_vlm_qa",
        "glm-ocr": "vlm_qa",
        "glm-ocr-ollama": "vlm_qa",
    }

    # Check if this is an OCR+LLM pipeline (e.g. "easyocr+gemini")
    is_ocr_llm = "+" in engine_name

    if is_ocr_llm:
        import time
        ocr_name, llm_name = engine_name.split("+", 1)
        ocr_engine = OCREngine(engine_name=ocr_name, languages=["en"])
        llm_engine = OCREngine(engine_name=llm_name, languages=["en"])

        # Step 1: Batch OCR
        print(f"  Step 1: Running {ocr_name} batch OCR on {len(images)} images...")
        ocr_results = ocr_engine.recognize_batch(images, batch_size=8)

        # Step 2: LLM QA on OCR text
        print(f"  Step 2: Running {llm_name} text QA...")
        for i, (ocr_result, question, answers, image) in enumerate(zip(ocr_results, questions, ground_truths, images)):
            ocr_text = ocr_result["text"]
            try:
                prediction, usage = llm_engine.gemini_text_qa(ocr_text, question, image=image)
                predictions.append(prediction)
                total_prompt_tokens += usage.get("prompt_tokens", 0)
                total_completion_tokens += usage.get("completion_tokens", 0)
                total_tokens += usage.get("total_tokens", 0)
                print(f"  [{i+1}/{len(ds)}] Q: {question[:50]}... -> A: {prediction[:40]} (tokens: {usage.get('total_tokens', '?')})")
            except Exception as e:
                print(f"  [{i+1}/{len(ds)}] Error: {e}")
                predictions.append("")
            time.sleep(0.3)
        print(f"\n  Token Usage Summary:")
        print(f"    Prompt tokens:     {total_prompt_tokens:,}")
        print(f"    Completion tokens: {total_completion_tokens:,}")
        print(f"    Total tokens:      {total_tokens:,}")

    elif engine_name in vlm_qa_methods:
        import time
        qa_method = getattr(engine, vlm_qa_methods[engine_name])
        print(f"  Running {engine_name} VQA on {len(images)} samples...")
        for i, (image, question, answers) in enumerate(zip(images, questions, ground_truths)):
            try:
                prediction, usage = qa_method(image, question)
                predictions.append(prediction)
                total_prompt_tokens += usage.get("prompt_tokens", 0)
                total_completion_tokens += usage.get("completion_tokens", 0)
                total_tokens += usage.get("total_tokens", 0)
                print(f"  [{i+1}/{len(ds)}] Q: {question[:50]}... -> A: {prediction[:40]} (tokens: {usage.get('total_tokens', '?')})")
            except Exception as e:
                print(f"  [{i+1}/{len(ds)}] Error: {e}")
                predictions.append("")
            time.sleep(0.5)  # Rate limit
        print(f"\n  Token Usage Summary:")
        print(f"    Prompt tokens:     {total_prompt_tokens:,}")
        print(f"    Completion tokens: {total_completion_tokens:,}")
        print(f"    Total tokens:      {total_tokens:,}")
    else:
        print(f"  Running batch OCR on {len(images)} images...")
        ocr_results = engine.recognize_batch(images, batch_size=8)

        for i, (ocr_result, question, answers) in enumerate(zip(ocr_results, questions, ground_truths)):
            ocr_text = ocr_result["text"].lower()
            prediction = extract_answer(ocr_text, question, answers)
            predictions.append(prediction)
            print(f"  [{i+1}/{len(ds)}] Q: {question[:60]}...")

    # Compute ANLS metric
    results = compute_metrics(predictions, ground_truths, metric="anls")
    results["engine"] = engine_name
    results["dataset"] = dataset_name
    results["timestamp"] = datetime.now().isoformat()
    if is_ocr_llm or engine_name in vlm_qa_methods:
        results["token_usage"] = {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
        }

    # Save results
    output_path = RESULTS_DIR / f"{dataset_name}_{engine_name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{dataset_name} Results ({engine_name}):")
    print(f"  ANLS Score: {results['average_score']:.4f}")
    print(f"  Samples: {results['num_samples']}")
    print(f"  Saved to: {output_path}")

    return results


# Backward compatibility
def run_docvqa_benchmark(engine_name: str = "easyocr", num_samples: int = 50) -> dict:
    return run_vqa_benchmark("docvqa", engine_name, num_samples)


def extract_answer(ocr_text: str, question: str, candidate_answers: list[str]) -> str:
    """Simple extractive QA: find the best matching answer in OCR text."""
    ocr_lower = ocr_text.lower()

    # Try exact match first
    for ans in candidate_answers:
        if ans.lower() in ocr_lower:
            return ans

    # Fallback: find the most similar substring
    best_answer = ""
    best_score = 0
    words = ocr_lower.split()

    for ans in candidate_answers:
        ans_len = len(ans.split())
        for i in range(len(words) - ans_len + 1):
            span = " ".join(words[i:i + ans_len])
            from Levenshtein import ratio
            score = ratio(span, ans.lower())
            if score > best_score:
                best_score = score
                best_answer = span

    return best_answer


def run_benchmark_suite(engine_name: str = "easyocr", num_samples: int = 50) -> dict:
    """Run all available benchmarks."""
    all_results = {}
    all_results["docvqa"] = run_docvqa_benchmark(engine_name, num_samples)

    # Summary
    summary_path = RESULTS_DIR / f"benchmark_summary_{engine_name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run OCR Benchmark Evaluation")
    parser.add_argument("--engine", default="easyocr")
    parser.add_argument("--dataset", default="docvqa", choices=list(BENCHMARK_DATASETS.keys()))
    parser.add_argument("--num-samples", type=int, default=50)
    args = parser.parse_args()

    run_vqa_benchmark(args.dataset, args.engine, args.num_samples)
