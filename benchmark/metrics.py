"""Evaluation metrics for OCR and Document QA benchmarks."""

import re
import string
from Levenshtein import ratio as levenshtein_ratio


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    text = text.lower().strip()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_text(prediction) == normalize_text(ground_truth))


def anls_score(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (ANLS) - DocVQA official metric."""
    pred_norm = normalize_text(prediction)
    gt_norm = normalize_text(ground_truth)
    if not gt_norm:
        return float(not pred_norm)
    sim = levenshtein_ratio(pred_norm, gt_norm)
    return sim if sim >= threshold else 0.0


def anls_score_multi(prediction: str, ground_truths: list[str], threshold: float = 0.5) -> float:
    """ANLS against multiple acceptable answers, take max."""
    if not ground_truths:
        return 0.0
    return max(anls_score(prediction, gt, threshold) for gt in ground_truths)


def word_level_accuracy(prediction: str, ground_truth: str) -> float:
    """Word-level accuracy between prediction and ground truth."""
    pred_words = normalize_text(prediction).split()
    gt_words = normalize_text(ground_truth).split()
    if not gt_words:
        return float(not pred_words)
    matches = sum(1 for p, g in zip(pred_words, gt_words) if p == g)
    return matches / max(len(pred_words), len(gt_words))


def character_accuracy(prediction: str, ground_truth: str) -> float:
    """Character-level accuracy using Levenshtein similarity."""
    return levenshtein_ratio(normalize_text(prediction), normalize_text(ground_truth))


def compute_metrics(predictions: list[str], ground_truths: list, metric: str = "anls") -> dict:
    """Compute metrics over a batch. ground_truths can be str or list[str] per item."""
    scores = []
    for pred, gt in zip(predictions, ground_truths):
        if isinstance(gt, list):
            if metric == "anls":
                scores.append(anls_score_multi(pred, gt))
            else:
                scores.append(max(globals()[metric](pred, g) for g in gt))
        else:
            scores.append(globals()[metric](pred, gt))

    avg = sum(scores) / len(scores) if scores else 0.0
    return {
        "metric": metric,
        "average_score": round(avg, 4),
        "num_samples": len(scores),
        "scores": scores,
    }
