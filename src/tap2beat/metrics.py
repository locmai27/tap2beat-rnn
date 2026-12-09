"""Metrics and a training-only position/tap-conditioned categorical baseline."""

import numpy as np


def hit_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    result = {"token_accuracy": float((prediction == target).mean())}
    scores = []
    for bit, name in ((1, "kick"), (2, "snare"), (4, "hihat")):
        p, y = (prediction & bit) > 0, (target & bit) > 0
        tp = int((p & y).sum())
        denominator = int(p.sum() + y.sum())
        score = 2 * tp / denominator if denominator else 0.0
        result[f"{name}_f1"] = score
        scores.append(score)
    result["macro_f1"] = float(np.mean(scores))
    return result


def fit_baseline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    counts = np.ones((32, 2, 8), dtype=np.float64)  # Laplace smoothing
    for step in range(32):
        np.add.at(counts[step], (x[:, step], y[:, step]), 1)
    return counts / counts.sum(axis=-1, keepdims=True)


def evaluate_baseline(probabilities: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict:
    p = probabilities[np.arange(32)[None, :], x]
    result = hit_metrics(p.argmax(-1), y)
    result["cross_entropy"] = float(-np.log(np.take_along_axis(p, y[..., None], -1)).mean())
    return result
