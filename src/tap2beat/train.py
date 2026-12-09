"""Reproducible CPU training, best-validation checkpoint, and held-out evaluation."""

import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tap2beat.metrics import evaluate_baseline, fit_baseline, hit_metrics
from tap2beat.model import Tap2Beat


def load_model(checkpoint: Path) -> Tap2Beat:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Tap2Beat(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()


@torch.no_grad()
def evaluate(model: Tap2Beat, x: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    total_loss = 0.0
    predictions = []
    for start in range(0, len(x), 256):
        xb, yb = torch.from_numpy(x[start : start + 256]), torch.from_numpy(y[start : start + 256])
        logits = model(xb, yb)
        total_loss += nn.functional.cross_entropy(
            logits.reshape(-1, 8), yb.reshape(-1), reduction="sum"
        ).item()
        predictions.append(model.generate(xb).numpy())
    result = hit_metrics(np.concatenate(predictions), y)
    result["cross_entropy"] = total_loss / y.size
    result["tap_agreement"] = float(((np.concatenate(predictions) > 0) == x).mean())
    return result


def train(
    data_path: Path,
    output: Path,
    epochs: int = 20,
    seed: int = 42,
    hidden_size: int = 128,
    batch_size: int = 128,
) -> dict:
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best.pt").exists():
        raise FileExistsError("Choose a new output directory to preserve the existing run")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = np.load(data_path)
    x, y = data["train_x"], data["train_y"]
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = Tap2Beat(hidden_size=hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    config = {
        "epochs": epochs,
        "seed": seed,
        "batch_size": batch_size,
        "learning_rate": 0.001,
        "device": "cpu",
        "teacher_forcing": 1.0,
        "model": model.config,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    history, best, start = [], float("inf"), time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb, yb).reshape(-1, 8), yb.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * yb.numel()
        validation = evaluate(model, data["validation_x"], data["validation_y"])
        row = {
            "epoch": epoch,
            "train_cross_entropy": total / y.size,
            "validation": validation,
            "elapsed_seconds": time.monotonic() - start,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation["cross_entropy"] < best:
            best = validation["cross_entropy"]
            torch.save(
                {"state_dict": model.state_dict(), "model_config": model.config, "epoch": epoch},
                output / "best.pt",
            )
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    best_model = load_model(output / "best.pt")
    baseline = fit_baseline(x, y)
    results = {
        "best_epoch": torch.load(output / "best.pt", weights_only=True)["epoch"],
        "test": evaluate(best_model, data["test_x"], data["test_y"]),
        "baseline_test": evaluate_baseline(baseline, data["test_x"], data["test_y"]),
        "elapsed_seconds": time.monotonic() - start,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
