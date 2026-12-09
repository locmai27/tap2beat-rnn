import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tap2beat.audio import export_midi, render_audio
from tap2beat.data import PITCH_BITS, midi_windows
from tap2beat.metrics import evaluate_baseline, fit_baseline, hit_metrics
from tap2beat.model import Tap2Beat
from tap2beat.train import load_model


def test_midi_roundtrip_including_simultaneous_hits(tmp_path):
    tokens = np.tile(np.arange(8), 4)
    path = tmp_path / "beat.mid"
    export_midi(tokens, path)
    windows = midi_windows(path)
    np.testing.assert_array_equal(windows[0], tokens)
    render_audio(tokens, tmp_path / "beat.wav")
    assert (tmp_path / "beat.wav").stat().st_size > 1000


def test_roland_hihat_mapping():
    assert all(PITCH_BITS[pitch] == 4 for pitch in (22, 26, 42, 44, 46))


def test_silence_contributes_to_cross_entropy():
    logits = torch.zeros(2, 8, requires_grad=True)
    loss = F.cross_entropy(logits, torch.tensor([0, 7]))
    assert loss.item() == pytest.approx(np.log(8))
    loss.backward()
    assert logits.grad[0].abs().sum() > 0


def test_decoder_does_not_see_future_targets():
    torch.manual_seed(0)
    model = Tap2Beat(16, 8).eval()
    taps = torch.ones(2, 32, dtype=torch.long)
    target = torch.zeros_like(taps)
    changed = target.clone()
    changed[:, 10:] = 7
    torch.testing.assert_close(model(taps, target)[:, :11], model(taps, changed)[:, :11])


def test_checkpoint_and_generation(tmp_path):
    model = Tap2Beat(16, 8).eval()
    taps = torch.zeros(2, 32, dtype=torch.long)
    path = tmp_path / "model.pt"
    torch.save({"model_config": model.config, "state_dict": model.state_dict()}, path)
    restored = load_model(path)
    torch.testing.assert_close(model.generate(taps), restored.generate(taps))
    sampled = restored.generate(taps, temperature=0.8)
    assert sampled.shape == (2, 32)
    assert sampled.min() >= 0 and sampled.max() < 8
    with pytest.raises(ValueError):
        restored.generate(taps, -1)


def test_small_batch_can_be_overfit():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Tap2Beat(16, 8)
    target = torch.tensor([[1, 0, 2, 0] * 8] * 4)
    taps = (target > 0).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    initial = F.cross_entropy(model(taps, target).reshape(-1, 8), target.reshape(-1)).item()
    for _ in range(80):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(taps, target).reshape(-1, 8), target.reshape(-1))
        loss.backward()
        optimizer.step()
    assert loss.item() < initial * 0.1
    assert (model.generate(taps) == target).float().mean() > 0.95


def test_metrics_and_baseline():
    y = np.tile(np.arange(8), (10, 4))
    x = (y > 0).astype(np.int64)
    assert hit_metrics(y, y)["macro_f1"] == 1
    metrics = evaluate_baseline(fit_baseline(x, y), x, y)
    assert metrics["token_accuracy"] == 1
    assert metrics["cross_entropy"] > 0


def test_invalid_tempo(tmp_path):
    with pytest.raises(ValueError):
        export_midi([1] * 32, tmp_path / "bad.mid", bpm=0)


def test_training_and_cli_end_to_end(tmp_path):
    import json
    import subprocess
    import sys

    from tap2beat.train import train

    y = np.tile(np.array([1, 0, 2, 0] * 8, dtype=np.int64), (8, 1))
    payload = {}
    for split in ("train", "validation", "test"):
        payload[f"{split}_x"] = (y > 0).astype(np.int64)
        payload[f"{split}_y"] = y
    data_path = tmp_path / "fixture.npz"
    np.savez(data_path, **payload)
    result = train(data_path, tmp_path / "run", epochs=1, hidden_size=16)
    assert np.isfinite(result["test"]["cross_entropy"])
    assert result["best_epoch"] == 1
    output = tmp_path / "generated.mid"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tap2beat.cli",
            "generate",
            "--checkpoint",
            str(tmp_path / "run/best.pt"),
            "--taps",
            "10" * 16,
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(json.loads(process.stdout)["tokens"]) == 32
    assert output.exists() and output.with_suffix(".wav").exists()
    invalid = subprocess.run(
        [sys.executable, "-m", "tap2beat.cli", "generate", "--taps", "invalid"],
        capture_output=True,
        text=True,
    )
    assert invalid.returncode != 0
    assert "exactly 32 binary digits" in invalid.stderr
    with pytest.raises(FileExistsError):
        train(data_path, tmp_path / "run", epochs=1)
