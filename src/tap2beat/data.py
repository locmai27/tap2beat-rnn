"""Verified download and tick-based, split-preserving MIDI preprocessing."""

import csv
import hashlib
import json
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import mido
import numpy as np

URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
SHA256 = "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"
STEPS = 32
# Roland TD-11 mapping from the dataset documentation; other instruments are dropped.
PITCH_BITS = {36: 1, 38: 2, 40: 2, 37: 2, 42: 4, 22: 4, 44: 4, 46: 4, 26: 4}


def download(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "groove.zip"
    if not archive.exists():
        with urllib.request.urlopen(
            URL, context=ssl.create_default_context(cafile=certifi.where()), timeout=60
        ) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Downloaded dataset checksum mismatch")
        archive.write_bytes(content)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Dataset checksum mismatch; remove groove.zip and retry.")
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError("Unsafe archive member")
        zf.extractall(destination)
    return destination / "groove"


def midi_windows(path: Path) -> list[np.ndarray]:
    """Quantize note onsets to sixteenths; keep complete, non-silent two-bar clips."""
    midi = mido.MidiFile(path)
    tick = 0
    events = []
    for message in mido.merge_tracks(midi.tracks):
        tick += message.time
        if message.type == "note_on" and message.velocity > 0 and message.channel == 9:
            bit = PITCH_BITS.get(message.note)
            if bit is not None:
                step = int(np.floor(tick * 4 / midi.ticks_per_beat + 0.5))
                events.append((step, bit))
    length = int(tick * 4 // midi.ticks_per_beat) // STEPS * STEPS
    tokens = np.zeros(length, dtype=np.int64)
    for step, bit in events:
        if 0 <= step < length:
            tokens[step] |= bit
    return [w.copy() for w in tokens.reshape(-1, STEPS) if w.any()]


def prepare(destination: Path) -> dict:
    root = download(destination)
    clips = {key: [] for key in ("train", "validation", "test")}
    sources = {key: [] for key in clips}
    with (root / "info.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["time_signature"] != "4-4":
                continue
            split = row["split"]
            filename = row["midi_filename"]
            windows = midi_windows(root / filename)
            clips[split].extend(windows)
            sources[split].extend([filename] * len(windows))
    payload = {}
    for split, windows in clips.items():
        if not windows:
            raise ValueError(f"Empty {split} split")
        payload[f"{split}_y"] = np.stack(windows)
        payload[f"{split}_x"] = (payload[f"{split}_y"] > 0).astype(np.int64)
        payload[f"{split}_files"] = np.array(sources[split])
    np.savez_compressed(destination / "prepared.npz", **payload)
    summary = {
        "sha256": SHA256,
        "clips": {k: len(v) for k, v in clips.items()},
        "files": {k: len(set(v)) for k, v in sources.items()},
        "steps": STEPS,
        "representation": "kick=1, snare=2, hi-hat=4; bitwise OR",
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
