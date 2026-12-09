"""MIDI export and dependency-light synthesized preview audio."""

import wave
from pathlib import Path

import mido
import numpy as np


def export_midi(tokens, path: Path, bpm: int = 120):
    if not 30 <= bpm <= 300:
        raise ValueError("BPM must be between 30 and 300")
    path.parent.mkdir(parents=True, exist_ok=True)
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    events = []
    for step, token in enumerate(tokens):
        for bit, pitch in ((1, 36), (2, 38), (4, 42)):
            if int(token) & bit:
                events.extend(
                    [(step * 120, "note_on", pitch), (step * 120 + 60, "note_off", pitch)]
                )
    previous = 0
    for tick, kind, pitch in sorted(events):
        track.append(
            mido.Message(
                kind,
                note=pitch,
                velocity=90 if kind == "note_on" else 0,
                channel=9,
                time=tick - previous,
            )
        )
        previous = tick
    track.append(mido.MetaMessage("end_of_track", time=max(0, len(tokens) * 120 - previous)))
    midi.save(path)


def render_audio(tokens, path: Path, bpm: int = 120):
    if not 30 <= bpm <= 300:
        raise ValueError("BPM must be between 30 and 300")
    sample_rate = 22050
    step_seconds = 60 / bpm / 4
    audio = np.zeros(int((len(tokens) * step_seconds + 0.5) * sample_rate))
    rng = np.random.default_rng(42)
    t = np.arange(int(sample_rate * 0.3)) / sample_rate
    sounds = [
        np.sin(2 * np.pi * (55 * t + 35 * (1 - np.exp(-30 * t)) / 30)) * np.exp(-18 * t),
        rng.normal(size=len(t)) * np.exp(-28 * t),
        np.diff(rng.normal(size=len(t) + 1)) * np.exp(-75 * t) * 0.35,
    ]
    for step, token in enumerate(tokens):
        start = round(step * step_seconds * sample_rate)
        for bit, sound in zip((1, 2, 4), sounds):
            if int(token) & bit:
                audio[start : start + len(sound)] += sound
    audio /= max(1.0, abs(audio).max())
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes((audio * 30000).astype("<i2").tobytes())
