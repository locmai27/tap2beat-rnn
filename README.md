# Tap2Beat RNN

Turn a two-bar tapped rhythm into kick, snare, and hi-hat parts using a PyTorch LSTM encoder–decoder trained from scratch. This is an educational sequence-to-sequence project inspired by the structure of the supplied IBM translation notebook, with original project code and music-specific evaluation.

## Start here

1. Read [`notebooks/01_tap2beat.ipynb`](notebooks/01_tap2beat.ipynb) for a numbered walkthrough from data to generation.
2. Read [`docs/design.md`](docs/design.md) for the representation, architecture, and limitations.
3. Read [`reports/results.md`](reports/results.md) for the actual training results and baseline comparison.

## Install

Python 3.11 or newer is required; the recorded run used Python 3.12 on CPU.

```bash
git clone https://github.com/locmai27/tap2beat-rnn.git
cd tap2beat-rnn
uv sync --extra dev --locked
```

Alternatively, create a virtual environment and run `python -m pip install -e '.[dev]'`.
The uv lockfile records exact dependency resolution; pip installs from the version ranges.

## Reproduce training

```bash
uv run tap2beat prepare
uv run tap2beat train --epochs 20 --seed 42 --output runs/reproduction
```

Preparation downloads the 3 MB MIDI-only archive, verifies its published SHA-256, preserves the official file splits, and produces `data/prepared.npz`. Training saves the best validation-cross-entropy checkpoint, configuration, epoch history, and final held-out test metrics. Use a fresh output directory for each experiment. Runtime depends on hardware; see the recorded runtime in the results report.

## Generate a beat

The committed checkpoint works without downloading the training dataset:

```bash
uv run tap2beat generate \
  --checkpoint models/best.pt \
  --taps '1010101010101010 1010101010101010' \
  --output runs/my-beat.mid
```

Each digit is one sixteenth note. `1` means tap, `0` means no tap. Exactly 32 digits make two bars of 4/4. This command writes a MIDI file and a synthesized WAV preview. Try `--temperature 0.8 --seed 7` for a sampled variation; default temperature zero uses greedy decoding. Tempo is controlled with `--bpm 120`.

For live keyboard input, run `uv run python scripts/record_taps.py`, tap Space during the eight-beat recording, and paste the printed pattern into the generation command. A count-in precedes recording. Terminal timing is approximate; use the notebook's editable binary pattern for precise experiments.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Tests cover MIDI round trips, Roland mapping, target leakage, silence loss, model learning, checkpoint restoration, generation, and metrics. GitHub Actions runs lint, formatting, and tests without downloading the dataset.

## Project layout

- `src/tap2beat/data.py`: verified download, quantization, and split-preserving paired data.
- `src/tap2beat/model.py`: encoder, decoder, teacher forcing, autoregressive generation.
- `src/tap2beat/train.py`: seeded training, clipping, checkpoint selection, held-out evaluation.
- `src/tap2beat/metrics.py`: hit F1 and a position/tap-conditioned baseline.
- `src/tap2beat/audio.py`: General MIDI export and synthetic drum audio.
- `notebooks/`: executed educational walkthrough.
- `models/`, `reports/`, `examples/`: checkpoint, measured results, and audible examples.

## Attribution

Training data: **Groove MIDI Dataset**, Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data are quantized, reduced to three drum categories, split into two-bar clips, and collapsed into synthetic tap inputs. The original dataset is not bundled; example targets are transformed dataset excerpts.

Jon Gillick, Adam Roberts, Jesse Engel, Douglas Eck, and David Bamman. *Learning to Groove with Inverse Sequence Transformations*. ICML, 2019. [Dataset](https://magenta.tensorflow.org/datasets/groove) · [Paper](https://proceedings.mlr.press/v97/gillick19a.html) · [GrooVAE inspiration](https://magenta.tensorflow.org/groovae).

The source translation notebook is © IBM Corporation and is not redistributed. This project adopts its teaching progression—encoder, decoder, training, inference—and implements a different task. The checkpoint is a small educational model, not a claim of professional drum arrangement quality.
