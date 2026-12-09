# Recorded experiment

Completed December 9, 2026. This is a single seeded educational run, not a multi-seed benchmark.

## Data and configuration

- Training: 8,169 two-bar clips from 389 source MIDI files.
- Validation: 1,014 clips from 54 files.
- Test: 1,019 clips from 79 files.
- No source MIDI filename overlaps between splits. Similar musical patterns and drummers may still overlap.
- One-layer encoder and decoder, hidden size 128, embedding size 32, 183,656 parameters.
- Adam at 0.001, batch size 128, gradient clipping at 1.0, full teacher forcing, seed 42.
- CPU, four threads, 20 epochs, 88.16 seconds of training and evaluation on the recorded machine.
- Best checkpoint: epoch 19, selected by validation cross-entropy. The test set was evaluated after selection.

Exact versions and the training source commit are in [config.json](config.json). Dataset and checkpoint hashes are in [provenance.json](provenance.json). Raw epoch metrics are in [history.json](history.json).

![Training and validation curves](training_curves.png)

## Held-out results

The RNN's teacher-forced test cross-entropy is **0.7936 nats/token**, versus **1.1357** for the training-only position/tap-conditioned categorical baseline. These models have different conditioning: the RNN also observes true previous target tokens for this metric. This comparison is a predictive-loss comparison, not an isolated architecture ablation.

On fully autoregressive greedy generation, the RNN's macro instrument F1 is **0.5999**, versus **0.5669** for the baseline. Its per-instrument scores are kick **0.5040**, snare **0.5415**, and hi-hat **0.7542**. Baseline scores are kick **0.3283**, snare **0.6267**, and hi-hat **0.7459**.

The baseline wins exact drum-combination accuracy: **0.5957** versus the RNN's **0.5768**. It also wins snare F1. The RNN improves average instrument F1, mostly through kick prediction; it does not dominate every metric.

Generated non-silent steps match input tap positions on **100%** of test steps. This is consistent with the synthetic input construction, not proof that the model can expand sparse human taps into a complete arrangement. No output masking was used to enforce that agreement.

## Listen and reproduce

The first three test windows are exported in [examples](../examples), with input taps, transformed targets, and predictions as MIDI and WAV. Selection was by dataset order, not model score. [manifest.json](../examples/manifest.json) identifies the source files and exact tokens. All previews use 120 BPM and simple synthesized drum sounds; these are not recordings of the original performances.

Run the notebook for inline playback or use the generation command in the README. The committed [checkpoint](../models/best.pt) needs no training-data download for inference.

## Limits

These are quantized, fixed-length patterns with only three instrument categories. Velocities, microtiming, open/closed hi-hat differences, fills shorter than two complete bars, and other drums are not modeled. Synthetic tap inputs differ from live human tapping. Exact matching penalizes valid alternative arrangements; listening has not been scored in a formal study. Lower teacher-forced loss can coexist with weaker free-running metrics because the decoder sees its own errors during generation.

Future work should compare multiple seeds, evaluate actual human tap recordings, and test sparse-tap augmentation. Use validation data for those decisions and reserve a new held-out set if the existing test results influence the redesign.

## Attribution

Example targets are modified excerpts of Google's Groove MIDI Dataset, CC BY 4.0. Modifications: quantization, instrument reduction, velocity normalization, two-bar cropping, and synthetic rendering. Original source: https://magenta.tensorflow.org/datasets/groove. Gillick et al., *Learning to Groove with Inverse Sequence Transformations*, ICML 2019.
