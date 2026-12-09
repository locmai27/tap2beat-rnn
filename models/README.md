# Checkpoint

`best.pt` contains the state dictionary and architecture configuration for the 183,656-parameter LSTM encoder–decoder. Load it through `tap2beat.train.load_model`, which uses PyTorch's weights-only loader and CPU mapping.

Training: Groove MIDI Dataset, official training split after 4/4 filtering and two-bar cropping; 20 epochs with seed 42. Epoch 19 was selected using validation cross-entropy. See [the experiment report](../reports/results.md) for measured results and limitations, [configuration](../reports/config.json) for versions and source commit, and [provenance](../reports/provenance.json) for the checkpoint hash.

Inputs are binary tap sequences of length 32. Output tokens 0–7 encode kick, snare, and hi-hat combinations. The model does not transcribe audio, predict expressive timing, or guarantee musical quality on real human tapping. It was trained on synthetic taps derived from the union of target onsets.

Source data: Groove MIDI Dataset, Google LLC, CC BY 4.0; Gillick et al., *Learning to Groove with Inverse Sequence Transformations*, ICML 2019. https://magenta.tensorflow.org/datasets/groove
