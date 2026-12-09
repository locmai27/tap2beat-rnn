# Design and learning guide

## 1. Define the task

An input is a fixed 32-step binary sequence. A target is a fixed 32-step sequence of integers 0–7. Bit 1 represents kick, bit 2 snare, bit 4 hi-hat. Add the active bits: 5 means kick plus hi-hat. Token 0 is real musical silence. There is no padding in this fixed-length task, so ordinary cross-entropy includes every step. BOS is token 8 in the decoder's input vocabulary only; the output vocabulary has eight classes. The fixed length also removes the need for EOS.

This is orchestration of a rhythm, not raw audio transcription. Inputs and outputs may have equal sequence lengths in a seq2seq task.

## 2. Build paired training data

Download only the MIDI archive and verify its published SHA-256. Read the official `info.csv` split assignments before creating clips. Retain 4/4 performances; use MIDI ticks rather than seconds so tempo changes cannot distort beat positions. Quantize onsets to the nearest sixteenth, merge simultaneous hits with bitwise OR, and keep complete, non-silent two-bar windows. Dropped categories include toms, ride, and crash; all hi-hat articulations and velocities are collapsed.

The source is `target > 0`: each time any retained drum plays, it becomes a tap. This teaches orchestration at existing onsets. It does not provide supervision for inventing additional accompaniment between sparse taps. Human taps may be sparser or noisier than these synthetic inputs; testing that distribution shift is future work. Do not describe a good test score as proof of live-tapping quality.

Splits are file-based, not necessarily drummer-disjoint or musically unique. Similar performances can exist across official splits. Never split neighboring windows randomly. Discarded incomplete tails and silent clips affect the final counts.

## 3. Encode and decode

A tap embedding feeds a one-layer LSTM encoder. Its final hidden and cell states initialize a one-layer LSTM decoder. At each output step, the decoder sees the previous drum token and the current tap embedding. The aligned current tap is an explicit addition to the original translation-notebook architecture, justified by the known time alignment. There is no Transformer, pretrained model, or attention layer.

During training, the previous token is the true previous drum token (teacher forcing). Inputs are shifted by one position, starting with BOS. The decoder never sees its current or future target. During generation, it consumes its own previous prediction.

## 4. Optimize

Train with Adam at 0.001, batch size 128, hidden size 128, embedding size 32, and gradient norm clipping at 1.0. Cross-entropy takes raw logits, not softmax probabilities. Use seeded Python, NumPy, PyTorch, and data-loader randomness. The recorded run uses CPU, four threads, and deterministic algorithms. Exact numeric reproducibility across PyTorch versions and hardware is not promised.

Full teacher forcing permits a vectorized decoder during training. Its drawback is exposure bias: generation sees model mistakes instead of perfect prefixes. Scheduled sampling is a possible follow-up, not part of this baseline implementation.

## 5. Select and evaluate

Select the epoch with the lowest validation cross-entropy. Evaluate the test split only after selection. Validation/test cross-entropy uses true target prefixes; hit F1 and token accuracy use fully autoregressive greedy generation. Report these separately because they answer different questions.

The baseline estimates `P(drum combination | time position, tap)` from training data only, with Laplace smoothing. This is more informative than an always-silent baseline. The learned model should be assessed against this baseline, not just against its initial random loss.

For each instrument, compute F1 from aggregated true positives, false positives, and false negatives across clips. Macro F1 averages the three instrument scores. Tap agreement measures whether generated non-silent steps agree with source taps. None of these proves musical quality: many arrangements are valid. Listen to input, target, and generated clips, including failures.

## 6. Extend deliberately

Useful next experiments: compare against an encoder without aligned tap conditioning; add realistic sparse-tap corruption; evaluate new human recordings; introduce velocity prediction; compare teacher forcing schedules; and test multiple seeds. Keep the held-out test split for final comparisons, not iterative hyperparameter selection.
