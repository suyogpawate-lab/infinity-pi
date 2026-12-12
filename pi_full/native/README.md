# PI15 native micro neural engine

PI15 is a small CPU-only byte-level recurrent neural network with 32 tanh hidden units and 256-byte softmax output. It trains online from a file, writes a binary checkpoint, and generates text. Its initial weights are seeded by the π literal (3141592653589793) but this is **π-seeded pseudo-random initialization**, not direct indexing of π's decimal digits and not a large pretrained model.

Build on Android Termux: `cc -O3 -ffast-math -o pi15 pi15.c -lm`

Train: `./pi15 train corpus.txt 2 pi15.bin`

Generate: `printf 'prompt' | ./pi15 chat pi15.bin`

Model weights are about 70,784 bytes. Process RSS will exceed 15 MB on many operating systems; the 15 MB target is not verified. This is an experimental tiny neural model, not a general assistant. Training uses a truncated online gradient approximation and output quality is limited.

## PI15 Language v2 (experimental upgrade)

`pi15_v2.c` is a separate successor experiment. It does not replace `pi15.c` or the legacy `pi15.bin`.

- 48 tanh hidden units; 27,184 parameters; approximately 109 KB of weights.
- π-seeded deterministic initialization (still not direct π-digit addressing).
- Truncated backpropagation through 16-byte sequences.
- Global gradient clipping and per-epoch training/validation loss.
- Versioned, atomically written checkpoints. Training resumes from an existing compatible checkpoint.
- Printable-ASCII generation with temperature and top-8 sampling.

### Build and run in Termux

From `~/pi-native-ai/pi_full/native`:

```sh
cc -O2 -std=c11 -Wall -Wextra -o pi15_v2 pi15_v2.c -lm
./pi15_v2 stats

# First run: start with 3 epochs; the checkpoint is saved after every epoch.
./pi15_v2 train ../../corpus/jarvis_500_line_training_dataset.txt 3 pi15_v2.bin

# Later runs resume from pi15_v2.bin; add more epochs.
./pi15_v2 train ../../corpus/jarvis_500_line_training_dataset.txt 3 pi15_v2.bin

# Chat and evaluate.
./pi15_v2 chat pi15_v2.bin
./pi15_v2 eval ../../corpus/jarvis_500_line_training_dataset.txt pi15_v2.bin
```

The corpus is currently only about 62.5 KB and is mostly synthetic JARVIS-style dialogue. A lower validation loss means the model predicts held-out lines better; it does not establish general language understanding. Do not expect reliable factual answers from this corpus. The next major quality improvement must come from a larger, diverse, clean, licensed text corpus and repeated held-out evaluations.

The v2 checkpoint format is incompatible with `pi15.bin`. Keep the two files separate. The old PI15 source and checkpoint are intentionally preserved.