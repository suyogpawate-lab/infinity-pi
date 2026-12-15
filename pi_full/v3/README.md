# PI15 v3 — native from-scratch training track

**This project is not SmolLM, Llama, GPT, or a LoRA adapter.** The native PI15 track trains its own weights from random initialization using the repository's C implementation.

## Actual model used

The current native training baseline is `pi_full/native/pi15_v2.c`:

- Byte-level vocabulary: 256 values.
- Recurrent neural network: 48 tanh hidden units.
- 27,184 trainable parameters.
- π-seeded deterministic pseudo-random initialization.
- Truncated backpropagation through time with 16-byte windows.
- Softmax next-byte prediction, gradient clipping, and per-epoch checkpointing.
- Checkpoint format: native `PI15V2` binary weights.

The initialization is seeded with the π literal; it does not yet directly index π digits as weights. This is a genuine from-scratch model, but a small experimental RNN—not a transformer and not a ChatGPT-equivalent system.

## Training data

`.github/scripts/pi15_teacher_fallback.py` and `.github/scripts/pi15_curriculum_extra.py` contain original ChatGPT-authored STEM, programming, reasoning, and communication examples. The dataset builder creates a plain-text next-byte-prediction corpus for the C model. It does not tokenize messages with a pretrained tokenizer.

The current authored seed has 79 distinct topic-answer pairs and five prompt framings per pair (395 lines). Those framings add wording variety, not 395 independent facts. This is a useful smoke-test curriculum, not a truly massive corpus. A larger independently authored and carefully validated corpus is needed for meaningful language capability.

## GitHub Actions

The workflow compiles `pi15_v2.c`, creates the plain-text corpus, initializes a fresh native checkpoint, trains for the configured epochs, and uploads the binary checkpoint and corpus. It does not download pretrained weights and does not call Gemini or another teacher API.

## Local Termux commands

From `pi_full/native`:

```sh
cc -O2 -std=c11 -Wall -Wextra -o pi15_v2 pi15_v2.c -lm
./pi15_v2 stats
./pi15_v2 train ../../v3/data/pi15_from_scratch.txt 3 pi15_from_scratch.bin
./pi15_v2 chat pi15_from_scratch.bin
```

Keep this checkpoint separate from `pi15_v2.bin` and the original `pi15.bin`; the training workflow creates a fresh model rather than silently resuming or overwriting a user's existing weights.

## Important limitations

A byte-level RNN with 27k parameters and a few hundred examples will not learn broad language competence. It may learn local character patterns and fragments of the training format, but fluent, reliable dialogue requires a much larger architecture and far more diverse data. We should measure held-out loss and generated samples rather than claim success from a completed workflow alone.
