# PI15 native micro neural engine

PI15 is a small CPU-only byte-level recurrent neural network with 32 tanh hidden units and 256-byte softmax output. It trains online from a file, writes a binary checkpoint, and generates text. Its initial weights are seeded by the π literal (3141592653589793) but this is **π-seeded pseudo-random initialization**, not direct indexing of π's decimal digits and not a large pretrained model.

Build on Android Termux: `cc -O3 -ffast-math -o pi15 pi15.c -lm`

Train: `./pi15 train corpus.txt 2 pi15.bin`

Generate: `printf 'prompt' | ./pi15 chat pi15.bin`

Model weights are about 70,784 bytes. Process RSS will exceed 15 MB on many operating systems; the 15 MB target is not verified. This is an experimental tiny neural model, not a general assistant. Training uses a truncated online gradient approximation and output quality is limited.
