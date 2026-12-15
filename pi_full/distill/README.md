# Infinity-Pi teacher distillation

Qwen3.5-0.8B is used only to generate training demonstrations. The student is a separate π-seeded byte-level two-layer GRU with 1,814,464 trainable parameters, a 256-byte vocabulary, 96-dimensional embedding and 416 hidden units. It has its own checkpoint and does not load Qwen weights, tokenizer or runtime.

Run from this directory: install PyTorch and the latest Transformers from the Hugging Face GitHub main branch, plus accelerate and sentencepiece. Then run teacher_generate.py, student.py and chat.py in that order. Teacher generation needs a high-memory training runner and is not intended for the original low-RAM Android tablet. Student inference loads only the student checkpoint and PyTorch.

This first pass transfers demonstrated text behaviour through teacher-generated examples and next-byte supervised learning. It is not exact token-logit-to-byte probability distillation. That requires a separate cross-tokenizer probability projection. The 1.8M student cannot retain all information in an 800M teacher; this is a measurable baseline, not a claim of parity or general intelligence. Original PI15 binary checkpoints remain untouched.
