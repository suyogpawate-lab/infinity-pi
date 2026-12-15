# PI15 v3 — communication-first Transformer

PI15 v3 is a new experimental model path. It does not overwrite `pi15`, `pi15_v2`, or their checkpoints.

## Training design

1. **Teacher examples:** `teacher_dataset.py` asks an OpenAI-compatible chat-completions API to create assistant-style demonstrations. Each sample is written incrementally to JSONL, so a stopped run can resume without duplicating completed IDs.
2. **Student from scratch:** `train_v3.py` trains a decoder-only GPT-2-style Transformer (6 layers, 8 attention heads, 256-dimensional hidden state, 512-token context by default). Initialization is deterministic and seeded with the π integer. A ByteLevel BPE tokenizer is trained on the examples.
3. **π auxiliary phase:** pass `--pi-digits-file` to interleave π-digit chunks with the assistant examples. Assistant replay remains in the mixture to reduce forgetting. Keep the π ratio low initially (10%). Pure π-only training is not recommended for a conversational model.

Teacher-generated examples provide **supervised fine-tuning**, not true logit-level knowledge distillation. True distillation would require access to teacher probability distributions/logits. The student is trained from random π-seeded initialization; it does not inherit the teacher's weights or full capabilities.

## Local setup

Python 3.10+ is recommended. For a CUDA training machine:

```bash
python -m pip install -r pi_full/v3/requirements.txt
export TEACHER_API_KEY="your-provider-key"
python pi_full/v3/teacher_dataset.py --count 500 --out pi_full/v3/data/communication.jsonl
python pi_full/v3/train_v3.py --data pi_full/v3/data/communication.jsonl --out pi_full/v3/output/communication --epochs 3
```

For Groq, defaults are `TEACHER_BASE_URL=https://api.groq.com/openai/v1` and `TEACHER_MODEL=llama-3.3-70b-versatile`. Override these environment variables for another compatible provider. Never commit API keys or generated private data.

## π phase

Put a digits-only π decimal file at a local path and run:

```bash
python pi_full/v3/train_v3.py \
  --data pi_full/v3/data/communication.jsonl \
  --out pi_full/v3/output/communication-pi \
  --epochs 1 --resume \
  --pi-digits-file pi_digits.txt --pi-ratio 0.10
```

For a first run use a fresh output directory and omit `--resume`. Resume is for a model already saved in that output directory. The π text is a secondary next-token objective, not a source of semantic knowledge.

## Limits and scaling

The default student is a small research model, not a ChatGPT replacement. A few hundred examples are only a pipeline smoke test; meaningful language capability requires a much larger, diverse, reviewed, legally usable dataset, substantially more compute, and rigorous held-out evaluation. An 8-TB corpus should not be downloaded into a single GitHub Actions runner. Build and validate the pipeline on small shards, then stream licensed shards from durable storage with checkpoints.

## Files

- `teacher_dataset.py`: incremental teacher-data generation.
- `train_v3.py`: tokenizer, Transformer initialization, SFT and optional π/replay mixture.
- `requirements.txt`: training dependencies.
- `.github/workflows/pi15-v3-communication.yml`: cloud workflow (requires a repository secret named `TEACHER_API_KEY` or `GROQ_API_KEY`).
