# PI15 v3 — compact instruction-model fine-tuning

PI15 v3 now starts from the pretrained **HuggingFaceTB/SmolLM2-360M-Instruct** model and adapts it with LoRA. It no longer tries to learn language from random weights. This is a much stronger starting point for a small local assistant.

## Training pipeline

1. Gemini generates communication demonstrations and writes them incrementally to JSONL.
2. `train_v3.py` formats the conversations with the base model's chat template and fine-tunes LoRA adapters.
3. The workflow evaluates the adapter, packages the adapter/tokenizer/metrics, and uploads a GitHub Actions artifact.

The trained artifact is an **adapter**, not a standalone model. At inference time it is loaded on top of the matching base model. The base model remains separately downloadable from Hugging Face.

## Start training

Configure the GitHub Actions secret `GEMINI_API_KEY`. The workflow validates the key and selects a model that supports `generateContent`. Optional repository variable `GEMINI_MODEL` overrides automatic model selection.

The workflow defaults to 500 teacher examples and 3 epochs. These settings are a first fine-tuning run, not enough to create a ChatGPT-equivalent model. More varied, reviewed data and repeated held-out evaluation will be needed.

## Local training

Python 3.10+ is recommended. A CUDA training machine is preferable, although CPU training is supported.

```bash
python -m pip install -r pi_full/v3/requirements.txt
export GEMINI_API_KEY="your-gemini-api-key"
python pi_full/v3/teacher_dataset.py --count 500 --out pi_full/v3/data/communication.jsonl
python pi_full/v3/train_v3.py \
  --data pi_full/v3/data/communication.jsonl \
  --out output/pi15-v3-instruct \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --epochs 3
```

## Chat with the adapter

After downloading/extracting the adapter artifact and installing the requirements:

```bash
python pi_full/v3/chat_v3.py \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --adapter output/pi15-v3-instruct/adapter
```

Chat history and explicitly saved facts are stored locally in SQLite at `~/.pi15-v3/memory.sqlite3`. The active model context is still bounded by the base model's context window; older history is retrieved selectively rather than attended to all at once.

Commands: `:remember <fact>`, `:memories`, `:forget <id>`, `:new`, `:quit`.

## What this model can and cannot become

SmolLM2-360M-Instruct already has language and instruction-following capability from pretraining. LoRA fine-tuning can adapt its style and improve performance on the examples, but a 360-million-parameter model cannot be expected to match GPT-6. The goal is a compact, useful assistant that can run with modest resources—not a claim of parity with a frontier model.

## π research track

π digits can be studied as a separate auxiliary experiment, but raw digits do not teach semantic knowledge or reasoning. Do not mix a large π-only objective into the assistant adapter without measuring whether it harms language performance.

## Files

- `teacher_dataset.py` — Gemini demonstration generation.
- `train_v3.py` — pretrained base-model LoRA fine-tuning.
- `chat_v3.py` — local chat with SQLite memory and LoRA adapter.
- `requirements.txt` — training/runtime dependencies.
- `.github/workflows/pi15-v3-communication.yml` — cloud training workflow.

## Workflow run management

A newer push to `pi_full/v3/` cancels an obsolete in-progress training run so the latest corrected pipeline can run without waiting behind stale dataset generation.
