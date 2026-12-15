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
  --out pi_full/v3/output/communication \
  --epochs 1 --resume \
  --pi-digits-file pi_digits.txt --pi-ratio 0.10
```

For a first run use a fresh output directory and omit `--resume`. Resume is for a model already saved in that output directory. The π text is a secondary next-token objective, not a source of semantic knowledge.


## Persistent chat memory and effective long context

Run the trained model interactively:

```bash
python pi_full/v3/chat_v3.py --model output/pi15-v3-communication/model
```

The chat runtime stores every user/assistant turn in a local SQLite database at
`~/.pi15-v3/memory.sqlite3` by default. It survives process restarts and new
sessions. A new session can retrieve relevant messages from older sessions,
alongside explicitly saved facts. Useful commands inside chat:

- `:remember <fact>` — save a durable fact or preference.
- `:memories` — list explicit saved facts.
- `:forget <id>` — delete one explicit saved fact.
- `:new` — start a fresh chat while retaining long-term memory.
- `:quit` — exit; messages are saved as they are exchanged.

Use `--db /path/to/memory.sqlite3` to choose another database location. Back up
that file to preserve the conversation history and saved facts. The database
stays on the machine running the chat; it is not uploaded by this runtime.

**Context-window distinction:** the Transformer still has a 512-token active
attention window by default. The SQLite store can retain far more than one
million tokens of history on disk, and retrieves relevant excerpts into each
prompt. This is persistent, retrieval-augmented context—not one million tokens
of simultaneous attention. Retrieval quality depends on the wording and the
stored content; it cannot guarantee recall of every past detail.

## Limits and scaling

The default student is a small research model, not a ChatGPT replacement. A few hundred examples are only a pipeline smoke test; meaningful language capability requires a much larger, diverse, reviewed, legally usable dataset, substantially more compute, and rigorous held-out evaluation. An 8-TB corpus should not be downloaded into a single GitHub Actions runner. Build and validate the pipeline on small shards, then stream licensed shards from durable storage with checkpoints.

## Files

- `teacher_dataset.py`: incremental teacher-data generation.
- `train_v3.py`: tokenizer, Transformer initialization, SFT and optional π/replay mixture.
- `chat_v3.py`: interactive generation with persistent SQLite history and cross-session retrieval.
- `requirements.txt`: training dependencies.
- `.github/workflows/pi15-v3-communication.yml`: cloud workflow (requires a repository secret named `TEACHER_API_KEY` or `GROQ_API_KEY`).

## GitHub Actions training

The `.github/workflows/pi15-v3-communication.yml` workflow validates the configured
Groq API key against the provider's model endpoint before installing training
dependencies or generating examples. If `TEACHER_MODEL` is set, it must be
available to that key; otherwise the workflow selects a supported available
model. The workflow then generates the requested examples, trains the student,
checks that the model and metrics exist, and uploads a compressed model artifact.
Configure `GROQ_API_KEY` (or `TEACHER_API_KEY`) as a GitHub Actions secret.


### API preflight

The training workflow validates access with a minimal `POST /chat/completions` request using the configured teacher model. It does not rely on `GET /models`, because model-list access alone is not the same as generation access.

The default teacher model is `openai/gpt-oss-120b`, which is currently listed by Groq as a supported production model. Override it with the `TEACHER_MODEL` repository variable if needed.
