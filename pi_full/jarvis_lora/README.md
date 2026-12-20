# JARVIS → Qwen2.5-0.5B LoRA

This is a separate adapter-based assistant track. It does **not** replace the π-from-scratch models or convert Qwen weights into the PI15 byte-GRU. Base model: `Qwen/Qwen2.5-0.5B-Instruct` (the instruct checkpoint corresponding to the Ollama `qwen2.5:0.5b` family).

## What this pipeline does

1. Reads the actual JARVIS repository at a pinned checkout, including its monolithic `jarvis.py` embedded module sources, README and safe documentation.
2. Builds a provenance-tagged instruction/tool-call corpus from documented and statically extracted capabilities. It excludes `.env`, credentials, WhatsApp auth/session data, user data, logs, model weights and binaries.
3. Fine-tunes with supervised LoRA (PEFT + Transformers + TRL), preserving the base model. It writes adapter weights, tokenizer and a manifest.
4. Evaluates held-out capability/tool-call examples before the adapter is considered usable.
5. Provides a constrained tool dispatcher. The model proposes a named tool and JSON arguments; only callbacks explicitly registered by the host can execute. Mutating actions must be gated by the host's confirmation policy.

## Important limitations

A LoRA adapter teaches behavior and routing patterns; it does not copy JARVIS's live integrations, credentials, network access, memory, speech engines, or Android permissions into model weights. Those remain runtime services. The included tool catalog is an interface contract, not a claim that every tool is already wired to an executor. Connect each registered callback to the corresponding existing JARVIS subsystem.

The previous `corpus/jarvis_500_line_training_dataset.txt` contains many fictional infrastructure/IoT scenarios and fabricated sensor readings. It is not treated as ground truth. This pipeline creates a fresh, source-grounded dataset and marks synthetic routing examples separately.

## Build data

From the Infinity-Pi repository root:

```bash
python pi_full/jarvis_lora/pipeline.py build-data \
  --jarvis-dir ../jarvis \
  --output pi_full/jarvis_lora/data
```

The Jarvis checkout should be the intended source revision. Record its commit SHA in the generated manifest. Review the generated JSONL and provenance before training.

## Train

GitHub-hosted standard runners are CPU-only. This repository therefore includes an opt-in CPU training workflow for a small experiment, but it may be very slow or run out of memory/time. The workflow uses one epoch, batch size 1, and a short sequence length. It is not a substitute for a proper GPU run and a completed job does not by itself prove model quality. For serious training, a CUDA GPU with at least 8 GB VRAM is preferable; the user has explicitly chosen GitHub-hosted runners only, so no external or self-hosted GPU is configured.

```bash
python -m pip install -r pi_full/jarvis_lora/requirements.txt
python pi_full/jarvis_lora/pipeline.py train \
  --data pi_full/jarvis_lora/data/train.jsonl \
  --eval-data pi_full/jarvis_lora/data/validation.jsonl \
  --output pi_full/jarvis_lora/artifacts/jarvis-qwen25-0.5b-lora \
  --epochs 3 --batch-size 2 --grad-accum 8 --max-length 1024
```

## GitHub Actions

- `.github/workflows/jarvis-dataset.yml` builds and validates the dataset on GitHub-hosted runners when the LoRA branch changes or when manually dispatched. It uploads a 14-day dataset artifact.
- `.github/workflows/jarvis-cpu-lora.yml` is manual-only and requires the CPU-limit acknowledgement input. It rebuilds the dataset, attempts a conservative CPU LoRA run, and uploads the adapter artifact for 30 days.
- Neither workflow needs a GPU secret or external runner. The JARVIS source is checked out read-only from its public `main` branch; credentials and user runtime data are not copied into the corpus.

Set `HF_TOKEN` only if the model host requires authentication. Do not put tokens in the repository.

## Runtime integration

Import `ToolDispatcher` from `tool_runtime.py`, register host-owned callbacks, and pass the catalog to the chat-completions/model adapter. The dispatcher rejects unknown tools, malformed arguments and tools without a registered executor. It never executes arbitrary Python or shell text from the model.

## Quality gates

- Inspect source provenance and remove unsupported claims.
- Keep validation examples separate from training.
- Check tool name and JSON argument exact-match accuracy.
- Test refusal/clarification on missing targets and ambiguous requests.
- Require explicit confirmation in the host application for consequential writes, messaging, deletion, purchases, or device-control actions.
- Compare base vs adapter on the same held-out set; retain the base model if the adapter regresses.
