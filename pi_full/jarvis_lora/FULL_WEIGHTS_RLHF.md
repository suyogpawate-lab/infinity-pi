# JARVIS full-weight training and RLHF

This track merges the existing Qwen2.5-0.5B JARVIS adapter into full weights, optionally performs full-parameter supervised fine-tuning, and provides a reward-model + PPO RLHF path.

## Preserve source checkpoints

Never overwrite the base model or adapter. Each command writes to a new output directory. Keep base, adapter, merged model, full-SFT model, reward model and PPO policy separately.

## 1. Merge adapter into raw model weights

    python -m pip install -r pi_full/jarvis_lora/requirements.txt
    python pi_full/jarvis_lora/full_weights.py merge --base Qwen/Qwen2.5-0.5B-Instruct --adapter /path/to/extracted/adapter --output artifacts/jarvis-qwen25-merged

This produces ordinary Transformers weights. Merging is not full fine-tuning.

## 2. Full-parameter supervised fine-tuning

Use CUDA with sufficient memory for weights, gradients and optimizer states. 8 GB VRAM is a practical minimum target, not a guarantee. Standard GitHub-hosted CPU runners and the Android tablet are not suitable for this stage.

    python pi_full/jarvis_lora/full_weights.py full-sft --model artifacts/jarvis-qwen25-merged --train pi_full/jarvis_lora/data/train.jsonl --validation pi_full/jarvis_lora/data/validation.jsonl --output artifacts/jarvis-qwen25-full-sft --epochs 1 --batch-size 1 --grad-accum 16 --max-length 512 --lr 5e-6

CPU full-SFT is refused unless --allow-cpu is explicitly supplied. Compare against earlier checkpoints to detect catastrophic forgetting.

## 3. Collect human preference data

Create preferences.jsonl, one JSON object per line:

    {"prompt":"How should JARVIS respond when a service is offline?","chosen":"Report the observed offline status and offer a safe diagnostic.","rejected":"Claim the service is running without evidence."}

Chosen/rejected answers must be genuinely reviewed and ranked by a human. Do not create both sides synthetically and call that human feedback. Cover factual accuracy, uncertainty, tool-result honesty, instruction following, privacy, safe refusals and recovery.

## 4. Train a reward model

    python pi_full/jarvis_lora/rlhf.py train-reward --base artifacts/jarvis-qwen25-full-sft --preferences preferences.jsonl --output artifacts/jarvis-reward-model --epochs 2 --batch 2

This trains a scalar reward model with pairwise Bradley-Terry loss.

## 5. PPO policy optimisation (RLHF)

Prepare prompts.jsonl with prompt/chosen/rejected fields; PPO uses only prompt.

    python pi_full/jarvis_lora/rlhf.py ppo --policy artifacts/jarvis-qwen25-full-sft --reward artifacts/jarvis-reward-model --prompts prompts.jsonl --output artifacts/jarvis-qwen25-rlhf --steps 100 --batch 2

This experimental PPO implementation uses a frozen reference policy, learned reward model, KL penalty, clipped policy objective and value head. It is genuine reward-model-based RLHF, unlike DPO. It is not production-validated; inspect reward hacking and regressions with held-out human evaluation.

## Capabilities and limits

Weights can learn JARVIS identity, knowledge and tool-use patterns. They cannot contain live credentials, Android permissions, WhatsApp sessions, network access or executable integrations. Those remain host-side tools; JARVIS must validate arguments, enforce permissions and confirm consequential actions.

The existing 398-example SFT dataset is a prototype, not evidence of broad competence. No training is automatically launched by this code change. GitHub-hosted standard runners are CPU-only and unsuitable for full-weight training/PPO; use a suitable CUDA system. The tablet is an inference target after quantization, not a training machine.
