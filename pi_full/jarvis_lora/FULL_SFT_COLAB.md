# JARVIS full-parameter fine-tuning (Colab GPU)

This track performs actual full-parameter supervised fine-tuning (SFT), not LoRA. It starts from the user's existing merged JARVIS checkpoint so prior adapter updates are retained, trains all model parameters, masks loss on system/user prompt tokens, and saves to a new output directory.

## Run
1. Upload the existing extracted merged checkpoint directory (the one containing `config.json`, tokenizer files and `model.safetensors`) to Google Drive. Do not overwrite the original.
2. Open `pi_full/jarvis_lora/JARVIS_Full_SFT_Colab.ipynb` in Google Colab and select a GPU runtime (T4 or better).
3. Set `MODEL_DIR` in the notebook to the Drive directory containing that checkpoint.
4. Run all cells. The notebook builds a source-grounded JARVIS corpus from the JARVIS repository, adds curated identity/capability examples, trains all parameters, evaluates, and saves a separate checkpoint in Drive.

## Important
- The checkpoint must be uploaded to Drive first; this notebook does not have access to files stored only on the Android tablet.
- A T4 may be tight for full-parameter AdamW training. The script uses FP16/BF16, gradient checkpointing, batch size 1 and gradient accumulation. If CUDA OOM occurs, use a larger GPU; do not silently fall back to CPU or LoRA.
- This teaches identity, documented project knowledge, and tool-use protocols. It does not install live integrations or grant WhatsApp/Gmail/Android permissions. Those remain host-side.
- Evaluate identity, factuality, general language ability and tool-call correctness before converting to GGUF or replacing any deployed model.
