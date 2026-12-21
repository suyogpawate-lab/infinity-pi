#!/usr/bin/env python3
"""Merge a PEFT adapter and run conservative full-parameter SFT for JARVIS."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import PeftModel

def merge(args):
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    peft = PeftModel.from_pretrained(base, args.adapter)
    merged = peft.merge_and_unload(safe_merge=True)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    merged.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
    tok = AutoTokenizer.from_pretrained(args.adapter); tok.save_pretrained(out)
    (out / "JARVIS_MODEL_MANIFEST.json").write_text(json.dumps({
        "base_model": args.base, "adapter": str(Path(args.adapter).resolve()),
        "operation": "PEFT merge_and_unload", "weights_are_full": True,
        "note": "Merged adapter updates; this is not full-parameter fine-tuning."
    }, indent=2) + "\n")
    print(f"Merged full-weight model saved to {out}")

def full_sft(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("Full-parameter fine-tuning requires CUDA by default. Use --allow-cpu only for a deliberate, slow experiment.")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False
    ds = load_dataset("json", data_files={"train":args.train,"validation":args.validation})
    def encode(batch):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in batch["messages"]]
        enc = tok(texts, truncation=True, max_length=args.max_length, padding="max_length")
        enc["labels"] = [[t if mask else -100 for t,mask in zip(row,att)] for row,att in zip(enc["input_ids"],enc["attention_mask"])]
        return enc
    ds = ds.map(encode, batched=True, remove_columns=ds["train"].column_names)
    cfg = TrainingArguments(
        output_dir=args.output, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        warmup_ratio=0.03, weight_decay=0.01, logging_steps=10,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        bf16=(dtype==torch.bfloat16), fp16=(dtype==torch.float16),
        gradient_checkpointing=True, optim="adamw_torch",
        report_to="none", dataloader_num_workers=0
    )
    trainer = Trainer(model=model,args=cfg,train_dataset=ds["train"],eval_dataset=ds["validation"])
    trainer.train(); trainer.save_model(args.output); tok.save_pretrained(args.output)
    (Path(args.output)/"JARVIS_MODEL_MANIFEST.json").write_text(json.dumps({
        "starting_model":args.model,"operation":"full-parameter supervised fine-tuning",
        "all_model_parameters_trainable":True,"epochs":args.epochs,"learning_rate":args.lr,
        "warning":"Evaluate against the base model for capability regression before deployment."
    },indent=2)+"\n")
    print(f"Full fine-tuned model saved to {args.output}")

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest="cmd",required=True)
    m=s.add_parser("merge"); m.add_argument("--base",default="Qwen/Qwen2.5-0.5B-Instruct"); m.add_argument("--adapter",required=True); m.add_argument("--output",required=True)
    f=s.add_parser("full-sft"); f.add_argument("--model",required=True); f.add_argument("--train",required=True); f.add_argument("--validation",required=True); f.add_argument("--output",required=True); f.add_argument("--epochs",type=float,default=1); f.add_argument("--batch-size",type=int,default=1); f.add_argument("--grad-accum",type=int,default=16); f.add_argument("--max-length",type=int,default=512); f.add_argument("--lr",type=float,default=5e-6); f.add_argument("--allow-cpu",action="store_true")
    a=p.parse_args(); merge(a) if a.cmd=="merge" else full_sft(a)
if __name__=="__main__": main()
