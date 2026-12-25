#!/usr/bin/env python3
"""Assistant-only, full-parameter SFT for Qwen-family JARVIS checkpoints."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForSeq2Seq)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--train",required=True)
    p.add_argument("--validation",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--grad-accum",type=int,default=16)
    p.add_argument("--max-length",type=int,default=768)
    p.add_argument("--lr",type=float,default=1e-6)
    p.add_argument("--cpu-threads",type=int,default=2)
    p.add_argument("--warmup-ratio",type=float,default=0.05)
    p.add_argument("--save-steps",type=int,default=100)
    args=p.parse_args()

    # GitHub-hosted standard runners are CPU-only. Keep every parameter trainable;
    # use FP32 on CPU rather than silently changing this into LoRA or quantized training.
    use_cuda = torch.cuda.is_available()
    torch.set_num_threads(max(1, args.cpu_threads))
    if not Path(args.model).exists():
        raise SystemExit(f"Model path does not exist: {args.model}")
    tok=AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_cuda else torch.float32
    model=AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    trainable=sum(x.numel() for x in model.parameters() if x.requires_grad)
    total=sum(x.numel() for x in model.parameters())
    if trainable != total:
        raise RuntimeError(f"Not full SFT: only {trainable}/{total} parameters trainable")
    raw=load_dataset("json",data_files={"train":args.train,"validation":args.validation})
    def encode(batch):
        ids_out=[]; masks_out=[]; labels_out=[]
        for msgs in batch["messages"]:
            if not msgs or msgs[-1].get("role")!="assistant":
                continue
            prefix=tok.apply_chat_template(msgs[:-1],tokenize=True,add_generation_prompt=True)
            full=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=False)
            if isinstance(prefix,dict): prefix=prefix["input_ids"]
            if isinstance(full,dict): full=full["input_ids"]
            if len(full)>args.max_length:
                # Right-truncate so the prompt prefix remains aligned with the full sequence.
                full=full[:args.max_length]
            labels=[-100]*min(len(prefix),len(full))+full[min(len(prefix),len(full)):]
            if not any(x!=-100 for x in labels): continue
            ids_out.append(full); masks_out.append([1]*len(full)); labels_out.append(labels)
        return {"input_ids":ids_out,"attention_mask":masks_out,"labels":labels_out}
    ds=raw.map(encode,batched=True,remove_columns=raw["train"].column_names)
    if len(ds["train"])<50 or len(ds["validation"])<5:
        raise SystemExit("Dataset too small after assistant-only masking; inspect the JSONL inputs.")
    collator=DataCollatorForSeq2Seq(tokenizer=tok,model=model,padding=True,label_pad_token_id=-100)
    steps=max(1,math.ceil(len(ds["train"])/(args.batch_size*args.grad_accum)))
    cfg=TrainingArguments(
        output_dir=args.output,num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,weight_decay=0.01,
        logging_steps=10,eval_strategy="epoch",save_strategy="steps",
        save_steps=args.save_steps,save_total_limit=2,
        load_best_model_at_end=False,bf16=(dtype==torch.bfloat16),
        fp16=(dtype==torch.float16),gradient_checkpointing=True,
        optim="adamw_torch",report_to="none",dataloader_num_workers=0,
        max_grad_norm=1.0
    )
    trainer=Trainer(model=model,args=cfg,train_dataset=ds["train"],
                    eval_dataset=ds["validation"],data_collator=collator)
    result=trainer.train()
    metrics=trainer.evaluate()
    trainer.save_model(args.output); tok.save_pretrained(args.output)
    manifest={
      "starting_checkpoint":str(Path(args.model).resolve()),
      "operation":"full-parameter supervised fine-tuning",
      "all_model_parameters_trainable":True,
      "trainable_parameters":trainable,"total_parameters":total,
      "epochs":args.epochs,"learning_rate":args.lr,
      "train_examples":len(ds["train"]),"validation_examples":len(ds["validation"]),
      "train_metrics":result.metrics,"evaluation_metrics":metrics,
      "warning":"Full SFT does not grant live tools, credentials, permissions or device access. Validate tool execution in the host runtime."
    }
    Path(args.output,"JARVIS_FULL_SFT_MANIFEST.json").write_text(json.dumps(manifest,indent=2,default=str)+"\n")
    print(json.dumps(manifest,indent=2,default=str))

if __name__=="__main__": main()
