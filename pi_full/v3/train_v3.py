#!/usr/bin/env python3
"""Fine-tune a pretrained compact instruction model with LoRA.

This deliberately starts from an instruction-tuned checkpoint instead of random
weights. It saves a small adapter and tokenizer; the base model remains a
separate download.
"""
import argparse, json, random
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
    Trainer, TrainingArguments, set_seed,
)

def load_rows(path):
    rows=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            obj=json.loads(line)
            messages=obj.get("messages")
            if messages and len(messages)>=2:
                rows.append(messages)
            elif obj.get("text"):
                rows.append([{"role":"user","content":obj["text"]}])
        except (ValueError,TypeError):
            continue
    if len(rows)<20:
        raise SystemExit(f"Only {len(rows)} usable examples; need at least 20.")
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--base-model",default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--epochs",type=float,default=3)
    p.add_argument("--seq-len",type=int,default=512)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--learning-rate",type=float,default=1e-4)
    a=p.parse_args()
    set_seed(314159265)
    rows=load_rows(a.data)
    random.Random(314159265).shuffle(rows)
    split=max(1,int(len(rows)*0.05))
    train_rows,eval_rows=rows[split:],rows[:split]

    tok=AutoTokenizer.from_pretrained(a.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token=tok.eos_token
    def encode(batch):
        texts=[]
        for messages in batch["messages"]:
            try:
                texts.append(tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False))
            except Exception:
                texts.append("\n".join(m["role"].capitalize()+": "+m["content"] for m in messages))
        return tok(texts,truncation=True,max_length=a.seq_len)
    train_ds=Dataset.from_dict({"messages":train_rows}).map(encode,batched=True,remove_columns=["messages"])
    eval_ds=Dataset.from_dict({"messages":eval_rows}).map(encode,batched=True,remove_columns=["messages"])

    model=AutoModelForCausalLM.from_pretrained(a.base_model)
    model.config.use_cache=False
    candidates={"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
    found=sorted({name.rsplit(".",1)[-1] for name,_ in model.named_modules()} & candidates)
    if not found:
        raise SystemExit("Could not identify supported attention/MLP projection modules for LoRA.")
    config=LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,
                      lora_dropout=0.05,target_modules=found,
                      bias="none")
    model=get_peft_model(model,config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    collator=DataCollatorForLanguageModeling(tokenizer=tok,mlm=False)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    args=TrainingArguments(
        output_dir=str(out/"checkpoints"),num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,learning_rate=a.learning_rate,
        weight_decay=0.01,warmup_ratio=0.05,lr_scheduler_type="cosine",
        evaluation_strategy="epoch",save_strategy="epoch",save_total_limit=2,
        logging_steps=10,fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,report_to="none",dataloader_num_workers=2,
        load_best_model_at_end=True,metric_for_best_model="eval_loss",
        greater_is_better=False
    )
    trainer=Trainer(model=model,args=args,train_dataset=train_ds,
                    eval_dataset=eval_ds,data_collator=collator)
    trainer.train()
    adapter=out/"adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    metrics=trainer.evaluate()
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    (out/"base_model.json").write_text(json.dumps({
        "base_model":a.base_model,"method":"LoRA supervised fine-tuning",
        "epochs":a.epochs,"examples":len(rows),"sequence_length":a.seq_len,
        "trainable_modules":found
    },indent=2),encoding="utf-8")
    print(json.dumps({"base_model":a.base_model,"examples":len(rows),
        "train_examples":len(train_ds),"validation_examples":len(eval_ds),
        "metrics":metrics,"adapter":str(adapter)},indent=2))

if __name__=="__main__":
    main()
