#!/usr/bin/env python3
"""Continue PI15 LoRA SFT on Apache-2.0 Smol-SmolTalk; mask prompt loss."""
import argparse,json
from pathlib import Path
import torch
from datasets import load_dataset,Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer,DataCollatorForSeq2Seq,Trainer,TrainingArguments,set_seed

def encode(messages,tok,n):
    clean=[]
    for m in messages or []:
        r=str(m.get("role","")).lower(); c=m.get("content","")
        if not isinstance(c,str) or not c.strip(): continue
        r={"human":"user","gpt":"assistant","bot":"assistant"}.get(r,r)
        if r in ("system","user","assistant"): clean.append({"role":r,"content":c.strip()})
    i=next((i for i in range(len(clean)-1,-1,-1) if clean[i]["role"]=="assistant"),None)
    if i is None or i==0 or not any(x["role"]=="user" for x in clean[:i]): return None
    try:
        p=tok.apply_chat_template(clean[:i],tokenize=True,add_generation_prompt=True)
        f=tok.apply_chat_template(clean[:i+1],tokenize=True,add_generation_prompt=False)
    except Exception: return None
    common=0
    for x,y in zip(p,f):
        if x!=y: break
        common+=1
    if common<8 or common>=len(f): return None
    target=f[common:]
    if len(target)>=n: ids=target[-n:]; labels=ids.copy()
    else:
        ctx=f[max(0,common-(n-len(target))):common]
        ids=ctx+target; labels=[-100]*len(ctx)+target
    return {"input_ids":ids,"attention_mask":[1]*len(ids),"labels":labels}

def prepare(source,tok,n,limit):
    rows=[]
    for row in source:
        x=encode(row.get("messages"),tok,n)
        if x:
            rows.append(x)
            if len(rows)>=limit: break
    return Dataset.from_list(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--adapter",required=True); p.add_argument("--out",required=True)
    p.add_argument("--dataset",default="HuggingFaceTB/smol-smoltalk")
    p.add_argument("--max-train",type=int,default=20000); p.add_argument("--max-eval",type=int,default=1500)
    p.add_argument("--epochs",type=float,default=2); p.add_argument("--seq-len",type=int,default=512)
    p.add_argument("--batch",type=int,default=2); p.add_argument("--grad-accum",type=int,default=8)
    a=p.parse_args(); set_seed(20261215)
    adapter=Path(a.adapter)
    base=json.loads((adapter.parent/"base_model.json").read_text())["base_model"]
    tok=AutoTokenizer.from_pretrained(adapter,use_fast=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    print("Loading Smol-SmolTalk train and held-out test splits",flush=True)
    tr=load_dataset(a.dataset,split="train").shuffle(seed=20261215)
    ev=load_dataset(a.dataset,split="test").shuffle(seed=20261216)
    train=prepare(tr,tok,a.seq_len,a.max_train); valid=prepare(ev,tok,a.seq_len,a.max_eval)
    if len(train)<1000 or len(valid)<100: raise SystemExit(f"Too few valid samples: {len(train)}/{len(valid)}")
    print(f"Prepared {len(train)} train and {len(valid)} evaluation conversations",flush=True)
    model=AutoModelForCausalLM.from_pretrained(base); model.config.use_cache=False
    model=PeftModel.from_pretrained(model,str(adapter),is_trainable=True)
    model.enable_input_require_grads()
    collator=DataCollatorForSeq2Seq(tokenizer=tok,model=model,padding=True,label_pad_token_id=-100,pad_to_multiple_of=8)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    args=TrainingArguments(output_dir=str(out/"checkpoints"),num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,learning_rate=5e-5,weight_decay=.01,
        warmup_ratio=.03,lr_scheduler_type="cosine",evaluation_strategy="epoch",
        save_strategy="epoch",save_total_limit=2,logging_steps=25,
        fp16=torch.cuda.is_available(),gradient_checkpointing=True,report_to="none",
        dataloader_num_workers=2,load_best_model_at_end=True,
        metric_for_best_model="eval_loss",greater_is_better=False)
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=valid,data_collator=collator)
    trainer.train()
    model.save_pretrained(out/"adapter"); tok.save_pretrained(out/"adapter")
    metrics=trainer.evaluate()
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (out/"training.json").write_text(json.dumps({"base_model":base,"dataset":a.dataset,
      "dataset_license":"Apache-2.0","method":"continued LoRA SFT; assistant-only response loss",
      "train_examples":len(train),"eval_examples":len(valid),"epochs":a.epochs,
      "sequence_length":a.seq_len,"seed":20261215},indent=2))
    print(json.dumps({"metrics":metrics,"train":len(train),"eval":len(valid)},indent=2),flush=True)
if __name__=="__main__": main()
