#!/usr/bin/env python3
"""PI15 v3: small decoder-only Transformer, trained first on assistant demonstrations.

This is supervised fine-tuning on teacher-written answers, not logit-level distillation.
π training is an optional mixed objective: π text is interleaved with assistant replay.
"""
import argparse, json, math, random
from pathlib import Path
import torch
from datasets import Dataset
from tokenizers import ByteLevelBPETokenizer
from transformers import (GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments,
                          set_seed)

PI_SEED=3141592653589793

def read_texts(path):
    rows=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            obj=json.loads(line)
            text=obj.get("text")
            if not text and obj.get("messages"):
                text="\n".join(m["role"].capitalize()+": "+m["content"] for m in obj["messages"])
            if text and len(text.strip())>=30: rows.append(text.strip())
        except (ValueError,TypeError): continue
    if not rows: raise SystemExit(f"No usable examples in {path}")
    return rows

def make_tokenizer(texts, out, vocab):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    tokfile=out/"tokenizer.json"
    if not tokfile.exists():
        trainer=ByteLevelBPETokenizer()
        tmp=out/"tokenizer-training.txt"
        with tmp.open("w",encoding="utf-8") as f:
            for t in texts: f.write(t.replace("\n"," ")+"\n")
        trainer.train(files=[str(tmp)],vocab_size=vocab,min_frequency=2,
                      special_tokens=["<|pad|>","<|unk|>","<|bos|>","<|eos|>","<|user|>","<|assistant|>"])
        trainer.save(str(tokfile)); tmp.unlink(missing_ok=True)
    from tokenizers import Tokenizer
    backend=Tokenizer.from_file(str(tokfile))
    return PreTrainedTokenizerFast(tokenizer_object=backend,
        pad_token="<|pad|>",unk_token="<|unk|>",bos_token="<|bos|>",eos_token="<|eos|>",
        additional_special_tokens=["<|user|>","<|assistant|>"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/communication.jsonl")
    p.add_argument("--out",default="output/pi15-v3-communication")
    p.add_argument("--epochs",type=float,default=3)
    p.add_argument("--vocab",type=int,default=8192)
    p.add_argument("--seq-len",type=int,default=512)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--pi-digits-file",default=None)
    p.add_argument("--pi-ratio",type=float,default=0.10)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 0<=a.pi_ratio<=0.3: raise SystemExit("--pi-ratio must be between 0 and 0.3")
    set_seed(PI_SEED)
    random.seed(PI_SEED)
    torch.manual_seed(PI_SEED)
    texts=read_texts(a.data)
    if a.pi_digits_file:
        digits="".join(Path(a.pi_digits_file).read_text(encoding="utf-8").split())
        digits=digits.replace("3.","")
        if not digits or any(c not in "0123456789" for c in digits):
            raise SystemExit("π file must contain only decimal digits (optional leading 3. is accepted).")
        # Keep π as a minority auxiliary objective and retain all assistant examples.
        chunk=max(256,a.seq_len*4)
        pi_rows=["π digits: "+digits[i:i+chunk] for i in range(0,len(digits),chunk)]
        if pi_rows:
            repeats=max(1,round((len(texts)*a.pi_ratio)/(len(pi_rows)*(1-a.pi_ratio)))) if a.pi_ratio else 0
            texts += (pi_rows*repeats)[:max(1,round(len(texts)*a.pi_ratio/(1-a.pi_ratio)))]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    tok=make_tokenizer(texts,out,a.vocab)
    encoded=tok([tok.bos_token+t+tok.eos_token for t in texts],truncation=True,max_length=a.seq_len,add_special_tokens=False)
    records=[{"input_ids":ids,"attention_mask":mask} for ids,mask in zip(encoded["input_ids"],encoded["attention_mask"]) if len(ids)>=8]
    if len(records)<10: raise SystemExit("Need at least 10 usable examples; generate more teacher data.")
    random.shuffle(records)
    split=max(1,int(len(records)*0.02))
    train_ds=Dataset.from_list(records[split:])
    eval_ds=Dataset.from_list(records[:split])
    config=GPT2Config(vocab_size=len(tok),n_positions=a.seq_len,n_ctx=a.seq_len,
        n_embd=256,n_layer=6,n_head=8,activation_function="gelu_new",
        resid_pdrop=0.1,embd_pdrop=0.1,attn_pdrop=0.1,
        bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id)
    model_dir=out/"model"
    if a.resume and (model_dir/"config.json").exists():
        model=GPT2LMHeadModel.from_pretrained(str(model_dir))
    else:
        model=GPT2LMHeadModel(config) # seeded initialization; no pretrained weights imported
    collator=DataCollatorForLanguageModeling(tokenizer=tok,mlm=False)
    args=TrainingArguments(output_dir=str(out/"checkpoints"),num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,learning_rate=3e-4,
        weight_decay=0.1,warmup_ratio=0.03,lr_scheduler_type="cosine",
        max_grad_norm=1.0,evaluation_strategy="epoch",save_strategy="epoch",
        save_total_limit=2,logging_steps=25,fp16=torch.cuda.is_available(),
        report_to="none",dataloader_num_workers=2,
        gradient_checkpointing=False)
    trainer=Trainer(model=model,args=args,train_dataset=train_ds,
                    eval_dataset=eval_ds,data_collator=collator)
    trainer.train(resume_from_checkpoint=True if a.resume else None)
    trainer.save_model(str(model_dir)); tok.save_pretrained(str(model_dir))
    metrics=trainer.evaluate()
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({"parameters":sum(x.numel() for x in model.parameters()),
                      "train_examples":len(train_ds),"validation_examples":len(eval_ds),
                      "metrics":metrics,"model":str(model_dir)},indent=2))

if __name__=="__main__": main()
