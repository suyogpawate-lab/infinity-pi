#!/usr/bin/env python3
"""Pairwise reward model + clipped PPO. Preference JSONL: prompt/chosen/rejected."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

def load_rows(path):
    rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    for i,r in enumerate(rows):
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ("prompt","chosen","rejected")):
            raise ValueError(f"Invalid preference row {i}; require prompt/chosen/rejected")
    if not rows: raise ValueError("Preference/prompts file is empty")
    return rows

def enc(tok,texts,dev,max_len):
    x=tok(texts,return_tensors="pt",padding=True,truncation=True,max_length=max_len)
    return {k:v.to(dev) for k,v in x.items()}

def train_reward(a):
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok=AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    dtype=torch.bfloat16 if dev.type=="cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model=AutoModelForSequenceClassification.from_pretrained(a.base,num_labels=1,torch_dtype=dtype).to(dev)
    model.config.pad_token_id=tok.pad_token_id
    rows=load_rows(a.preferences); opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    model.train()
    for ep in range(a.epochs):
        total=0.0
        for start in range(0,len(rows),a.batch):
            g=rows[start:start+a.batch]
            c=enc(tok,[x["prompt"]+"\n"+x["chosen"] for x in g],dev,a.max_length)
            r=enc(tok,[x["prompt"]+"\n"+x["rejected"] for x in g],dev,a.max_length)
            loss=-F.logsigmoid(model(**c).logits.squeeze(-1)-model(**r).logits.squeeze(-1)).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=loss.item()
        print(f"reward epoch {ep+1}: pairwise_loss={total/max(1,math.ceil(len(rows)/a.batch)):.5f}")
    Path(a.output).mkdir(parents=True,exist_ok=False); model.save_pretrained(a.output); tok.save_pretrained(a.output)
    (Path(a.output)/"REWARD_MODEL_MANIFEST.json").write_text(json.dumps({"objective":"pairwise Bradley-Terry reward model","preference_rows":len(rows),"human_review_required":True},indent=2)+"\n")

def token_logps(logits,ids,mask):
    lp=F.log_softmax(logits[:,:-1,:].float(),dim=-1)
    return lp.gather(-1,ids[:,1:].unsqueeze(-1)).squeeze(-1)*mask[:,1:]

def train_ppo(a):
    if not torch.cuda.is_available() and not a.allow_cpu: raise SystemExit("PPO is compute-intensive; CUDA required unless --allow-cpu is explicit.")
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype=torch.bfloat16 if dev.type=="cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if dev.type=="cuda" else torch.float32)
    tok=AutoTokenizer.from_pretrained(a.policy)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    policy=AutoModelForCausalLM.from_pretrained(a.policy,torch_dtype=dtype).to(dev)
    ref=AutoModelForCausalLM.from_pretrained(a.policy,torch_dtype=dtype).to(dev).eval()
    rtok=AutoTokenizer.from_pretrained(a.reward)
    if rtok.pad_token is None: rtok.pad_token=rtok.eos_token
    reward=AutoModelForSequenceClassification.from_pretrained(a.reward,torch_dtype=dtype).to(dev).eval()
    reward.config.pad_token_id=rtok.pad_token_id
    for p in ref.parameters(): p.requires_grad_(False)
    for p in reward.parameters(): p.requires_grad_(False)
    value=torch.nn.Linear(policy.config.hidden_size,1).to(device=dev,dtype=torch.float32)
    opt=torch.optim.AdamW(list(policy.parameters())+list(value.parameters()),lr=a.lr)
    rows=load_rows(a.prompts); prompts=[x["prompt"] for x in rows]; policy.train()
    for step in range(a.steps):
        start=(step*a.batch)%len(prompts); chunk=prompts[start:start+a.batch]
        if len(chunk)<a.batch: chunk+=prompts[:a.batch-len(chunk)]
        x=enc(tok,chunk,dev,a.max_prompt)
        with torch.no_grad():
            seq=policy.generate(**x,max_new_tokens=a.max_new_tokens,do_sample=True,temperature=.8,top_p=.9,pad_token_id=tok.pad_token_id)
            mask=(seq!=tok.pad_token_id).long(); pwidth=x["input_ids"].shape[1]
            rm=mask.clone(); rm[:,:pwidth]=0
            oldout=policy(seq,attention_mask=mask,output_hidden_states=True)
            oldlp=token_logps(oldout.logits,seq,rm)
            reflp=token_logps(ref(seq,attention_mask=mask).logits,seq,rm)
            oldv=value(oldout.hidden_states[-1].float()).squeeze(-1)[:,1:]*rm[:,1:]
            answers=[tok.decode(z[pwidth:],skip_special_tokens=True) for z in seq]
            rx=enc(rtok,[q+"\n"+z for q,z in zip(chunk,answers)],dev,a.max_length)
            scores=reward(**rx).logits.squeeze(-1).float()
            kl=oldlp-reflp; rewards=-a.kl_coef*kl
            lengths=rm[:,1:].sum(1).clamp(min=1)
            for i in range(len(scores)): rewards[i,int(lengths[i].item())-1]+=scores[i]
            adv=torch.zeros_like(oldv); ret=torch.zeros_like(oldv)
            for i in range(len(scores)):
                n=int(lengths[i].item()); gae=0.0; nv=0.0
                for t in reversed(range(n)):
                    d=rewards[i,t]+a.gamma*nv-oldv[i,t]
                    gae=d+a.gamma*a.gae_lambda*gae; adv[i,t]=gae; ret[i,t]=gae+oldv[i,t]; nv=oldv[i,t]
            valid=rm[:,1:].bool(); av=adv[valid]; adv=(adv-av.mean())/(av.std(unbiased=False)+1e-6)
        out=policy(seq,attention_mask=mask,output_hidden_states=True)
        newlp=token_logps(out.logits,seq,rm)
        newv=value(out.hidden_states[-1][:,1:].float()).squeeze(-1)*rm[:,1:]
        ratio=torch.exp((newlp-oldlp).clamp(-10,10))
        pl=-torch.minimum(ratio*adv,torch.clamp(ratio,1-a.clip,1+a.clip)*adv)[valid].mean()
        vl=.5*((newv-ret)[valid]**2).mean(); loss=pl+a.value_coef*vl
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(policy.parameters())+list(value.parameters()),1.0); opt.step()
        if step%10==0: print(f"ppo step={step} loss={loss.item():.4f} reward={scores.mean().item():.3f} kl={kl[valid].mean().item():.4f}")
    Path(a.output).mkdir(parents=True,exist_ok=False); policy.save_pretrained(a.output); tok.save_pretrained(a.output); torch.save(value.state_dict(),Path(a.output)/"value_head.pt")
    (Path(a.output)/"RLHF_MANIFEST.json").write_text(json.dumps({"algorithm":"clipped PPO with learned reward model and frozen-reference KL penalty","reward_model":a.reward,"policy_start":a.policy,"steps":a.steps,"kl_coef":a.kl_coef,"warning":"Experimental; evaluate reward hacking and regressions with held-out human review."},indent=2)+"\n")

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest="cmd",required=True)
    r=s.add_parser("train-reward"); r.add_argument("--base",required=True); r.add_argument("--preferences",required=True); r.add_argument("--output",required=True); r.add_argument("--epochs",type=int,default=2); r.add_argument("--batch",type=int,default=2); r.add_argument("--lr",type=float,default=1e-5); r.add_argument("--max-length",type=int,default=512)
    q=s.add_parser("ppo"); q.add_argument("--policy",required=True); q.add_argument("--reward",required=True); q.add_argument("--prompts",required=True); q.add_argument("--output",required=True); q.add_argument("--steps",type=int,default=100); q.add_argument("--batch",type=int,default=2); q.add_argument("--lr",type=float,default=1e-6); q.add_argument("--max-prompt",type=int,default=256); q.add_argument("--max-new-tokens",type=int,default=128); q.add_argument("--max-length",type=int,default=512); q.add_argument("--kl-coef",type=float,default=.05); q.add_argument("--clip",type=float,default=.2); q.add_argument("--gamma",type=float,default=1.); q.add_argument("--gae-lambda",type=float,default=.95); q.add_argument("--value-coef",type=float,default=.5); q.add_argument("--allow-cpu",action="store_true")
    a=p.parse_args(); train_reward(a) if a.cmd=="train-reward" else train_ppo(a)
if __name__=="__main__": main()
