"""Compact native byte-GRU student initialised from converted Qwen tensors."""
import argparse,json,random
from pathlib import Path
import torch
from torch import nn
VOCAB,EMBED,HIDDEN,LAYERS=256,96,416,2
class InfinityPiStudent(nn.Module):
 def __init__(self):
  super().__init__(); self.embedding=nn.Embedding(VOCAB,EMBED); self.recurrent=nn.GRU(EMBED,HIDDEN,LAYERS,batch_first=True); self.norm=nn.LayerNorm(HIDDEN); self.output=nn.Linear(HIDDEN,VOCAB); self.pi_initialize()
 def pi_initialize(self):
  g=torch.Generator(device="cpu").manual_seed(3141592653589793)
  with torch.no_grad():
   self.embedding.weight.uniform_(-.08,.08,generator=g)
   for name,p in self.recurrent.named_parameters():
    if "weight_ih" in name: nn.init.xavier_uniform_(p,generator=g)
    elif "weight_hh" in name: nn.init.orthogonal_(p,generator=g)
    else: p.zero_()
   self.norm.weight.fill_(1); self.norm.bias.zero_(); self.output.weight.uniform_(-.06,.06,generator=g); self.output.bias.zero_()
 def load_qwen_conversion(self,path):
  c=torch.load(path,map_location="cpu",weights_only=True)
  with torch.no_grad():
   self.embedding.weight.copy_(c["byte_embedding"])
   self.output.weight.copy_(c["byte_output"])
   self.output.bias.copy_(c["byte_output_bias"])
  print("Loaded converted Qwen embedding and LM-head tensors into PI byte layers.",flush=True)
 def forward(self,x,h=None):
  y,h=self.recurrent(self.embedding(x),h); return self.output(self.norm(y)),h
def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="distill_data/teacher.jsonl"); p.add_argument("--qwen-conversion",default="artifacts/qwen_to_pi_bytes.pt"); p.add_argument("--output",default="artifacts/infinity_pi_2m.pt"); p.add_argument("--epochs",type=int,default=5); p.add_argument("--seq-len",type=int,default=256); p.add_argument("--batch-size",type=int,default=16); p.add_argument("--steps-per-epoch",type=int,default=600); a=p.parse_args()
 torch.manual_seed(314159); random.seed(314159)
 rows=[json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]; random.shuffle(rows)
 split=max(1,int(len(rows)*.95)); tr,va=rows[:split],rows[split:] or rows[-1:]
 def enc(rs): return torch.tensor(list("\n\n".join("User: "+r["prompt"]+"\nAssistant: "+r["answer"] for r in rs).encode()),dtype=torch.long)
 train,valid=enc(tr),enc(va); model=InfinityPiStudent(); count=sum(x.numel() for x in model.parameters())
 print(f"student_parameters={count} target=2000000",flush=True)
 if not Path(a.qwen_conversion).exists(): raise FileNotFoundError("Qwen tensor conversion missing; refusing random-only training.")
 model.load_qwen_conversion(a.qwen_conversion)
 dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(dev); opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001); lossfn=nn.CrossEntropyLoss()
 def batches(data,n):
  high=max(1,len(data)-a.seq_len-1)
  for _ in range(n):
   starts=torch.randint(0,high,(a.batch_size,)); x=torch.stack([data[s:s+a.seq_len] for s in starts]).to(dev); y=torch.stack([data[s+1:s+a.seq_len+1] for s in starts]).to(dev); yield x,y
 def evaluate():
  model.eval(); vals=[]
  with torch.no_grad():
   for x,y in batches(valid,max(10,a.steps_per_epoch//20)): vals.append(lossfn(model(x)[0].reshape(-1,VOCAB),y.reshape(-1)).item())
  model.train(); return sum(vals)/len(vals)
 for ep in range(1,a.epochs+1):
  model.train(); vals=[]
  for step,(x,y) in enumerate(batches(train,a.steps_per_epoch),1):
   opt.zero_grad(set_to_none=True); z,_=model(x); loss=lossfn(z.reshape(-1,VOCAB),y.reshape(-1)); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); vals.append(loss.item())
   if step%100==0: print(f"epoch={ep} step={step} loss={sum(vals[-100:])/len(vals[-100:]):.4f}",flush=True)
  print(f"epoch={ep}/{a.epochs} train={sum(vals)/len(vals):.4f} validation={evaluate():.4f}",flush=True)
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
 torch.save({"format":"infinity-pi-byte-gru-qwen-weight-converted-v2","vocab":VOCAB,"embed":EMBED,"hidden":HIDDEN,"layers":LAYERS,"parameters":count,"teacher":"Qwen/Qwen3.5-0.8B","teacher_required_at_runtime":False,"state_dict":model.cpu().state_dict()},out)
 print(f"saved={out} bytes={out.stat().st_size}",flush=True)
if __name__=="__main__": main()
