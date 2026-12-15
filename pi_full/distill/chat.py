"""Student-only chat; this does not load Qwen."""
import argparse,torch
from student import InfinityPiStudent
def main():
 p=argparse.ArgumentParser(); p.add_argument("checkpoint",nargs="?",default="artifacts/infinity_pi_2m.pt"); p.add_argument("--temperature",type=float,default=.8); p.add_argument("--max-new-tokens",type=int,default=240); a=p.parse_args()
 ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); model=InfinityPiStudent(); model.load_state_dict(ck["state_dict"]); model.eval()
 print(f"Infinity-Pi student | parameters={ck['parameters']} | Qwen runtime dependency=none"); history=""
 while True:
  try: q=input("You: ").strip()
  except (EOFError,KeyboardInterrupt): print(); break
  if q.lower() in {"/exit","/quit"}: break
  if not q: continue
  history=(history+"User: "+q+"\nAssistant: ")[-1800:]; ids=torch.tensor(list(history.encode()),dtype=torch.long).unsqueeze(0)
  with torch.no_grad():
   logits,h=model(ids); out=[]
   for _ in range(a.max_new_tokens):
    z=logits[0,-1]/max(.05,a.temperature); z=z.clone(); z[:32]=-1e9; top=torch.topk(z,min(24,z.numel())); nxt=top.indices[torch.multinomial(torch.softmax(top.values,dim=-1),1)].view(1,1)
    if nxt.item()==10: break
    out.append(nxt.item()); logits,h=model(nxt,h)
  answer=bytes(out).decode("utf-8",errors="replace").strip(); print("Infinity-Pi:",answer); history+=answer+"\n"
if __name__=="__main__": main()
