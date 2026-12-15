"""Generate demonstrations; the teacher is not part of student inference."""
import argparse,json,os,time
from pathlib import Path
import torch
from prompts import build_prompts

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
 p.add_argument("--output",default="distill_data/teacher.jsonl")
 p.add_argument("--limit",type=int,default=600)
 p.add_argument("--max-new-tokens",type=int,default=96)
 p.add_argument("--resume",action="store_true")
 a=p.parse_args()
 torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
 from transformers import AutoTokenizer,AutoModelForImageTextToText
 print("Loading Qwen3.5 teacher",flush=True)
 tok=AutoTokenizer.from_pretrained(a.model)
 model=AutoModelForImageTextToText.from_pretrained(a.model,torch_dtype=torch.float32,low_cpu_mem_usage=True)
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 model.to(device).eval()
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); done=set()
 if a.resume and out.exists():
  for line in out.read_text(encoding="utf-8").splitlines():
   try: done.add(json.loads(line)["prompt"])
   except Exception: pass
 start=time.time(); count=0
 with out.open("a" if a.resume else "w",encoding="utf-8") as f:
  for domain,prompt in build_prompts(a.limit):
   if prompt in done: continue
   # apply_chat_template(return_dict=True) returns a BatchEncoding;
   # extract its tensor before passing it to generate(input_ids=...).
   encoded=tok.apply_chat_template(
    [{"role":"user","content":prompt}],
    tokenize=True,add_generation_prompt=True,
    return_tensors="pt",return_dict=True
   )
   ids=encoded["input_ids"].to(device)
   with torch.inference_mode():
    seq=model.generate(input_ids=ids,max_new_tokens=a.max_new_tokens,
     do_sample=True,temperature=0.75,top_p=0.9,
     repetition_penalty=1.08,pad_token_id=tok.eos_token_id)
   answer=tok.decode(seq[0,ids.shape[-1]:],skip_special_tokens=True).strip()
   if not answer: continue
   f.write(json.dumps({"domain":domain,"prompt":prompt,"answer":answer},ensure_ascii=False)+"\\n"); f.flush(); count+=1
   if count%20==0: print(f"teacher examples={count} elapsed_min={(time.time()-start)/60:.1f}",flush=True)
 print(f"Teacher dataset complete: {out}; new_examples={count}",flush=True)
if __name__=="__main__": main()
