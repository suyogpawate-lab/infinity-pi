"""Convert Qwen learned token embeddings and LM-head weights into PI byte layers."""
import argparse
from pathlib import Path
import torch
def main():
 p=argparse.ArgumentParser(); p.add_argument("--model",default="Qwen/Qwen3.5-0.8B"); p.add_argument("--output",default="artifacts/qwen_to_pi_bytes.pt"); a=p.parse_args()
 from transformers import AutoTokenizer,AutoModelForImageTextToText
 print("Loading Qwen weights for tensor conversion...",flush=True)
 tok=AutoTokenizer.from_pretrained(a.model)
 model=AutoModelForImageTextToText.from_pretrained(a.model,torch_dtype=torch.float32,low_cpu_mem_usage=True).cpu().eval()
 emb=model.get_input_embeddings().weight.detach().float().cpu()
 head=model.get_output_embeddings()
 outw=head.weight.detach().float().cpu() if head is not None and hasattr(head,"weight") else emb
 outb=head.bias.detach().float().cpu() if head is not None and getattr(head,"bias",None) is not None else torch.zeros(outw.shape[0])
 def aggregate(matrix,bias=None):
  sums=torch.zeros(256,matrix.shape[1]); counts=torch.zeros(256); bs=torch.zeros(256) if bias is not None else None
  for token,idx in tok.get_vocab().items():
   if idx<0 or idx>=matrix.shape[0]: continue
   try: raw=tok.decode([idx],skip_special_tokens=False,clean_up_tokenization_spaces=False).encode("utf-8")
   except Exception: continue
   if not raw: continue
   for byte in set(raw):
    sums[byte]+=matrix[idx]; counts[byte]+=1
    if bs is not None: bs[byte]+=bias[idx]
  sums/=counts.clamp_min(1).unsqueeze(1)
  if bs is not None: bs/=counts.clamp_min(1)
  return sums,counts,bs
 print("Projecting Qwen token tensors into PI byte layers...",flush=True)
 byte_in,counts,_=aggregate(emb)
 centered=byte_in-byte_in.mean(0,keepdim=True)
 _,_,vh=torch.linalg.svd(centered,full_matrices=False)
 basis=vh[:96].T.contiguous()
 byte_embedding=centered@basis
 byte_out,out_counts,byte_bias=aggregate(outw,outb)
 out_centered=byte_out-byte_out.mean(0,keepdim=True)
 _,_,out_vh=torch.linalg.svd(out_centered,full_matrices=False)
 out_basis=torch.zeros(outw.shape[1],416); k=min(256,out_vh.shape[0],416); out_basis[:,:k]=out_vh[:k].T
 byte_output=out_centered@out_basis
 result={"byte_embedding":byte_embedding.contiguous(),"byte_output":byte_output.contiguous(),"byte_output_bias":byte_bias.contiguous(),"byte_counts":counts,"output_byte_counts":out_counts,"source_model":a.model}
 path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); torch.save(result,path)
 print(f"saved={path} bytes={path.stat().st_size}; populated_bytes={(counts>0).sum().item()}/256; output_rank={k}",flush=True)
 del model
if __name__=="__main__": main()
