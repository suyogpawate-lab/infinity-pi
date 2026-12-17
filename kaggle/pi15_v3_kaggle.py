#!/usr/bin/env python3
"""Train PI15 v3 from scratch on a streamed Hugging Face text dataset.

This is a from-scratch PyTorch implementation of the PI15 v3 computation graph.
It exports the same PI15V3A inference checkpoint layout used by pi15_v3.c.
The .pt file retains optimizer state for resumable Kaggle sessions.
"""
import argparse, os, struct, time
import numpy as np
import torch
from torch import nn
from datasets import load_dataset

V, D, C, TOK = 512, 32, 32, 128
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]

def stream_texts(dataset, config, split, skip_docs=0, max_docs=0):
    ds = load_dataset(dataset, name=config or None, split=split, streaming=True)
    seen = 0
    for row in ds:
        if seen < skip_docs:
            seen += 1
            continue
        text = row.get("text", "")
        if isinstance(text, str) and text.strip():
            yield text
        seen += 1
        if max_docs and seen >= skip_docs + max_docs:
            break

def build_vocab(args):
    vocab = list(SPECIAL)
    known = set(vocab)
    for text in stream_texts(args.dataset, args.config, args.split, max_docs=args.vocab_docs):
        for word in text.split():
            word = word[:TOK-1]
            if word and word not in known:
                vocab.append(word); known.add(word)
                if len(vocab) == V: return vocab
    return vocab

class PI15(nn.Module):
    def __init__(self, nv):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.bias = nn.Parameter(torch.zeros(D))
        self.head = nn.Linear(D, V)
        self.nv = nv
    def forward(self, ids):
        x = self.emb(ids)
        q = self.q(x[:, -1:, :])
        k, v = self.k(x), self.v(x)
        scores = torch.matmul(q, k.transpose(1, 2)) / (D ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).squeeze(1)
        h = torch.tanh(self.o(ctx) + self.bias)
        return self.head(h)[:, :self.nv]

def batches(args, vocab, skip_docs=0):
    ids = {w:i for i,w in enumerate(vocab)}
    unk = 1
    buf, batch_x, batch_y = [], [], []
    docs = 0
    for text in stream_texts(args.dataset, args.config, args.split, skip_docs=skip_docs, max_docs=args.max_docs):
        docs += 1
        words = text.split()
        seq = [ids.get(w[:TOK-1], unk) for w in words]
        for start in range(0, len(seq)-C, C):
            chunk = seq[start:start+C+1]
            if len(chunk) != C+1: continue
            batch_x.append(chunk[:-1]); batch_y.append(chunk[-1])
            if len(batch_x) >= args.batch_size:
                yield torch.tensor(batch_x, dtype=torch.long), torch.tensor(batch_y, dtype=torch.long), skip_docs+docs
                batch_x, batch_y = [], []
    if batch_x:
        yield torch.tensor(batch_x, dtype=torch.long), torch.tensor(batch_y, dtype=torch.long), skip_docs+docs

def export_c(path, model, vocab):
    def f32(x): return x.detach().cpu().contiguous().numpy().astype("<f4").tobytes()
    nv = len(vocab)
    table = bytearray(V*TOK)
    for i, word in enumerate(vocab):
        b = word.encode("utf-8")[:TOK-1]
        table[i*TOK:i*TOK+len(b)] = b
    with open(path, "wb") as f:
        f.write(b"PI15V3A\0")
        f.write(struct.pack("<i", nv))
        f.write(table)
        for x in [model.emb.weight, model.q.weight, model.k.weight,
                  model.v.weight, model.o.weight, model.head.weight[:nv],
                  model.bias, model.head.bias[:nv]]:
            f.write(f32(x) if x.ndim == 1 else f32(x))
        # C checkpoint stores full V-sized output arrays, zero-padding unused rows.
        if nv < V:
            # Rewrite output matrices in full fixed-size layout.
            pass
    # The native C format always stores full-size U and bo arrays.
    raw = bytearray(open(path, "rb").read())
    # Rebuild explicitly to keep the fixed binary layout exact.
    prefix = b"PI15V3A\0" + struct.pack("<i", nv) + bytes(table)
    U = np.zeros((V,D), dtype="<f4"); U[:nv] = model.head.weight[:nv].detach().cpu().numpy()
    bo = np.zeros(V, dtype="<f4"); bo[:nv] = model.head.bias[:nv].detach().cpu().numpy()
    arrays = [model.emb.weight, model.q.weight, model.k.weight, model.v.weight,
              model.o.weight, U, model.bias.detach().cpu().numpy(), bo]
    with open(path, "wb") as f:
        f.write(prefix)
        for x in arrays:
            if isinstance(x, torch.Tensor): x=x.detach().cpu().numpy()
            f.write(np.asarray(x, dtype="<f4").tobytes(order="C"))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="HuggingFaceFW/fineweb")
    p.add_argument("--config",default="sample-10BT")
    p.add_argument("--split",default="train")
    p.add_argument("--vocab-docs",type=int,default=20000)
    p.add_argument("--max-docs",type=int,default=100000)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--save-every",type=int,default=200)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--resume",default="")
    p.add_argument("--checkpoint",default="/kaggle/working/pi15_v3_training.pt")
    p.add_argument("--export",default="/kaggle/working/pi15_v3.bin")
    args=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:",device, "torch:",torch.__version__)
    if args.resume and os.path.exists(args.resume):
        state=torch.load(args.resume,map_location="cpu",weights_only=False)
        vocab=state["vocab"]; model=PI15(len(vocab)); model.load_state_dict(state["model"])
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
        opt.load_state_dict(state["optimizer"]); step=state["step"]; skip=state["docs_seen"]
        print("resuming step",step,"after docs",skip)
    else:
        vocab=build_vocab(args); model=PI15(len(vocab)); opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
        step=0; skip=0
        print("built vocabulary:",len(vocab))
    model.to(device); model.train()
    started=time.time(); total_tokens=0; last_docs=skip
    for xb,yb,docs_seen in batches(args,vocab,skip):
        xb,yb=xb.to(device),yb.to(device)
        opt.zero_grad(set_to_none=True)
        logits=model(xb); loss=nn.functional.cross_entropy(logits,yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        step+=1; total_tokens+=xb.numel(); last_docs=docs_seen
        if step%25==0:
            elapsed=max(time.time()-started,1e-6)
            print(f"step={step} loss={loss.item():.5f} tokens_per_sec={total_tokens/elapsed:.1f} docs_seen={last_docs}",flush=True)
        if step%args.save_every==0:
            torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),
                        "vocab":vocab,"step":step,"docs_seen":last_docs},args.checkpoint)
        if step>=args.steps: break
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),
                "vocab":vocab,"step":step,"docs_seen":last_docs},args.checkpoint)
    export_c(args.export,model,vocab)
    elapsed=max(time.time()-started,1e-6)
    print(f"FINISHED steps={step} loss={loss.item():.5f} tokens={total_tokens} "
          f"tokens_per_sec={total_tokens/elapsed:.1f} elapsed_sec={elapsed:.1f}")
    print("resume checkpoint:",args.checkpoint)
    print("native PI15 checkpoint:",args.export)

if __name__=="__main__": main()
