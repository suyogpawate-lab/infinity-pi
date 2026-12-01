"""Streaming corpus manifest and optional preference-training hooks."""
import hashlib,json
from pathlib import Path

def manifest(paths,out):
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);count=0
 with out.open('w',encoding='utf8') as f:
  for path in paths:
   p=Path(path)
   for file in ([p] if p.is_file() else p.rglob('*')):
    if not file.is_file():continue
    try:
     h=hashlib.sha256();size=0
     with file.open('rb') as src:
      for b in iter(lambda:src.read(1024*1024),b''):size+=len(b);h.update(b)
     f.write(json.dumps({'path':str(file),'bytes':size,'sha256':h.hexdigest()})+'\n');count+=1
    except OSError:pass
 return count

def iter_text(paths,chunk_bytes=1<<20):
 """Streaming iterator; never materializes entire dataset."""
 for p in paths:
  with open(p,'rb') as f:
   while True:
    b=f.read(chunk_bytes)
    if not b:break
    yield p,b.decode('utf8',errors='replace')
