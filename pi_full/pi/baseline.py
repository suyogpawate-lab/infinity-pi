"""Tiny streaming byte bigram baseline. Not a general LLM; useful for end-to-end tests."""
from collections import defaultdict
from pathlib import Path
import json
class ByteBigram:
 def __init__(self):self.counts=defaultdict(lambda:defaultdict(int));self.totals=defaultdict(int)
 def train_stream(self,paths):
  for path in paths:
   prev=256
   with open(path,'rb') as f:
    for block in iter(lambda:f.read(1<<16),b''):
     for b in block:self.counts[prev][b]+=1;self.totals[prev]+=1;prev=b
  return self
 def predict(self,prev=256):
  row=self.counts.get(prev,{})
  return sorted(row.items(),key=lambda x:-x[1])[:8]
 def save(self,path):
  obj={str(k):dict(v) for k,v in self.counts.items()};Path(path).write_text(json.dumps(obj),encoding='utf8')
 def load(self,path):
  obj=json.loads(Path(path).read_text());self.counts=defaultdict(lambda:defaultdict(int));self.totals=defaultdict(int)
  for k,row in obj.items():self.counts[int(k)]=defaultdict(int,{int(b):int(n) for b,n in row.items()});self.totals[int(k)]=sum(row.values())
  return self
