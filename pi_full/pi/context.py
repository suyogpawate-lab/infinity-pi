"""Bounded-RAM segment store; scan metadata, read only matching chunks."""
import hashlib,json,re
from pathlib import Path
class ContextStore:
 def __init__(self,root='context',segment_chars=4096):
  self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.segment_chars=max(256,segment_chars);self.idx=self.root/'index.jsonl'
 def add(self,text,source='input'):
  ids=[]
  for off in range(0,len(text),self.segment_chars):
   part=text[off:off+self.segment_chars];sid=hashlib.sha256((source+str(off)+part).encode()).hexdigest()[:20];p=self.root/(sid+'.txt');p.write_text(part,encoding='utf8')
   rec={'id':sid,'file':p.name,'source':source,'offset':off,'chars':len(part)}
   with self.idx.open('a',encoding='utf8') as f:f.write(json.dumps(rec)+'\n')
   ids.append(sid)
  return ids
 def search(self,q,limit=5):
  terms=set(re.findall(r'\w+',q.lower()));hits=[]
  if not self.idx.exists():return []
  with self.idx.open(encoding='utf8') as f:
   for line in f:
    r=json.loads(line);p=self.root/r['file']
    try:t=p.read_text(encoding='utf8')
    except OSError:continue
    score=sum(t.lower().count(term) for term in terms)
    if score:hits.append((score,r,t))
  hits.sort(key=lambda x:(-x[0],x[1]['offset']))
  return [{'score':s,'record':r,'text':t} for s,r,t in hits[:limit]]
