"""Auditable feedback ledger. Does not claim to train unless trainer is invoked."""
import json,time
from pathlib import Path

def record(path,prompt,chosen,rejected,source='human',verified=False):
 if not all(x.strip() for x in (prompt,chosen,rejected)):raise ValueError('all fields required')
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);r={'prompt':prompt,'chosen':chosen,'rejected':rejected,'source':source,'verified':bool(verified),'time':time.time()}
 with p.open('a',encoding='utf8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 return r

def audit(path):
 p=Path(path);total=verified=0
 if p.exists():
  with p.open(encoding='utf8') as f:
   for l in f:total+=1;verified+=bool(json.loads(l).get('verified'))
 return {'pairs':total,'verified':verified,'unverified':total-verified}
