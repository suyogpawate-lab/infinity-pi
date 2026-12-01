#!/usr/bin/env python3
import sys
from pathlib import Path
size=files=0
for root in sys.argv[1:]:
 p=Path(root)
 for f in ([p] if p.is_file() else p.rglob('*')):
  if f.is_file():
   try:size+=f.stat().st_size;files+=1
   except OSError:pass
print(f'files={files} bytes={size} tebibytes={size/2**40:.6f}')
