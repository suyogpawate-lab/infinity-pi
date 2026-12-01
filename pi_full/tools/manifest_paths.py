#!/usr/bin/env python3
"""Create a streaming manifest from roots; excludes obvious temporary artifacts."""
import argparse
from pathlib import Path
from pi.learning import manifest
p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--out',default='data/manifest.jsonl');a=p.parse_args()
print(f'entries={manifest(a.roots,a.out)} -> {a.out}')
