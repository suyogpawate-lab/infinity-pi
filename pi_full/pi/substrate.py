"""Integrated A/B/C π substrate: literal digit vectors, generated weights, addressed cache."""
import math, hashlib, json
from .pi_digits import digits

def vector(address, dim, digits_per_component=4, precision_limit=100000):
    if address<0 or dim<1: raise ValueError('address>=0 and dim>=1 required')
    raw=digits(address*digits_per_component,dim*digits_per_component,precision_limit)
    vals=[]
    for i in range(dim):
        chunk=raw[i*digits_per_component:(i+1)*digits_per_component]
        n=int(chunk or '0'); denom=10**digits_per_component-1
        # centered, bounded, deterministic π-derived signal
        vals.append((n/denom)*2-1)
    return vals

def weight(row,col,salt=0,precision_limit=100000):
    addr=(row*1315423911+col*2654435761+salt)%256
    # Route A: π-derived values; Route B: deterministic fan-in-scaled initialization.
    return vector(addr,1,8,precision_limit)[0]*math.sqrt(2/max(1,col+1))

def fingerprint(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
