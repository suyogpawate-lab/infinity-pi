"""Generate literal decimal digits of pi with Chudnovsky; modest precision only."""
from decimal import Decimal, localcontext

def compute_pi(precision: int) -> str:
    if precision < 1: raise ValueError('precision must be >=1')
    with localcontext() as ctx:
        ctx.prec = precision + 12
        C = Decimal(426880) * Decimal(10005).sqrt()
        M,L,X,K = 1,13591409,1,6
        S = Decimal(L)
        for i in range(1, precision//14+2):
            M = (M * (K**3-16*K)) // (i**3)
            L += 545140134
            X *= -262537412640768000
            S += Decimal(M*L)/Decimal(X)
            K += 12
        p=C/S
        return format(p, f'.{precision}f')

def digits(start: int, count: int, precision_limit: int=100000):
    """Digits after decimal point; indices start at 0. Explicit precision cap."""
    if start < 0 or count < 0 or start+count > precision_limit: raise ValueError('requested range exceeds configured precision cap')
    if start+count==0:return ''
    s=compute_pi(start+count+2).split('.')[1]
    return s[start:start+count]
