"""The pair relaxation: one matching over links between trips that share an allowed type (the pair bound)."""
import numpy as np
from .graph import Graph


def pair(g,L):
    n=g.n
    a=g.forward.copy()
    on=np.array(L)
    for c in [1,2]:
        ok=np.packbits(np.pad(on!=3-c,(0,64*a.shape[1]-n)),bitorder='little').view(np.uint64)
        a[on==c]&=ok
    # use Graph's matching code on a new graph object
    t=Graph.__new__(Graph)
    t.n=n
    t.forward=a
    return t.certificate([0]*n)
