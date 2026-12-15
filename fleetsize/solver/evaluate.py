"""Exact fleets of a two-type assignment and the minimum cuts behind them (the cuts of the repair phase)."""
from .graph import lib, ptr, addr, ct, np


lib.evalnew.argtypes=[ct.c_int,ptr,ptr]
lib.evalnew.restype=ptr
lib.evaldelete.argtypes=[ptr]
lib.evaldelete.restype=None
lib.evalsolve.argtypes=[ptr]*4
lib.evalsolve.restype=None


class Eval:
    def __init__(self,g):
        self.g=g
        self.ptr=lib.evalnew(g.n,*addr(g.forward,g.backward))
    def __del__(self):
        if getattr(self,'ptr',None):lib.evaldelete(self.ptr)
    def cuts(self,x):
        n=self.g.n
        x=np.ascontiguousarray(x,dtype=np.int32)
        assert x.shape==(n,)
        p=np.empty((4,n),np.int32)
        k=np.empty(2,np.int32)
        lib.evalsolve(self.ptr,*addr(x,p,k))
        assert all(np.all(p[2*c:2*c+2,x==c].sum(axis=1)==k[c]) for c in range(2))
        return k,p
