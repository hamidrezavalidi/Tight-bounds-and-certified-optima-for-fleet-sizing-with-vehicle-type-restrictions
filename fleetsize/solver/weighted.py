"""Minimum cuts for fractional two-type assignments (cut separation at a fractional point)."""
from .graph import ct, np, addr, ptr, load


dll=load('weighted')
dll.weightnew.argtypes=[ct.c_int,ptr,ptr]
dll.weightnew.restype=ptr
dll.weightdelete.argtypes=[ptr]
dll.weightdelete.restype=None
dll.weightsolve.argtypes=[ptr,ptr,ct.c_int,ptr,ptr]
dll.weightsolve.restype=None


class Weighted:
    def __init__(self,g):
        self.g=g
        self.ptr=dll.weightnew(g.n,*addr(g.forward,g.backward))
    def __del__(self):
        if getattr(self,'ptr',None):dll.weightdelete(self.ptr)
    def cuts(self,x,D=1000000):
        if not isinstance(D,int) or not 1<=D<=2147483647 or not np.isfinite(x).all():
            raise ValueError('Bad flow scaling or nonfinite demand')
        n=self.g.n
        z=np.ascontiguousarray(np.rint(np.clip(x,0,1)*D),np.int32)
        assert z.shape==(n,) and (z>=0).all() and (z<=D).all()
        p=np.empty((4,n),np.int8)
        k=np.empty(2,np.int64)
        dll.weightsolve(self.ptr,*addr(z),D,*addr(p,k))
        for c,cap in enumerate([D-z,z]):
            assert np.all(p[2*c:2*c+2]@cap.astype(np.int64)==k[c])
        return k/D,p
