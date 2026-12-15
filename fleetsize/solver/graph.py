"""Trips as a directed graph stored as bit vectors, and the native core: links, matchings and certificates.

Trip j can follow trip i if end_i + layover + deadhead time <= start_j (direct links, as in fleetsize.network).
"""
import ctypes as ct
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'native'


def load(name):
    """Loads one compiled library of fleetsize/native (build.cmd on Windows, build.sh elsewhere)."""
    path = ROOT / (name + '.dll' if os.name == 'nt' else 'lib' + name + '.so')
    if not path.exists():
        raise OSError('native library %s not found; build it first (build.cmd on Windows, sh build.sh elsewhere)' % path)
    return ct.CDLL(str(path))


lib=load('core')
ptr=ct.c_void_p
lib.links.argtypes=[ct.c_int,ct.c_int]+[ptr]*5+[ct.c_double,ptr,ptr]
lib.links.restype=None
lib.close_order.argtypes=[ct.c_int,ptr,ptr]
lib.close_order.restype=None
lib.certify.argtypes=[ct.c_int]+[ptr]*5


def addr(*arr):
    assert all(x.flags.c_contiguous for x in arr)
    return [x.ctypes.data for x in arr]


class Graph:
    def __init__(self,rows,closed=False,speed=25.,layover=3.):
        self.n=n=len(rows)
        self.forward=a=np.zeros((n,(n+63)//64),np.uint64)
        self.backward=b=np.zeros_like(a)
        stops=sorted({p for r in rows for p in r[2:4]})
        idx={p:i for i,p in enumerate(stops)}
        u=np.array([idx[r[2]] for r in rows],np.int32)
        v=np.array([idx[r[3]] for r in rows],np.int32)
        start=np.array([r[0] for r in rows],float)
        ready=np.array([r[1] for r in rows],float)+layover
        if (n==0 or speed<=0 or layover<0 or not (start[:-1]<=start[1:]).all()
             or not (start+1e-9<ready).all()):raise ValueError('Need sorted positive-duration rows')
        y,x=np.radians(np.array(stops,float)).T
        h=np.sin((y[None,:]-y[:,None])/2)**2+np.cos(y)[:,None]*np.cos(y)[None,:]*np.sin((x[None,:]-x[:,None])/2)**2
        travel=np.ascontiguousarray(2*6371*np.arcsin(np.sqrt(np.clip(h,0,1)))/speed*60)
        lib.links(n,len(idx),*addr(start,ready,u,v,travel),0. if closed else 1e-9,*addr(a,b))
        if closed:lib.close_order(n,*addr(a,b))
    def masks(self):
        return [int.from_bytes(r.tobytes(),'little') for r in self.forward]
    def certificate(self,x):
        x=np.ascontiguousarray(x,dtype=np.int32)
        if x.shape!=(self.n,) or not ((x==0)|(x==1)).all():raise ValueError('Expected binary assignment')
        nxt=np.empty_like(x);hall=np.empty_like(x);cost=np.empty(2,np.int32)
        total=lib.certify(self.n,*addr(self.forward,x,nxt,hall,cost))
        return dict(assignment=x.tolist(),next=nxt.tolist(),cost=total,costs=cost.tolist(),
                    left=[np.where((x==j)&(hall==1))[0].tolist() for j in range(2)])
