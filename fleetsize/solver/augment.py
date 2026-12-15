"""Local improvement of a two-type assignment by single type changes with augmenting-path repair."""
import ctypes as ct
import numpy as np
from .graph import lib, ptr, addr


lib.improve.argtypes=[ct.c_int]+[ptr]*4+[ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.c_int]


def improve(g,L,x,seed=0,steps=100,seconds=5.,goal=0,trace=0):
    LL=np.ascontiguousarray(L,dtype=np.int32)
    X=np.array(x,dtype=np.int32,copy=True)
    if (X.shape!= (g.n,) or X.shape!=LL.shape or not ((X>=0)&(X<=1)&(LL>=1)&(LL<=3)&((LL>>X)&1==1)).all()):
        raise ValueError('Bad labels/assignment')
    cost=lib.improve(g.n,*addr(g.forward,g.backward,LL,X),seed,steps,seconds,goal,trace)
    d=g.certificate(X)
    assert cost==d['cost'] and (((LL>>X)&1)==1).all()
    d['labels']=LL.tolist()
    return d
