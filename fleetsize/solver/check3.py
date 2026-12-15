"""Exact verification of a three-type schedule and its price certificate, in pure Python."""
from .prices import _Max


def price_ok(Pt,L,w,D):
    if (type(D)!=int or D<=0 or len(w)!=len(L) or len(Pt)!=len(L) or
        any(type(i)!=int for i in w)):
        return False
    for c in (1,2,4):
        h=_Max()
        for i,p in enumerate(Pt):
            if p>>i:
                raise ValueError('Trip numbering must be topological')
            if L[i]&c:
                h.add(i,w[i]+h.get(p))
        if h.best>D:
            return False
    return True


def check(P,Pt,L,d):
    n=len(P)
    x,nxt=d['assignment'],d['next']
    if (L!=d['labels'] or len(L)!=n or len(x)!=n or len(nxt)!=n or
        any(type(i)!=int for i in x+nxt+L) or any(not 1<=i<=7 for i in L)):
        raise ValueError('Malformed instance or result')
    taken=set()
    for i,(c,j) in enumerate(zip(x,nxt)):
        if not 0<=c<=2 or not (L[i]>>c)&1:
            raise ValueError('Infeasible choice')
        if j!=-1:
            if not i<j<n or not (P[i]>>j)&1 or j in taken or x[j]!=c:
                raise ValueError('Invalid path cover')
            taken.add(j)
    for c in range(3):
        S=d['left'][c]
        if len(set(S))!=len(S) or any(not 0<=i<n or x[i]!=c for i in S):
            raise ValueError('Invalid Hall set')
        neighbors=0
        for i in S:
            neighbors|=P[i]
        active=sum(1<<i for i,v in enumerate(x) if v==c)
        deficit=len(S)-(neighbors&active).bit_count()
        count=sum(x[i]==c and nxt[i]==-1 for i in range(n))
        if deficit!=count or count!=d['costs'][c]:
            raise ValueError('Nonmatching per-type bounds')
    if n-len(taken)!=d['cost']:
        raise ValueError('Incorrect total')
    dual=d['dual']
    w,D=dual['weights'],dual['scale']
    if not price_ok(Pt,L,w,D) or sum(w)!=dual['num']:
        raise ValueError('Invalid dual price')
    lower=-((-sum(w))//D)
    if lower>d['cost'] or lower!=d['lower']:
        raise ValueError('Wrong lower bound')
    return d['cost']-lower
