"""Fixing and repair for three vehicle types with a soft overall time limit.

quality(g, L) runs the three-type solver, then restarts, a reverse-order start and a final boundary stage, and stops
as soon as the schedule matches its certified lower bound.
"""
from time import perf_counter
import numpy as np
from .three import solve, progress, certificate, Oracle, repair, check
from .boundary import run as boundary


def quality(g,L,*,warm=None,seconds=420.,first=60.,restart=100.,reverse=120.,last=120.):
    """Three-type search with a soft total limit. Stop immediately on equal bounds."""
    t=perf_counter()
    if not np.isfinite(seconds) or seconds<0:
        raise ValueError('Expected a nonnegative finite time budget')
    L=list(map(int,L))
    end=t+seconds
    best=solve(g,L,seconds=min(first,seconds),warm=warm)
    log=[['primary',best['cost'],best['lower'],perf_counter()-t]]
    Pt=[int.from_bytes(r.tobytes(),'little') for r in g.backward]

    def accept(d,name):
        nonlocal best
        check(g.masks(),Pt,L,d)
        keep=d if d['cost']<best['cost'] else best
        bound=d if d['lower']>best['lower'] else best
        best=dict(keep,dual=bound['dual'],lower=bound['lower'])
        log.append([name,d['cost'],d['lower'],perf_counter()-t])

    for name,window in [('restart',restart),('reverse',reverse),('equality',last)]:
        start=perf_counter()
        until=min(end,start+window)
        if best['cost']==best['lower'] or start>=end:
            break
        if window<=0:
            continue
        if name=='equality':
            if best['dual']['scale']==1:
                d=boundary(until-start,1,instance=(g,L,best))
                accept(d,name)
            continue
        if name=='reverse':
            x,w=progress(g,L,79,1)
        else:
            x=best['assignment']
            if best['dual']['scale']==1:
                w=best['dual']['weights']
            else:
                _,w=progress(g,L)
        x=np.array(x,np.int32)
        oracle=Oracle(g)
        opt,_=oracle.integer(x)
        hist=[[opt,perf_counter()-start,name,0]]
        steps=cuts=0
        if opt>best['lower'] and perf_counter()<until:
            x,opt,steps,cuts=repair(g,L,x,opt,dict(pair=w),best['lower'],oracle,hist,
                                    start,until,500 if name=='restart' else 440)
        d=certificate(g,L,x)
        d.update(dual=best['dual'],lower=best['lower'],steps=steps,cuts=cuts,history=hist,
                 seconds=perf_counter()-start)
        accept(d,name)
    check(g.masks(),Pt,L,best)
    best.update(stages=log,optimal=best['lower']==best['cost'],total_seconds=perf_counter()-t)
    return best
