"""Fixing and repair for two vehicle types.

solve(g, L) returns a schedule (one type per trip) with its fleet and an integer lower bound with a price
certificate: pair matching, progressive fixing, local improvement, price refinement, and cut-guided repair.
"""
from time import perf_counter
import numpy as np
from .fixing import fix
from .pair import pair
from .augment import improve
from .evaluate import Eval
from .weighted import Weighted
from .master import Master, refine_price
from .verify import verify


def _price(relaxation):
    S = np.zeros(len(relaxation['next']), np.int32)
    S[relaxation['left'][0]] = 1
    T = np.zeros_like(S)
    link = np.array(relaxation['next'])
    T[link[(S==1)&(link>=0)]] = 1
    if (S-T).sum() != relaxation['cost']:
        raise ArithmeticError("Inconsistent pair matching witness")
    return S,T


def _repair(g,L,initial,S,T,goal,backend,rounds,until,record,seed):
    """Separate on fractional proposals. Round and re-match to update the incumbent."""
    sep = Weighted(g)
    oracle = Eval(g)
    rng = np.random.default_rng(seed)
    best = initial['cost']
    bestx = np.array(initial['assignment'],np.int32)
    x = bestx.astype(float)
    stale = steps = 0
    w = (S-T).astype(np.int8)
    with Master(L,goal,backend) as M:
        F = M.flex
        M.add(w,0)
        M.add(w,1)
        for i in range(rounds):
            if best<=goal or perf_counter()>=until:
                break
            steps += 1
            trial = (x>=.5).astype(np.int32)
            cost,prices = oracle.cuts(trial)
            val = int(cost.sum())
            if val<best:
                best,bestx,stale = val,trial.copy(),0
                record('repair',val,i)
                if val<=goal:
                    break
            else:
                stale += 1
            if np.any((x>1e-8)&(x<1-1e-8)):
                _,planes = sep.cuts(x)
            else:
                planes = prices.astype(np.int8)
            added = sum(M.add(a,h//2) for h,a in enumerate(planes))
            # Also separate at the rounded point if fractional information stalls.
            if not added:
                for h,a in enumerate(prices):
                    M.add(a.astype(np.int8),h//2)
            penalty = None
            if i==0 or not stale or stale%20==0 or not added:
                penalty = .001*rng.uniform(.6,1.4,len(F))*(1-2*bestx[F])
            y = M.optimize(penalty,until-perf_counter())
            if y is None:
                break
            x[F] = y
        info = dict(iterations=steps,cuts=len(M.known))
    result = g.certificate(bestx)
    if result['cost']!=best:
        raise ArithmeticError("Warm and fresh matchings disagree")
    return result,info


def solve(g, L, *, warm=None, backend='gurobi', seconds=60., rounds=180, seed=1, price_hint=None):
    """Return a checked feasible assignment and integer lower bound.

    L is a vector of masks (1 = A, 2 = B, 3 = either). A warm assignment
    uses 0 for A and 1 for B. Its costs and links are always recomputed.
    An optional compact integer price_hint is verified on every possible
    monochromatic path before use. Invalid prices cannot raise the bound.
    seconds is a soft search limit, excluding graph generation. One initial
    matching and final certification always run. The 'greedy' backend omits
    all LP solves. 'highs' uses SciPy. 'gurobi' uses continuous Gurobi LPs.
    """
    t = perf_counter()
    if backend not in ('gurobi','greedy','highs'):
        raise ValueError("Expected gurobi, highs or greedy")
    if seconds<0 or not np.isfinite(seconds) or rounds<0:
        raise ValueError("Invalid search limit")
    until = t+seconds
    ll = np.asarray(L)
    if ll.shape!=(g.n,) or ll.dtype.kind not in 'iu' or not np.isin(ll,[1,2,3]).all():
        raise ValueError("Expected one nonempty binary list mask per trip")
    ll = ll.astype(np.int32)
    L = ll.tolist()
    history = []
    def record(stage,cost,iteration=None):
        history.append(dict(stage=stage,cost=int(cost),seconds=perf_counter()-t,
                            iteration=iteration))
    best = None
    if warm is not None:
        z = np.asarray(warm)
        if (z.shape!=ll.shape or z.dtype.kind not in 'iub' or
            not np.isin(z,[0,1]).all() or not np.all((ll>>z.astype(int))&1)):
            raise ValueError("Infeasible warm assignment")
        best = g.certificate(z)
        record('input',best['cost'])
    relaxation = pair(g,L)
    S,T = _price(relaxation)
    base = goal = relaxation['cost']
    dual = dict(scale=1,num=base,weights=(S-T).tolist())
    stats = dict(iterations=0,cuts=0,pair_lower=base)
    if price_hint is not None:
        from .prices import check_dual
        try:
            proposed=check_dual(g.masks(),None,L,price_hint)
        except ValueError:
            proposed=None
        stats['hint_bound']=proposed
        if proposed is not None and proposed>goal:
            goal,dual=proposed,price_hint
    if best is None or best['cost']>goal:
        d,counts,loss = fix(g,L,relaxation,seed=seed)
        stats.update(progressive=d['cost'],conflicts=counts[0],searches=counts[1],loss=loss)
        if best is None or d['cost']<best['cost']:
            best=d
            record('progressive',best['cost'])
    stats['initial_seconds'] = perf_counter()-t
    if best['cost']>goal and perf_counter()<until:
        d = improve(g,L,best['assignment'],steps=10,goal=goal,seed=seed+2,
                    seconds=max(0.,until-perf_counter()))
        if d['cost']<best['cost']:
            best=d
            record('augment',best['cost'])
    stats['after_augment'] = best['cost']
    stats['augment_seconds'] = perf_counter()-t
    if best['cost']>goal and goal==base and backend!='greedy' and perf_counter()<until:
        price = refine_price(g,L,dual['weights'],seconds=min(5.,max(.001,until-perf_counter())))
        if price is not None:
            dual = price
            goal = (price['num']+price['scale']-1)//price['scale']
    stats['bound_seconds'] = perf_counter()-t
    if best['cost']>goal and backend!='greedy' and perf_counter()<until and rounds:
        best,more = _repair(g,ll,best,S,T,goal,backend,rounds,until,record,seed-1 if seed else 0)
        stats.update(more)
    stats['search_seconds'] = perf_counter()-t
    best['labels'] = L
    if verify(g.masks(),L,best)!=best['cost'] or goal>best['cost']:
        raise ArithmeticError("Certificate mismatch")
    best.update(dual=dual,lower=goal,optimal=best['cost']==goal,history=history,
                backend=backend,seed=seed,stats=stats,seconds=perf_counter()-t)
    return best
