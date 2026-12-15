"""The worst-case instances: E_l (two types) and I_{m,l} (three types), built from the forcing instances.

Instances are partial orders of trips (trip u precedes trip v if one vehicle can serve u and then v), composed of
single trips in three ways:
  series      every trip of part a precedes every trip of part b for a < b;
  parallel    no relations between different parts;
  staggered   every trip of part a precedes every trip of part b whenever b >= a + 2.
Types are bits: 1 = type 1 (A), 2 = type 2 (B), 4 = type 3.

  E(l, A, B)              the staggered sequence of 2l+1 single trips; the first allows only A, the last only B, the
                          others both.  OPT = 3 and LP = 2 + 1/l.
  forcing(A, B, w, x, e)  the forcing instance F(A, B; w, x, e): width w, budgets x + e and w - x + e feasible for the
                          relaxation, and in every assignment type A or type B contains an antichain of size w.
  I(m, l)                 three types, lists of size at most two: W = 3m - 1, LP = 3m(1 + 1/(2l)), OPT = 6m - 1.
"""
from fractions import Fraction
from math import ceil
import numpy as np


def leaf(mask): return ('leaf', mask)
def series(*parts): return ('series', list(parts))
def parallel(*parts): return ('parallel', list(parts))
def staggered(*parts): return ('staggered', list(parts))


def E(l, A, B):
    return staggered(leaf(A), *[leaf(A | B) for _ in range(2 * l - 1)], leaf(B))


def forcing(A, B, w, x, e):
    x = Fraction(x); e = Fraction(e)
    if x == 0: return parallel(*[leaf(B) for _ in range(w)])
    if x == w: return parallel(*[leaf(A) for _ in range(w)])
    if w == 1: return leaf(A | B)
    if x > Fraction(w, 2): return forcing(B, A, w, w - x, e)
    h = w // 2; g = w - h; p = min(x, Fraction(h)); M = ceil(2 * p / e); parts = []
    for j in range(M + 1):
        pj = j * p / M
        parts.append(forcing(A, B, h, pj, e / 4))
        if j < M or x < h: parts.append(forcing(A, B, g, x - pj, e / 4))
    return staggered(*parts)


def I(m, l):
    if not (m >= 1 and l > m): raise ValueError('need m >= 1 and l > m')
    Ef = Fraction(m, 2 * l); types = (1, 2, 4); blocks = []
    for Z in types:
        X, Y = [t for t in types if t != Z]
        for r in range(m):
            er = Ef if r == 0 else Ef / 2
            main = series(forcing(Z, X, 2 * m - r, m, er), forcing(Z, Y, 2 * m - r, m, er))
            if r == 0: blocks.append(main)
            else: blocks.append(parallel(main, series(forcing(X, Y, 2 * r, r, er), parallel(*[leaf(X) for _ in range(r)]), parallel(*[leaf(Y) for _ in range(r)]))))
    anchors = [parallel(*[E(l, a, b) for _ in range(m)]) for a, b in ((1, 2), (1, 4), (2, 4))]
    return series(*blocks, *anchors)


def flatten(tree):
    """Returns (labels, arcs): the list of every trip, and arcs (u, v) with u before v whose transitive closure is the
    order.  Trips are numbered in a topological order."""
    labels = []; arcs = []
    def walk(t):
        """Returns (minimal trips, maximal trips) of the part."""
        kind, x = t
        if kind == 'leaf':
            labels.append(x); i = len(labels) - 1; return [i], [i]
        parts = [walk(c) for c in x]
        if kind == 'parallel': return [i for p in parts for i in p[0]], [i for p in parts for i in p[1]]
        if kind == 'series':
            for a in range(len(parts) - 1): arcs.extend((u, v) for u in parts[a][1] for v in parts[a + 1][0])
            return parts[0][0], parts[-1][1]
        for a in range(len(parts)):                  # staggered: part a precedes parts a+2, a+3, ... (a+2 and a+3 generate them)
            for b in (a + 2, a + 3):
                if b < len(parts): arcs.extend((u, v) for u in parts[a][1] for v in parts[b][0])
        mins = parts[0][0] + (parts[1][0] if len(parts) > 1 else []); maxs = parts[-1][1] + (parts[-2][1] if len(parts) > 1 else [])
        return mins, maxs
    walk(tree)
    return np.array(labels, dtype=np.int64), np.array(arcs, dtype=np.int64).reshape(-1, 2)


def chain_model(labels, arcs, types):
    """Typed chain covers as flows: for every type, a vehicle enters at any trip, moves along arcs, and at every trip
    either serves it (if the type is allowed) or passes it; every trip is served once.  The last `types` columns are the
    budgets K_c (vehicles of type c).  Returns (A, b, cost) with cost = number of vehicles."""
    from scipy.sparse import coo_matrix
    n = len(labels); rows = []; cols = []; vals = []; nv = 0; serve = []; enter = []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)
    for c in range(types):                                       # node 2i: arrival at trip i, node 2i+1: departure
        base = 2 * n * c; ok = np.where((labels >> c) & 1)[0]; every = np.arange(n)
        for tails, heads in ((2 * ok, 2 * ok + 1), (2 * every, 2 * every + 1), (2 * arcs[:, 0] + 1, 2 * arcs[:, 1])):   # serve, pass, move
            idx = nv + np.arange(len(tails)); add(base + tails, idx, -np.ones(len(idx))); add(base + heads, idx, np.ones(len(idx))); nv += len(idx)
            if len(serve) == c: serve.append((ok, idx))
        idx = nv + np.arange(n); add(base + 2 * every, idx, np.ones(n)); enter.append(idx); nv += n          # enter before trip i
        idx = nv + np.arange(n); add(base + 2 * every + 1, idx, -np.ones(n)); nv += n                        # leave after trip i
    r0 = 2 * n * types
    for ok, idx in serve: add(r0 + ok, idx, np.ones(len(ok)))
    for c in range(types): add(np.full(n + 1, r0 + n + c), np.r_[enter[c], nv + c], np.r_[np.ones(n), -1.0])   # K_c = vehicles entering
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0 + n + types, nv + types)).tocsr()
    cost = np.zeros(nv + types); cost[nv:] = 1.0
    return A, np.concatenate([np.zeros(r0), np.ones(n), np.zeros(types)]), cost


def solve_chains(labels, arcs, types, integer=False, budgets=None, time_limit=None, solver='highs'):
    """Smallest number of vehicles (LP or integer), optionally with upper bounds on the budgets.  Returns the value,
    or None if infeasible or not solved to optimality."""
    from .network import solve
    A, b, c = chain_model(labels, arcs, types); ub = np.full(len(c), np.inf)
    if budgets is not None: ub[len(c) - types:] = [float(v) for v in budgets]
    st, val, _, _ = solve(A, b, c, integer, solver, time_limit or 0, ub=ub)
    return val if st == 0 else None


def measure(tree, types, integer=True, time_limit=None, solver='highs'):
    """W (the largest antichain, as the fleet without types), LP and, if integer, OPT of an instance."""
    labels, arcs = flatten(tree); n = len(labels)
    if len(arcs) and not (arcs[:, 0] < arcs[:, 1]).all(): raise ArithmeticError('arcs must follow the trip numbering')
    W = solve_chains(np.ones(n, dtype=np.int64), arcs, 1, solver=solver)          # a network flow: integral
    out = dict(trips=n, arcs=len(arcs), W=round(W), LP=solve_chains(labels, arcs, types, solver=solver))
    if integer:
        v = solve_chains(labels, arcs, types, integer=True, time_limit=time_limit, solver=solver); out['OPT'] = None if v is None else round(v)
    return out
