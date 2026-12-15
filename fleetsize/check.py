"""Independent check of a schedule and its lower-bound certificate, on the time-space network of fleetsize.network.

It shares no code with the solver in fleetsize.solver:
  - every trip must have an allowed type;
  - the fleet of each type is recomputed as a maximum flow;
  - a price certificate (integer trip prices u and a scale D) is accepted only if no vehicle path through trips that
    allow one type has total price above D, checked by a longest-path computation for every type; then
    OPT >= ceil(sum(u) / D);
  - if that leaves a gap, two simple certificates of the same kind are tried: price 1 on a largest set of pairwise
    incompatible trips (a peak set) of the trips restricted to each single type, and of each class of the schedule.
A schedule is verified optimal if its recomputed fleet equals the verified lower bound.
"""
import numpy as np
from .network import fleet_of, fleet_and_peak


def max_path_price(g, times, eligible, u):
    """Largest total price of a vehicle path that serves only eligible trips (longest path on the network)."""
    N = g['N']; order = np.argsort(times, kind='stable'); rank = np.empty(N, np.int64); rank[order] = np.arange(N); el = np.where(eligible)[0]
    tails = np.concatenate([g['wait'][0], g['dead'][0], g['trip'][0][el]]); heads = np.concatenate([g['wait'][1], g['dead'][1], g['trip'][1][el]])
    add = np.concatenate([np.zeros(len(g['wait'][0]) + len(g['dead'][0])), u[el].astype(float)])
    if not (rank[tails] < rank[heads]).all(): raise ArithmeticError('network arcs must go forward in time')
    o = np.argsort(rank[heads], kind='stable'); tails, add = tails[o], add[o]; start = np.searchsorted(rank[heads][o], np.arange(N + 1)); best = np.zeros(N); worst = -np.inf
    for r in range(N):                                    # nodes in time order; best >= 0 stands for 'start a new path here'
        lo, hi = start[r], start[r + 1]
        if hi > lo:
            m = (best[tails[lo:hi]] + add[lo:hi]).max(); worst = max(worst, m); best[order[r]] = max(0.0, m)
    return float(worst)


def check(g, times, L, types, sol):
    """Checks a solution dictionary with 'assignment' (type per trip) and optionally 'dual' (dict with integer
    'weights' and 'scale').  Returns a dictionary of check results."""
    x = np.asarray(sol['assignment'], dtype=np.int64); n = g['n']; r = {}
    r['allowed'] = bool(len(x) == n and ((x >= 0) & (x < types)).all() and ((L >> x) & 1).all())
    fleets = [int(fleet_of(g, np.where(x == c)[0])) for c in range(types)]; r['check_fleets'] = fleets; r['check_cost'] = int(sum(fleets))
    du = sol.get('dual')
    if du and du.get('weights') is not None:
        u = np.asarray(du['weights'], dtype=np.int64); D = int(du['scale']); mx = [max_path_price(g, times, ((L >> c) & 1) == 1, u) for c in range(types)]
        r['price_scale'] = D; r['price_sum'] = int(u.sum()); r['price_max_path'] = mx; r['price_valid'] = bool(len(u) == n and max(mx) <= D + 1e-9)
        r['check_lower'] = int(-(-int(u.sum()) // D)) if r['price_valid'] else None
    else: r['price_valid'] = False; r['check_lower'] = None
    r['solver_lower_verified'] = r['check_lower']
    if r['allowed'] and (r['check_lower'] is None or r['check_lower'] < r['check_cost']):
        for name, groups in (('forced', [np.where(L == (1 << c))[0] for c in range(types)]), ('classes', [np.where(x == c)[0] for c in range(types)])):
            u = np.zeros(n, dtype=np.int64)
            for mem in groups:
                if len(mem): u[fleet_and_peak(g, mem)[1]] += 1
            ok = max(max_path_price(g, times, ((L >> c) & 1) == 1, u) for c in range(types)) <= 1 + 1e-9
            r['extra_' + name] = int(u.sum()) if ok else None
            if ok and (r['check_lower'] is None or int(u.sum()) > r['check_lower']): r['check_lower'] = int(u.sum()); r['check_lower_source'] = name
    r['verified_optimal'] = bool(r['allowed'] and r['check_lower'] is not None and r['check_lower'] == r['check_cost'])
    return r
