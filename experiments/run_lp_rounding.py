#!/usr/bin/env python3
"""LP rounding for two types on the time-space network model: the LP bound, threshold rounding of the LP shares,
rounding guided by the LP duals, and a local search.

  LP      the LP relaxation of the two-type model (a lower bound), and the Lagrangian bound DB from its duals, which
          stays valid for inexact duals;
  ROUND   every flexible trip goes to type A if its LP share of A is at least a threshold (the two extremes, 1/2, and
          up to 12 other thresholds); the fleet of each type is then a maximum flow;
  DROUND  the same after fixing the trips whose reduced costs decide their type (complementary slackness);
  HEUR    a local search from the best rounding: move one flexible trip out of a type's peak set to the other type,
          keep the move if the fleet drops.
The run proves optimality when HEUR meets the rounded LP value.

  python experiments/run_lp_rounding.py --solver gurobi --out results/lp_rounding.jsonl
"""
import argparse, math, os, time
import numpy as np
import _setup
from fleetsize.instances import instance, done, append
from fleetsize.labels import CASES
from fleetsize.network import build, fleet_of, fleet_and_peak, model, solve, parse_params


def cost_of(g, pos, neg, zer, mask): return fleet_of(g, np.concatenate([pos, zer[mask]])) + fleet_of(g, np.concatenate([neg, zer[~mask]]))


def round_lp(g, sign, cover, x, max_thresholds=12):
    """Threshold rounding of an LP solution.  Returns (best value, best mask over the flexible trips, details)."""
    pos = np.where(sign > 0)[0]; neg = np.where(sign < 0)[0]; zer = np.where(sign == 0)[0]
    z = np.clip(np.array([x[cover[t, 0]] for t in zer]), 0.0, 1.0)           # LP share of type A on each flexible trip
    frac = (z > 1e-4) & (z < 1 - 1e-4); one_ = z >= 1 - 1e-4              # within 1e-4 of 0 or 1 counts as integral
    cands = [('up', one_ | frac), ('down', one_.copy()), ('half', z >= 0.5)]
    ths = sorted(set(round(float(v), 6) for v in z[frac]))
    if len(ths) > max_thresholds: ths = [ths[i] for i in np.linspace(0, len(ths) - 1, max_thresholds).astype(int)]
    cands += [('t%.4f' % th, z >= th) for th in ths]
    best = None; best_mask = None; vals = {}
    for name, mask in cands:
        v = cost_of(g, pos, neg, zer, mask); vals[name] = int(v)
        if best is None or v < best: best, best_mask = v, mask
    return int(best), best_mask, dict(n_flexible=int(len(zer)), n_fractional=int(frac.sum()), ROUND_up=vals['up'], ROUND_down=vals['down'], ROUND_half=vals['half'], thresholds_tried=len(cands))


def dual_info(A, b, cost, y, ub, cover, sign, eps=1e-6):
    """Reduced costs from the duals y, the Lagrangian bound DB, and the flexible trips decided by complementary slackness."""
    rc = cost - A.T.dot(y); ubv = np.full(len(cost), ub) if np.isscalar(ub) else ub
    DB = float(b.dot(y) + np.minimum(rc, 0).dot(ubv))
    zer = np.where(sign == 0)[0]; rcA = np.array([rc[cover[t, 0]] for t in zer]); rcB = np.array([rc[cover[t, 1]] for t in zer])
    toB = rcA > eps; toA = (rcB > eps) & ~toB
    return rc, DB, rcA, rcB, toA, toB


def dual_rounding(g, sign, cover, x, rcA, rcB, toA, toB, max_thresholds=12):
    """Roundings that respect the trips decided by the duals; undecided trips by LP share (thresholds) or by the
    smaller reduced cost.  Returns (best value, mask, details)."""
    pos = np.where(sign > 0)[0]; neg = np.where(sign < 0)[0]; zer = np.where(sign == 0)[0]
    z = np.clip(np.array([x[cover[t, 0]] for t in zer]), 0.0, 1.0); und = ~(toA | toB)
    base = toA.copy(); cands = []
    for name, sel in (('d_up', und), ('d_down', np.zeros_like(und)), ('d_half', und & (z >= 0.5)), ('d_rc', und & ((rcA < rcB - 1e-9) | ((np.abs(rcA - rcB) <= 1e-9) & (z >= 0.5))))):
        cands.append((name, base | sel))
    ths = sorted(set(round(float(v), 6) for v in z[und & (z > 1e-4) & (z < 1 - 1e-4)]))
    if len(ths) > max_thresholds: ths = [ths[i] for i in np.linspace(0, len(ths) - 1, max_thresholds).astype(int)]
    cands += [('d_t%.4f' % th, base | (und & (z >= th))) for th in ths]
    best = None; best_mask = None; vals = {}
    for name, mask in cands:
        v = cost_of(g, pos, neg, zer, mask); vals[name] = int(v)
        if best is None or v < best: best, best_mask, best_name = v, mask, name
    return int(best), best_mask, dict(n_decided_A=int(toA.sum()), n_decided_B=int(toB.sum()), n_undecided=int(und.sum()), DROUND_rc=vals['d_rc'], DROUND_half=vals['d_half'], DROUND_best_rule=best_name)


def improve(g, sign, cover, x, mask, value, budget_s=120.0, max_evals=400):
    """Local search after rounding: move one flexible trip out of a type's peak set to the other type and keep the
    move if the fleet drops.  Trips are tried in order of how little the LP wanted them on their side."""
    pos = np.where(sign > 0)[0]; neg = np.where(sign < 0)[0]; zer = np.where(sign == 0)[0]
    z = np.clip(np.array([x[cover[t, 0]] for t in zer]), 0.0, 1.0); where = {int(t): i for i, t in enumerate(zer)}
    mask = mask.copy(); t0 = time.time(); evals = 0; moves = 0; improved = True
    while improved and time.time() - t0 < budget_s and evals < max_evals:
        improved = False
        _, peakA = fleet_and_peak(g, np.concatenate([pos, zer[mask]])); _, peakB = fleet_and_peak(g, np.concatenate([neg, zer[~mask]]))
        cand = [(z[where[int(t)]], where[int(t)]) for t in peakA if int(t) in where] + [(1 - z[where[int(t)]], where[int(t)]) for t in peakB if int(t) in where]
        for _, i in sorted(cand):
            if time.time() - t0 >= budget_s or evals >= max_evals: break
            mask[i] = ~mask[i]; v = cost_of(g, pos, neg, zer, mask); evals += 1
            if v < value: value = v; moves += 1; improved = True; break
            mask[i] = ~mask[i]
    return int(value), mask, dict(ls_evals=evals, ls_moves=moves)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--cases', nargs='+', type=int, default=[1, 2, 3, 4, 5]); ap.add_argument('--max-trips', type=int, default=0)
    ap.add_argument('--solver', default='highs', choices=('highs', 'gurobi')); ap.add_argument('--lp-params', default='', help='Gurobi parameters for the LP, e.g. Method=2,Crossover=0')
    ap.add_argument('--ls-seconds', type=float, default=120.0, help='time budget of the local search (0 = off)'); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'lp_rounding.jsonl'))
    a = ap.parse_args()
    finished = done(a.out, lambda d: (d['city'], d['max_trips'], d['mode'], d['pA'], d['pB'], d['seed'], d['solver'], d['lp_params']))
    for city in a.cities:
        for case in a.cases:
            mode, p, q, seed = CASES[case - 1]
            if (city, a.max_trips, mode, p, q, seed, a.solver, a.lp_params) in finished: continue
            t0 = time.time(); rows, L, date, _ = instance(city, 2, 'standard', mode, p, q, seed, max_trips=a.max_trips); sign = np.where(L == 1, 1, np.where(L == 2, -1, 0))
            g = build(rows); A, b, cost, cover, pull = model(g, L, 2); ub = float(g['n'])                   # no arc ever needs more flow than the number of trips
            rec = dict(city=city, case=case, max_trips=a.max_trips, mode=mode, pA=p, pB=q, seed=seed, solver=a.solver, lp_params=a.lp_params, service_date=date,
                       n=g['n'], terminals=g['T'], nodes=g['N'], trip_arcs=g['n'], wait_arcs=int(len(g['wait'][0])), deadhead_arcs=int(len(g['dead'][0])), rows=int(A.shape[0]), columns=int(A.shape[1]), t_build=round(time.time() - t0, 2))
            t0 = time.time(); rec['W'] = fleet_of(g, np.arange(g['n'])); rec['t_width'] = round(time.time() - t0, 2)      # fleet if types are ignored
            du = {}; t0 = time.time(); st, val, _, x = solve(A, b, cost, False, a.solver, 0, None, parse_params(a.lp_params), None, ub, duals=du)
            rec.update(LP=None if val is None else round(float(val), 6), t_lp=round(time.time() - t0, 2))
            t0 = time.time(); best, mask, det = round_lp(g, sign, cover, x); bound = int(math.ceil(rec['LP'] - 1e-4))
            rec.update(det); rec.update(ROUND=best, bound=bound, t_round=round(time.time() - t0, 2))
            if du.get('y') is not None:
                t0 = time.time(); rc, DB, rcA, rcB, toA, toB = dual_info(A, b, cost, du['y'], ub, cover, sign)
                dbest, dmask, ddet = dual_rounding(g, sign, cover, x, rcA, rcB, toA, toB); rec.update(ddet)
                rec.update(DB=round(DB, 6), bound_DB=int(math.ceil(DB - 1e-6)), DROUND=dbest, t_dual=round(time.time() - t0, 2))
                bound = max(bound, rec['bound_DB']) if abs(DB - rec['LP']) < 1e-3 else rec['bound_DB']; rec['bound'] = bound
                if dbest < best: best, mask = dbest, dmask
            t0 = time.time(); heur = best
            if best > bound and a.ls_seconds > 0:
                heur, mask, d2 = improve(g, sign, cover, x, mask, best, a.ls_seconds); rec.update(d2)
            rec.update(HEUR=int(heur), gap_to_bound=int(heur - bound), t_ls=round(time.time() - t0, 2))
            append(a.out, rec)
            print('DONE', {k: rec.get(k) for k in ('city', 'case', 'n', 'W', 'LP', 'DB', 'bound', 'ROUND', 'DROUND', 'HEUR', 'gap_to_bound', 't_lp', 't_round', 't_ls')}, flush=True)


if __name__ == '__main__': main()
