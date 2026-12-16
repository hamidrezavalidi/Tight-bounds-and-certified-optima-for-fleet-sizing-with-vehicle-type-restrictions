#!/usr/bin/env python3
"""Computational check of the worst-case instances (fleetsize/worst_case.py).

  E_l        OPT = 3 and LP = 2 + 1/l, for l = 1..5;
  forcing    F(A, B; w, x, e) for w <= 4, x in steps of 1/4 and e in {1/2, 1/3, 1/5} (instances with at most
             --max-forcing trips): (i) the largest antichain has w trips, (ii) the budgets x + e and w - x + e are
             feasible for the LP, (iii) no assignment keeps both types below w (an integer program with budgets
             w - 1 and w - 1 is infeasible);
  I_{1,l}    W = 2, LP = 3(1 + 1/(2l)) and OPT = 5, for l = 2..4;
  I_{2,3}    7,827 trips: W = 5 and LP = 7.  --opt-large also tries OPT = 11 by an integer program; with Gurobi on a
             32 GB machine it did not finish within 10 hours, so OPT = 11 rests on the proof.

  python experiments/check_worst_case.py --out results/worst_case.jsonl
"""
import argparse, os, time
from fractions import Fraction as Fr
import numpy as np
import _setup
from fleetsize import worst_case as wc
from fleetsize.instances import append


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--solver', default='highs', choices=('highs', 'gurobi')); ap.add_argument('--max-forcing', type=int, default=400); ap.add_argument('--opt-large', action='store_true')
    ap.add_argument('--time-limit', type=float, default=36000); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'worst_case.jsonl'))
    ap.add_argument('--parts', nargs='+', default=['E', 'forcing', 'I1', 'I23'], choices=('E', 'forcing', 'I1', 'I23'), help='which checks to run (I1 = I_{1,l}, I23 = I_{2,3})')
    a = ap.parse_args(); bad = 0; opened = 0
    def report(rec, ok, open_=False):
        nonlocal bad, opened
        rec['ok'] = bool(ok); rec['open'] = bool(open_); bad += not (ok or open_); opened += bool(open_); append(a.out, rec)
        print('OK  ' if ok else ('OPEN' if open_ else 'FAIL'), rec, flush=True)
    for l in (range(1, 6) if 'E' in a.parts else []):
        t0 = time.time(); r = wc.measure(wc.E(l, 1, 2), 2, solver=a.solver)
        report(dict(instance='E', l=l, **r, LP_expected=2 + 1 / l, seconds=round(time.time() - t0, 2)), r['OPT'] == 3 and abs(r['LP'] - (2 + 1 / l)) < 1e-7)
    t0 = time.time(); n = 0; fails = []
    for w in ((1, 2, 3, 4) if 'forcing' in a.parts else ()):
        for x in sorted({Fr(k, 4) for k in range(0, 4 * w + 1)}):
            for e in (Fr(1, 2), Fr(1, 3), Fr(1, 5)):
                labels, arcs = wc.flatten(wc.forcing(1, 2, w, x, e))
                if len(labels) > a.max_forcing: continue
                W = round(wc.solve_chains(np.ones(len(labels), dtype=np.int64), arcs, 1, solver=a.solver))
                lp = wc.solve_chains(labels, arcs, 2, budgets=(x + e, w - x + e), solver=a.solver)
                ip = wc.solve_chains(labels, arcs, 2, integer=True, budgets=(w - 1, w - 1), solver=a.solver) if w > 1 else None
                n += 1
                if not (W == w and lp is not None and ip is None): fails.append((w, str(x), str(e)))
    if 'forcing' in a.parts: report(dict(instance='forcing', checked=n, max_trips=a.max_forcing, failed=fails, seconds=round(time.time() - t0, 1)), not fails)
    for m, l in [ml for ml in ((1, 2), (1, 3), (1, 4)) if 'I1' in a.parts] + ([(2, 3)] if 'I23' in a.parts else []):
        integer = m == 1 or a.opt_large; t0 = time.time(); r = wc.measure(wc.I(m, l), 3, integer=integer, time_limit=a.time_limit, solver=a.solver); lp = 3 * m * (1 + 1 / (2 * l))
        base = r['W'] == 3 * m - 1 and abs(r['LP'] - lp) < 1e-7
        unsolved = integer and r['OPT'] is None                                  # time limit: W and LP checked, OPT not decided
        ok = base and (not integer or r['OPT'] == 6 * m - 1)
        report(dict(instance='I', m=m, l=l, **r, W_expected=3 * m - 1, LP_expected=lp, OPT_expected=6 * m - 1, seconds=round(time.time() - t0, 1)), ok, base and unsolved)
    print(('all checks passed' if not bad else '%d checks failed' % bad) + ('; %d left open: an integer program reached its time limit' % opened if opened else ''))


if __name__ == '__main__': main()
