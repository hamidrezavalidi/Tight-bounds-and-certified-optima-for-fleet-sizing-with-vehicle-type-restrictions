#!/usr/bin/env python3
"""The integer program of the two-type time-space network model, solved directly with a time limit (the baseline
'commercial solver alone').  Records the LP value, the best fleet, the final bound and the time of every new
incumbent.

  python experiments/run_mip.py --solver gurobi --time-limit 3600 --out results/mip.jsonl
"""
import argparse, os, time
import _setup
from fleetsize.instances import instance, done, append
from fleetsize.labels import CASES
from fleetsize.network import build, model, solve, parse_params


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--cases', nargs='+', type=int, default=[1, 2, 3, 4, 5]); ap.add_argument('--max-trips', type=int, default=0)
    ap.add_argument('--solver', default='gurobi', choices=('highs', 'gurobi')); ap.add_argument('--time-limit', type=float, default=3600); ap.add_argument('--grb-params', default='')
    ap.add_argument('--log-dir', default=None, help='folder for the Gurobi logs'); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'mip.jsonl'))
    a = ap.parse_args()
    finished = done(a.out, lambda d: (d['city'], d['max_trips'], d['mode'], d['pA'], d['pB'], d['seed'], d['solver'], d['grb_params']))
    for city in a.cities:
        for case in a.cases:
            mode, p, q, seed = CASES[case - 1]
            if (city, a.max_trips, mode, p, q, seed, a.solver, a.grb_params) in finished: continue
            t0 = time.time(); rows, L, date, _ = instance(city, 2, 'standard', mode, p, q, seed, max_trips=a.max_trips); g = build(rows); A, b, cost, cover, pull = model(g, L, 2)
            rec = dict(city=city, case=case, max_trips=a.max_trips, mode=mode, pA=p, pB=q, seed=seed, solver=a.solver, grb_params=a.grb_params, time_limit=a.time_limit, service_date=date,
                       n=g['n'], terminals=g['T'], nodes=g['N'], trip_arcs=g['n'], wait_arcs=int(len(g['wait'][0])), deadhead_arcs=int(len(g['dead'][0])), rows=int(A.shape[0]), columns=int(A.shape[1]), t_build=round(time.time() - t0, 2))
            t0 = time.time(); st, val, _, _ = solve(A, b, cost, False, a.solver, 0); rec.update(LP=None if val is None else round(float(val), 6), t_lp=round(time.time() - t0, 2))
            logfile = None
            if a.solver == 'gurobi' and a.log_dir:
                os.makedirs(a.log_dir, exist_ok=True); logfile = os.path.join(a.log_dir, 'mip_%s_case%d_n%d.log' % (city, case, a.max_trips))
            trace = []; t0 = time.time(); st, val, bnd, _ = solve(A, b, cost, True, a.solver, a.time_limit, logfile, parse_params(a.grb_params), trace)
            rec.update(MIP=None if val is None else int(round(val)), mip_status=st, mip_bound=None if bnd is None else round(float(bnd), 4), t_mip=round(time.time() - t0, 2), grb_trace=trace[:40],
                       grb_t_first_sol=trace[0][0] if trace else None, grb_t_final_sol=next((t for t, v in trace if v <= trace[-1][1]), None) if trace else None)
            append(a.out, rec)
            print('DONE', {k: rec.get(k) for k in ('city', 'case', 'n', 'columns', 'LP', 'MIP', 'mip_status', 'mip_bound', 't_lp', 't_mip', 'grb_t_first_sol', 'grb_t_final_sol')}, flush=True)


if __name__ == '__main__': main()
