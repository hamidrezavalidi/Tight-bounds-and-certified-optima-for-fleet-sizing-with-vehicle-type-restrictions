#!/usr/bin/env python3
"""Running time as the timetable grows: fixing and repair on route subsets of every city, and the LP of the
time-space network model on the Brisbane subsets for comparison.  The instance is the standard case 'by trip,
25%/25%' with two and with three types.

  python experiments/run_scaling.py --lp-cities brisbane --out results/scaling.jsonl
"""
import argparse, math, os, time
import _setup
from fleetsize.instances import instance, done, append
from fleetsize.network import build, node_times, model, LP
from fleetsize.check import check
from fleetsize.solver import Graph, solve_two, solve_three


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--sizes', nargs='+', type=int, default=[1000, 2000, 4000, 8000, 12000, 16000, 0])
    ap.add_argument('--types', nargs='+', type=int, default=[2, 3]); ap.add_argument('--backend', default='gurobi', choices=('gurobi', 'highs')); ap.add_argument('--seconds', type=float, default=60.0); ap.add_argument('--seconds3', type=float, default=420.0)
    ap.add_argument('--lp-cities', nargs='*', default=[]); ap.add_argument('--lp-solver', default='gurobi', choices=('gurobi', 'highs'))
    ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'scaling.jsonl'))
    a = ap.parse_args(); mode, p, q, seed = 'trip', .25, .25, 1
    finished = done(a.out, lambda d: (d['city'], d['types'], d['max_trips'], d['what']))
    for city in a.cities:
        for size in a.sizes:
            g = None
            for T in a.types:
                todo = [w for w in ['solver'] + (['lp'] if T == 2 and city in a.lp_cities else []) if (city, T, size, w) not in finished]
                if not todo: continue
                rows, L, date, _ = instance(city, T, 'standard', mode, p, q, seed, max_trips=size); n = len(rows)
                if g is None:
                    t0 = time.time(); links = Graph(rows); t_graph = time.time() - t0; t0 = time.time(); g = build(rows); times = node_times(g, rows); t_tsn = time.time() - t0
                base = dict(city=city, types=T, max_trips=size, n=n, mode=mode, p=p, q=q, label_seed=seed)
                if 'solver' in todo:
                    rec = dict(base, what='solver', t_graph=round(t_graph, 2)); t0 = time.time()
                    try:
                        sol = solve_two(links, L.astype('int32'), backend=a.backend, seconds=a.seconds) if T == 2 else solve_three(links, [int(v) for v in L], seconds=a.seconds3)
                        rec.update(t_solve=round(time.time() - t0, 2), cost=int(sol['cost']), lower=int(sol['lower'])); rec.update(check(g, times, L, T, sol))
                    except Exception as e: rec.update(error=repr(e)[:300], t_solve=round(time.time() - t0, 2))
                    append(a.out, rec)
                    print('DONE', {k: rec.get(k) for k in ('city', 'types', 'n', 'what', 'cost', 'check_lower', 'verified_optimal', 't_graph', 't_solve', 'error')}, flush=True)
                if 'lp' in todo:
                    rec = dict(base, what='lp', lp_solver=a.lp_solver, t_tsn=round(t_tsn, 2)); t0 = time.time()
                    try:
                        A, b, cost, cover, pull = model(g, L, 2); rec.update(rows=int(A.shape[0]), columns=int(A.shape[1]), t_model=round(time.time() - t0, 2)); t0 = time.time()
                        lp = LP(A, b, cost, a.lp_solver); st, val, x, y = lp.solve(); lp.close(); del lp, A
                        rec.update(LP=None if val is None else round(float(val), 6), lp_bound=None if val is None else int(math.ceil(val - 1e-4)), t_lp=round(time.time() - t0, 2))
                    except Exception as e: rec.update(error=repr(e)[:300], t_lp=round(time.time() - t0, 2))
                    append(a.out, rec)
                    print('DONE', {k: rec.get(k) for k in ('city', 'types', 'n', 'what', 'columns', 'LP', 'lp_bound', 't_lp', 'error')}, flush=True)


if __name__ == '__main__': main()
