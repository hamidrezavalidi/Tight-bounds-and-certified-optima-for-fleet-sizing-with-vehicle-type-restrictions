#!/usr/bin/env python3
"""Fixing and repair on the structured two-type and the realistic three-type labelings, checked independently.

  python experiments/run_labelings.py --source structured --out results/structured.jsonl
  python experiments/run_labelings.py --source realistic --out results/realistic.jsonl --save-dir results/certificates

The labelings are described in fleetsize/labels.py.  Finished runs are skipped on restart.  The realistic labelings
have three types and need Gurobi.
"""
import argparse, os, time
import numpy as np
import _setup
from fleetsize.instances import done, append
from fleetsize.timetable import load_trips, route_subset
from fleetsize import labels as lb
from fleetsize.network import build, node_times
from fleetsize.check import check
from fleetsize.solver import Graph, solve_two, solve_three
from run_fixing_repair import save


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--source', required=True, choices=('structured', 'realistic')); ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--labelings', nargs='*', default=None)
    ap.add_argument('--backend', default='gurobi', choices=('gurobi', 'highs', 'greedy'), help='LP solver of the two-type repair phase'); ap.add_argument('--seconds', type=float, default=120.0); ap.add_argument('--seconds3', type=float, default=420.0)
    ap.add_argument('--max-trips', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--save-dir', default=None)
    a = ap.parse_args(); types = 2 if a.source == 'structured' else 3; out = a.out or os.path.join(_setup.RESULTS, a.source + '.jsonl')
    finished = done(out, lambda d: (d['city'], d['labeling'], d.get('backend'), d.get('max_trips', 0)))
    for city in a.cities:
        rows, date = load_trips(city); rows = route_subset(rows, a.max_trips); n = len(rows)
        links = Graph(rows); g = build(rows); times = node_times(g, rows)
        for name, L in (lb.structured(rows) if types == 2 else lb.realistic(rows)):
            backend = a.backend if types == 2 else 'gurobi'
            if (a.labelings and name not in a.labelings) or (city, name, backend, a.max_trips) in finished: continue
            rec = dict(city=city, types=types, labeling=name, backend=backend, n=n, max_trips=a.max_trips, service_date=date)
            if types == 2: rec.update(a_only=int((L == 1).sum()), b_only=int((L == 2).sum()), flexible=int((L == 3).sum()))
            else: rec.update(**lb.profile(L))
            t0 = time.time()
            try:
                if types == 2:
                    sol = solve_two(links, L.astype(np.int32), backend=backend, seconds=a.seconds)
                    rec.update(pair_lower=sol['stats'].get('pair_lower'), progressive=sol['stats'].get('progressive'), history=[(h['stage'], h['cost'], round(h['seconds'], 2)) for h in sol['history']])
                else:
                    sol = solve_three(links, [int(v) for v in L], seconds=a.seconds3); rec['history'] = [(s[0], s[1], s[2], round(s[3], 2)) for s in sol['stages']]
            except Exception as e:
                rec.update(error=repr(e)[:300], t_solve=round(time.time() - t0, 2)); print('ERROR', city, name, rec['error'], flush=True); append(out, rec); continue
            rec.update(t_solve=round(time.time() - t0, 2), cost=int(sol['cost']), fleets=[int(v) for v in sol['costs']], lower=int(sol['lower']), claimed_optimal=bool(sol['cost'] == sol['lower']))
            t0 = time.time(); rec.update(check(g, times, L, types, sol)); rec['t_check'] = round(time.time() - t0, 2)
            rec['gap'] = None if rec['check_lower'] is None else int(rec['check_cost'] - rec['check_lower'])
            if a.save_dir:
                save(a.save_dir, '%s_%s_%s' % (a.source, city, name.replace(' ', '_').replace('/', '-')), dict(city=city, types=types, source=a.source, labeling=name, max_trips=a.max_trips, labels=[int(v) for v in L],
                     assignment=[int(v) for v in sol['assignment']], next=[int(v) for v in sol['next']], cost=rec['cost'], dual=sol['dual'], lower=rec['lower']))
            append(out, rec)
            print('DONE', {k: rec.get(k) for k in ('city', 'labeling', 'n', 'cost', 'fleets', 'lower', 'check_cost', 'check_lower', 'check_lower_source', 'verified_optimal', 'gap', 't_solve')}, flush=True)


if __name__ == '__main__': main()
