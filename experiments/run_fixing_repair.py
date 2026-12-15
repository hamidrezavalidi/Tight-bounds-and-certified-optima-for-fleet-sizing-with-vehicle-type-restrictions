#!/usr/bin/env python3
"""Fixing and repair on the standard instances, every result checked independently.

For each city, each of the five standard cases and two and/or three types:
  SOLVE  fixing and repair (fleetsize.solver);
  CHECK  fleetsize.check, which shares no code with the solver: allowed types, fleets by maximum flow, the price
         certificate by longest paths, and two simple extra certificates.
A result is 'verified_optimal' if the recomputed fleet equals the verified lower bound.

  python experiments/run_fixing_repair.py --types 2 --backend gurobi --out results/fixing_repair_two_types.jsonl
  python experiments/run_fixing_repair.py --types 2 --backend highs --out results/fixing_repair_two_types_highs.jsonl
  python experiments/run_fixing_repair.py --types 3 --out results/fixing_repair_three_types.jsonl
  python experiments/run_fixing_repair.py --types 2 --cases 1 3 4 5 --label-seeds 101 102 103 --out results/fixing_repair_two_types_fresh.jsonl
  python experiments/run_fixing_repair.py --types 3 --cases 1 3 4 5 --label-seeds 101 102 --out results/fixing_repair_three_types_fresh.jsonl

Cases 1..5: by route 25%/25% (seeds 1, 2), by route 40%/40%, by trip 25%/25%, by trip 10%/10%.  --label-seeds replaces
the label seed (fresh instances).  Finished runs are skipped on restart.  Three types need Gurobi.
"""
import argparse, os, time
import numpy as np
import _setup
from fleetsize.instances import instance, done, append
from fleetsize.labels import CASES
from fleetsize.network import build, node_times
from fleetsize.check import check
from fleetsize.solver import Graph, solve_two, solve_three


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--types', nargs='+', type=int, default=[2, 3]); ap.add_argument('--cases', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument('--label-seeds', nargs='*', type=int, default=None); ap.add_argument('--backend', default='gurobi', choices=('gurobi', 'highs', 'greedy'), help='LP solver of the two-type repair phase')
    ap.add_argument('--seconds', type=float, default=60.0, help='time limit, two types'); ap.add_argument('--seconds3', type=float, default=420.0, help='time limit, three types')
    ap.add_argument('--max-trips', type=int, default=0); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'fixing_repair.jsonl')); ap.add_argument('--save-dir', default=None, help='folder for the full solutions (assignment and prices)')
    a = ap.parse_args()
    key = lambda d: (d['city'], d['types'], d['mode'], d['p'], d['q'], d['label_seed'], d['backend'], d['max_trips'])
    finished = done(a.out, key)
    for city in a.cities:
        cache = None
        for types in a.types:
            for case in a.cases:
                mode, p, q, s0 = CASES[case - 1]
                for seed in (a.label_seeds or [s0]):
                    backend = a.backend if types == 2 else 'gurobi'
                    if (city, types, mode, p, q, seed, backend, a.max_trips) in finished: continue
                    t0 = time.time(); rows, L, date, _ = instance(city, types, 'standard', mode, p, q, seed, max_trips=a.max_trips); t_read = time.time() - t0
                    if cache is None or cache[0] != len(rows):
                        t0 = time.time(); links = Graph(rows); t_graph = time.time() - t0
                        t0 = time.time(); g = build(rows); times = node_times(g, rows); t_tsn = time.time() - t0; cache = (len(rows), links, g, times, t_graph, t_tsn)
                    _, links, g, times, t_graph, t_tsn = cache
                    rec = dict(city=city, types=types, case=case, mode=mode, p=p, q=q, label_seed=seed, backend=backend, max_trips=a.max_trips, service_date=date, n=len(rows),
                               list_sizes=[int((np.array([bin(int(v)).count('1') for v in L]) == k).sum()) for k in (1, 2, 3)], t_read=round(t_read, 2), t_graph=round(t_graph, 2), t_tsn=round(t_tsn, 2))
                    t0 = time.time()
                    try:
                        if types == 2:
                            sol = solve_two(links, L.astype(np.int32), backend=backend, seconds=a.seconds)
                            rec.update(history=[(h['stage'], h['cost'], round(h['seconds'], 2)) for h in sol['history']], stats={k: (round(v, 3) if isinstance(v, float) else v) for k, v in sol['stats'].items()})
                        else:
                            sol = solve_three(links, [int(v) for v in L], seconds=a.seconds3)
                            rec.update(history=[(s[0], s[1], s[2], round(s[3], 2)) for s in sol['stages']])
                    except Exception as e:
                        rec.update(error=repr(e)[:300], t_solve=round(time.time() - t0, 2)); print('ERROR', city, types, case, rec['error'], flush=True); append(a.out, rec); continue
                    rec.update(t_solve=round(time.time() - t0, 2), cost=int(sol['cost']), fleets=[int(v) for v in sol['costs']], lower=int(sol['lower']), claimed_optimal=bool(sol['cost'] == sol['lower']))
                    t0 = time.time(); rec.update(check(g, times, L, types, sol)); rec['t_check'] = round(time.time() - t0, 2); rec['cost_matches_check'] = rec['cost'] == rec['check_cost']
                    if a.save_dir:
                        save(a.save_dir, '%s_k%d_case%d_seed%d_%s' % (city, types, case, seed, backend), dict(city=city, types=types, case=case, label_seed=seed, max_trips=a.max_trips, labels=[int(v) for v in L],
                             assignment=[int(v) for v in sol['assignment']], next=[int(v) for v in sol['next']], cost=rec['cost'], dual=sol['dual'], lower=rec['lower']))
                    append(a.out, rec)
                    print('DONE', {k: rec.get(k) for k in ('city', 'types', 'case', 'label_seed', 'n', 'cost', 'fleets', 'lower', 'check_cost', 'check_lower', 'check_lower_source', 'price_valid', 'verified_optimal', 't_solve', 't_check')}, flush=True)


def save(folder, name, data):
    """Writes a solution as folder/name.json.gz."""
    import gzip, json
    os.makedirs(folder, exist_ok=True); path = os.path.abspath(os.path.join(folder, name + '.json.gz'))
    if os.name == 'nt' and not path.startswith('\\\\?\\'): path = '\\\\?\\' + path         # paths longer than 260 characters on Windows
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as f:
        f.write(json.dumps(data, separators=(',', ':')).encode())


if __name__ == '__main__': main()
