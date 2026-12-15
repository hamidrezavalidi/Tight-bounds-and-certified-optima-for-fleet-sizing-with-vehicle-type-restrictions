#!/usr/bin/env python3
"""The heuristics of Wright (1989), adapted to the fleet objective, on the standard and realistic instances.

  D  type-by-type fixing from the relaxed matching (every order of the types; the natural order and the best order
     are reported);
  L  local search: change one trip's type, repair the matchings by augmenting paths, keep the change if the fleet
     drops; random restarts until the time limit;
  A  simulated annealing over the same move with Wright's temperatures (rescaled from his cost of 150 per vehicle to
     1 per vehicle), then the sweeps of L.
Every schedule is checked: the fleet of each type is recomputed by maximum flow on the time-space network.  The
column 'reference' is the certified optimum from the fixing-and-repair result files, where available.

  python experiments/run_wright.py --types 2 3 --cases 1 3 4 --seconds 180 --out results/wright.jsonl
  python experiments/run_wright.py --realistic --seconds 180 --out results/wright.jsonl
  python experiments/run_wright.py --types 2 --cases 4 --algos a --seconds 1800 --out results/wright_long.jsonl
"""
import argparse, itertools, json, os, time
import numpy as np
import _setup
from fleetsize.instances import instance, done, append
from fleetsize.labels import CASES, realistic, profile
from fleetsize.timetable import load_trips, route_subset
from fleetsize.network import build, fleet_of
from fleetsize.solver import Graph
from fleetsize.wright import library


def references(folder):
    """Certified optima from the fixing-and-repair result files in folder."""
    ref = {}
    for f in ('fixing_repair_two_types.jsonl', 'fixing_repair_two_types_highs.jsonl', 'fixing_repair_three_types.jsonl', 'fixing_repair_two_types_fresh.jsonl',
              'fixing_repair_three_types_fresh.jsonl', 'realistic.jsonl', 'scaling.jsonl'):
        p = os.path.join(folder, f)
        if not os.path.exists(p): continue
        for l in open(p):
            d = json.loads(l)
            if not d.get('verified_optimal'): continue
            key = (d['city'], d.get('labeling')) if d.get('labeling') else (d['city'], d['types'], d['mode'], d['p'], d['q'], d['label_seed'], d.get('max_trips', 0))
            ref[key] = int(d['check_cost'])
    return ref


def run_instance(lib, g, links, L, T, a, rec):
    n = g['n']; F = np.ascontiguousarray(links.forward); B = np.ascontiguousarray(links.backward); LL = np.ascontiguousarray(L, dtype=np.int32)
    x = np.zeros(n, np.int32); adr = (F.ctypes.data, B.ctypes.data, LL.ctypes.data)
    def check(claimed):
        ok = bool(((LL >> x) & 1).all()); fleets = [int(fleet_of(g, np.where(x == c)[0])) for c in range(T)]
        return ok and sum(fleets) == claimed, fleets
    allok = True
    if 'd' in a.algos:
        t0 = time.time(); res = {}
        for order in itertools.permutations(range(T)):
            o = np.array(order, np.int32); c = lib.wright_d(n, *adr, T, o.ctypes.data, x.ctypes.data); ok, fl = check(c); allok &= ok; res[''.join(map(str, order))] = int(c)
        nat = ''.join(map(str, range(T))); rec.update(D_natural=res[nat], D_best=min(res.values()), D_best_order=min(res, key=res.get), D_all=res, t_D=round(time.time() - t0, 2))
    if 'l' in a.algos:
        st = np.zeros(8, np.int64); t0 = time.time(); c = lib.wright_l(n, *adr, T, a.seed, a.seconds, 0, x.ctypes.data, st.ctypes.data); ok, fl = check(c); allok &= ok
        rec.update(L=int(c), L_fleets=fl, L_starts=int(st[0]), L_moves_tried=int(st[1]), L_moves_accepted=int(st[2]), L_sweeps=int(st[3]), L_local_optima=int(st[4]), L_random_start=int(st[5]), L_first_stop=int(st[6]),
                   L_t_best=round(st[7] / 1000.0, 1), t_L=round(time.time() - t0, 2))
    if 'a' in a.algos:
        st = np.zeros(8, np.int64); t0 = time.time(); probe = min(5.0, a.seconds * .05)
        lib.wright_a(n, *adr, T, a.seed, probe, 1.0, a.T0, a.TN, 10 ** 12, x.ctypes.data, st.ctypes.data)             # moves per second at the start temperature
        rate = max(1.0, st[0] / max(probe, 1e-9)); budget = a.seconds - (time.time() - t0); N = max(100, int(rate * budget * a.anneal_share * .9))
        c = lib.wright_a(n, *adr, T, a.seed, budget, a.anneal_share, a.T0, a.TN, N, x.ctypes.data, st.ctypes.data); ok, fl = check(c); allok &= ok
        rec.update(A=int(c), A_fleets=fl, A_N=int(N), A_moves_tried=int(st[0]), A_moves_accepted=int(st[1]), A_random_start=int(st[2]), A_after_anneal=int(st[3]), A_best_in_anneal=int(st[4]),
                   A_sweep_moves=int(st[5]), A_sweep_accepted=int(st[6]), A_local_optimum=bool(st[7]), t_A=round(time.time() - t0, 2))
    rec['checked'] = bool(allok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--types', nargs='+', type=int, default=[2, 3]); ap.add_argument('--cases', nargs='+', type=int, default=[1, 3, 4])
    ap.add_argument('--label-seeds', nargs='*', type=int, default=None); ap.add_argument('--realistic', action='store_true', help='the realistic three-type labelings instead of the standard cases')
    ap.add_argument('--algos', default='dla'); ap.add_argument('--seconds', type=float, default=180.0, help='time limit for L and for A, each'); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--T0', type=float, default=999.0 / 150); ap.add_argument('--TN', type=float, default=30.0 / 150); ap.add_argument('--anneal-share', type=float, default=0.7)
    ap.add_argument('--max-trips', type=int, default=0); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'wright.jsonl'))
    a = ap.parse_args(); lib = library()
    finished = done(a.out, lambda d: tuple(d['key']) + (d['seconds'], d['algos']))
    ref = references(_setup.RESULTS)
    for city in a.cities:
        g = links = None; jobs = []
        if a.realistic:
            rows, _ = load_trips(city); rows = route_subset(rows, a.max_trips)
            jobs = [((city, name), 3, rows, L, dict(labeling=name, **profile(L))) for name, L in realistic(rows)]
        else:
            for T in a.types:
                for case in a.cases:
                    mode, p, q, s0 = CASES[case - 1]
                    for seed in (a.label_seeds or [s0]):
                        rows, L, date, _ = instance(city, T, 'standard', mode, p, q, seed, max_trips=a.max_trips)
                        jobs.append(((city, T, mode, p, q, seed, a.max_trips), T, rows, L, dict(case=case, mode=mode, p=p, q=q, label_seed=seed)))
        for key, T, rows, L, extra in jobs:
            if tuple(key) + (a.seconds, a.algos) in finished: continue
            if g is None:
                t0 = time.time(); links = Graph(rows); g = build(rows); t_graph = round(time.time() - t0, 2)
            rec = dict(key=list(key), city=city, types=T, n=len(rows), max_trips=a.max_trips, seconds=a.seconds, algos=a.algos, seed=a.seed, t_graph=t_graph, reference=ref.get(tuple(key))); rec.update(extra)
            run_instance(lib, g, links, L, T, a, rec); append(a.out, rec)
            print('DONE', {k: rec.get(k) for k in ('city', 'types', 'case', 'labeling', 'n', 'reference', 'D_natural', 'D_best', 'L', 'L_local_optima', 'L_moves_tried', 'A', 'A_local_optimum', 'checked', 't_D', 't_L', 't_A')}, flush=True)


if __name__ == '__main__': main()
