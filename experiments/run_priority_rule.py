#!/usr/bin/env python3
"""The priority rule on the standard instances: for every order of the types, each trip goes to the first type in
that order that its list allows, and the fleet of each type is a maximum matching.  The best order is the rule's
output; it needs no LP.  Also records W, the fleet with no type restrictions (a lower bound for every instance).

  python experiments/run_priority_rule.py --out results/priority_rule.jsonl
"""
import argparse, itertools, os, time
import numpy as np
import _setup
from fleetsize.instances import instance, done, append
from fleetsize.labels import CASES
from fleetsize.solver import Graph
from fleetsize.wright import library


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cities', nargs='+', default=['montreal', 'helsinki', 'brisbane', 'melbourne']); ap.add_argument('--types', nargs='+', type=int, default=[2, 3])
    ap.add_argument('--cases', nargs='+', type=int, default=[1, 2, 3, 4, 5]); ap.add_argument('--max-trips', type=int, default=0); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'priority_rule.jsonl'))
    a = ap.parse_args(); lib = library()
    finished = done(a.out, lambda d: tuple(d['key']))
    for city in a.cities:
        links = None; W = None
        for T in a.types:
            for case in a.cases:
                mode, p, q, seed = CASES[case - 1]; key = (city, T, case, a.max_trips)
                if key in finished: continue
                rows, L, date, _ = instance(city, T, 'standard', mode, p, q, seed, max_trips=a.max_trips); L = np.ascontiguousarray(L, dtype=np.int32); n = len(rows)
                if links is None:
                    links = Graph(rows); F = np.ascontiguousarray(links.forward); B = np.ascontiguousarray(links.backward)
                    one = np.ones(n, np.int32); zero = np.zeros(n, np.int32); W = int(lib.wright_cost(n, F.ctypes.data, B.ctypes.data, one.ctypes.data, 1, zero.ctypes.data))
                t0 = time.time(); res = {}; allowed = ((L[:, None] >> np.arange(T)) & 1).astype(bool)
                for order in itertools.permutations(range(T)):
                    o = np.array(order); x = np.ascontiguousarray(o[allowed[:, o].argmax(axis=1)], dtype=np.int32)
                    res[''.join(map(str, order))] = int(lib.wright_cost(n, F.ctypes.data, B.ctypes.data, L.ctypes.data, T, x.ctypes.data))
                rec = dict(key=list(key), city=city, types=T, case=case, mode=mode, p=p, q=q, label_seed=seed, n=n, W=W, prio_all=res, prio_best=min(res.values()), prio_worst=max(res.values()), t=round(time.time() - t0, 2))
                append(a.out, rec); print('DONE', {k: rec[k] for k in ('city', 'types', 'case', 'n', 'W', 'prio_best', 'prio_worst', 't')}, flush=True)


if __name__ == '__main__': main()
