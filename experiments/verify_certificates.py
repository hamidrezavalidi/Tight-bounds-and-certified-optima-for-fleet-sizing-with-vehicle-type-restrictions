#!/usr/bin/env python3
"""Re-checks the saved solutions in results/certificates, independently of the solver.

For every file the instance is rebuilt from the trip tables (the labels must match the stored ones), every trip's type
must be allowed, the fleet of every type is recomputed by maximum flow, and the price certificate, where the file has
one, is checked by longest paths (fleetsize.check) and must give the stored lower bound.  Files of settle.py carry no price certificate: their lower bound
comes from the LP or an integer program, which settle.py reruns; for them only the schedule is checked here.

  python experiments/verify_certificates.py
  python experiments/verify_certificates.py --match montreal
"""
import argparse, glob, gzip, json, os, time
import _setup
from fleetsize.instances import instance
from fleetsize.labels import CASES
from fleetsize.network import build, node_times
from fleetsize.check import check


def rebuild(d):
    """The instance of a saved solution (older files without 'source' are realistic labelings)."""
    mt = d.get('max_trips', 0)
    if 'case' in d:
        mode, p, q, _ = CASES[d['case'] - 1]; return instance(d['city'], d['types'], 'standard', mode, p, q, d['label_seed'], max_trips=mt)
    if d.get('source') == 'standard':
        return instance(d['city'], d['types'], 'standard', d.get('mode', 'trip'), d.get('p', .25), d.get('q'), d.get('seed', 1), max_trips=mt)
    return instance(d['city'], d.get('types', 3), d.get('source', 'realistic'), name=d['labeling'], max_trips=mt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--folder', default=os.path.join(_setup.RESULTS, 'certificates')); ap.add_argument('--match', default='', help='only files whose name contains this text')
    a = ap.parse_args(); files = sorted(f for f in glob.glob(os.path.join(a.folder, '*.json.gz')) if a.match in os.path.basename(f)); bad = 0
    for f in files:
        t0 = time.time()
        path = os.path.abspath(f)
        if os.name == 'nt' and not path.startswith('\\\\?\\'): path = '\\\\?\\' + path         # paths longer than 260 characters on Windows
        with gzip.open(path, 'rt') as z: d = json.load(z)
        rows, L, _, _ = rebuild(d); T = d['types']
        if [int(v) for v in L] != d['labels']: print('FAIL', os.path.basename(f), 'labels differ from the rebuilt instance'); bad += 1; continue
        g = build(rows); r = check(g, node_times(g, rows), L, T, d)
        if 'dual' in d:
            ok = r['allowed'] and r['check_cost'] == d['cost'] and r['price_valid'] and r['solver_lower_verified'] == d['lower']
            what = 'fleet %d, price certificate %d / %d, bound %d, %s' % (r['check_cost'], r['price_sum'], r['price_scale'], r['solver_lower_verified'],
                                                                     'optimal' if r['solver_lower_verified'] == r['check_cost'] else 'gap %d (settled by settle.py)' % (r['check_cost'] - r['solver_lower_verified']))
        else:
            ok = r['allowed'] and r['check_cost'] == d['cost']
            what = 'fleet %d (bound %d from settle.py)' % (r['check_cost'], d['lower'])
        bad += not ok; print('OK  ' if ok else 'FAIL', os.path.basename(f), what, '%.1f s' % (time.time() - t0), flush=True)
    print('%d files, %d failed' % (len(files), bad))


if __name__ == '__main__': main()
