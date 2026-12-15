"""Instances of the experiments: a city's trips (or a subset of its routes) with one labeling of the trips."""
import json, os
from .timetable import CITIES, load_trips, route_subset
from . import labels as lb


def instance(city, types, source='standard', mode='trip', p=.25, q=None, seed=1, name=None, max_trips=0):
    """Returns (trips, labels, service date, description).  source is 'standard' (mode, p, q, seed), 'structured' or
    'realistic' (name).  With max_trips, whole routes are kept until that many trips (see route_subset), and the
    labels are drawn on the kept trips."""
    if city not in CITIES: raise ValueError('unknown city %r; choose one of %s' % (city, ', '.join(CITIES)))
    rows, date = load_trips(city); rows = route_subset(rows, max_trips)
    L, label = lb.labeling(rows, types, source, mode, p, q, seed, name)
    return rows, L, date, label


def done(path, key):
    """Keys of the records already in a result file (finished runs are skipped on restart)."""
    if not os.path.exists(path): return set()
    out = set()
    with open(path) as f:
        for line in f:
            if line.strip(): out.add(key(json.loads(line)))
    return out


def append(path, rec):
    d = os.path.dirname(path)
    if d: os.makedirs(d, exist_ok=True)
    with open(path, 'a') as f: f.write(json.dumps(rec) + '\n')
