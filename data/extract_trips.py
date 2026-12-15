#!/usr/bin/env python3
"""Builds the trip tables in data/trips from the original GTFS feeds.

For each city the busiest Tuesday of the feed is chosen, and every bus trip of that day becomes one row: first
departure, last arrival, first and last stop, route.  The tables in this repository were built from the feeds
listed in data/README.md; the agencies replace their feeds regularly, so a fresh download gives a different day.

  python data/extract_trips.py --feed brisbane=PATH/TO/SEQ_GTFS.zip --feed montreal=PATH/TO/gtfs_stm.zip ...
"""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fleetsize.timetable import DATA, read_gtfs, write_trips

ROUTE_TYPES = {'brisbane': {'3'}, 'helsinki': {'701', '702', '704'}, 'melbourne': {'3'}, 'montreal': {'3'}}   # bus routes in each feed

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--feed', action='append', required=True, help='city=path to the GTFS zip')
    ap.add_argument('--day', default='tuesday'); ap.add_argument('--date', default=None, help='YYYYMMDD instead of the busiest weekday')
    a = ap.parse_args()
    man_path = os.path.join(DATA, 'manifest.json'); manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    for item in a.feed:
        city, path = item.split('=', 1)
        if city not in ROUTE_TYPES: sys.exit('unknown city ' + city)
        rows, services, date = read_gtfs(path, a.day, a.date, ROUTE_TYPES[city])
        out = os.path.join(DATA, city + '.csv.gz'); write_trips(out, rows)
        manifest[city] = dict(service_date=date, trips=len(rows), route_types=sorted(ROUTE_TYPES[city]), feed_sha256=sha256(path), table_sha256=sha256(out))
        print(city, date, len(rows), 'trips', flush=True)
    with open(man_path, 'w') as f: json.dump(dict(sorted(manifest.items())), f, indent=2); f.write('\n')

if __name__ == '__main__': main()
