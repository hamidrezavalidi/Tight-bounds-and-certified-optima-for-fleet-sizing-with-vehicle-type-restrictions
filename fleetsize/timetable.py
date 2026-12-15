"""Timetables: reading GTFS feeds, the trip tables in data/trips, and subsets of routes.

A trip is a tuple (start, end, origin, destination, route) with times in minutes after midnight of the service
date and origin and destination as (latitude, longitude) pairs.  Trips are sorted by start and end time.
"""
import csv, gzip, io, json, os, random, zipfile

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'trips')
CITIES = ('brisbane', 'helsinki', 'melbourne', 'montreal')
COLUMNS = ('start_seconds', 'end_seconds', 'origin_lat', 'origin_lon', 'destination_lat', 'destination_lon', 'route_id')


def hms(t):
    """GTFS time 'H:MM:SS' (hours may exceed 23) in minutes."""
    h, m, s = t.strip().split(':'); return int(h) * 60 + int(m) + int(s) / 60.0


def read_gtfs(path, day, date=None, route_types=None):
    """Trips of one service date of a GTFS feed.  If no date is given, the date with the given weekday name that has
    the most trips is chosen (calendar.txt ranges and calendar_dates.txt exceptions are respected).
    Returns (trips, service ids, service date as YYYYMMDD)."""
    import datetime as dt
    z = zipfile.ZipFile(path); names = {n.split('/')[-1]: n for n in z.namelist()}
    rd = lambda f: csv.DictReader(io.TextIOWrapper(z.open(names[f]), encoding='utf-8-sig'))
    rtype = {r['route_id']: r.get('route_type', '').strip() for r in rd('routes.txt')}
    trips = [t for t in rd('trips.txt') if not route_types or rtype.get(t['route_id']) in route_types]
    per_service = {}
    for t in trips: per_service[t['service_id']] = per_service.get(t['service_id'], 0) + 1
    cal = list(rd('calendar.txt')) if 'calendar.txt' in names else []
    exc = list(rd('calendar_dates.txt')) if 'calendar_dates.txt' in names else []
    wd = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
    def services_on(d):
        ds = d.strftime('%Y%m%d'); name = wd[d.weekday()]
        act = {r['service_id'] for r in cal if r['start_date'] <= ds <= r['end_date'] and r.get(name, '0').strip() == '1'}
        for r in exc:
            if r['date'] == ds:
                if r['exception_type'].strip() == '1': act.add(r['service_id'])
                else: act.discard(r['service_id'])
        return act
    if date:
        chosen = dt.datetime.strptime(date, '%Y%m%d').date(); services = services_on(chosen)
    else:
        alld = [r['start_date'] for r in cal] + [r['end_date'] for r in cal] + [r['date'] for r in exc]
        chosen = None; services = set()
        if alld:
            d0 = dt.datetime.strptime(min(alld), '%Y%m%d').date(); d1 = dt.datetime.strptime(max(alld), '%Y%m%d').date(); best = -1
            d = d0
            while d <= d1:
                if wd[d.weekday()] == day:
                    act = services_on(d); cnt = sum(per_service.get(x, 0) for x in act)
                    if cnt > best: best, chosen, services = cnt, d, act
                d += dt.timedelta(days=1)
    if not services:                                   # fall back: the service with most trips
        services = {max(per_service, key=per_service.get)}
    keep = {t['trip_id']: t['route_id'] for t in trips if t['service_id'] in services}
    stops = {r['stop_id']: (float(r['stop_lat']), float(r['stop_lon'])) for r in rd('stops.txt') if r.get('stop_lat')}
    first = {}; last = {}
    for r in rd('stop_times.txt'):
        tid = r['trip_id']
        if tid not in keep: continue
        seq = int(r['stop_sequence']); dep = r.get('departure_time') or r.get('arrival_time'); arr = r.get('arrival_time') or r.get('departure_time')
        if dep and (tid not in first or seq < first[tid][0]): first[tid] = (seq, hms(dep), r['stop_id'], dep)
        if arr and (tid not in last or seq > last[tid][0]): last[tid] = (seq, hms(arr), r['stop_id'], arr)
    rows = [(first[t][1], last[t][1], stops[first[t][2]], stops[last[t][2]], keep[t], first[t][3], last[t][3]) for t in keep
            if t in first and t in last and first[t][2] in stops and last[t][2] in stops and last[t][1] > first[t][1]]
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows, sorted(services), (chosen.strftime('%Y%m%d') if chosen else None)


def seconds(t):
    h, m, s = t.strip().split(':'); return int(h) * 3600 + int(m) * 60 + int(s)


def write_trips(path, rows):
    """Writes the trips returned by read_gtfs as a gzipped CSV (times in seconds, coordinates as read)."""
    buf = io.StringIO(newline=''); w = csv.writer(buf, lineterminator='\n'); w.writerow(COLUMNS)
    for r in rows: w.writerow([seconds(r[5]), seconds(r[6]), repr(r[2][0]), repr(r[2][1]), repr(r[3][0]), repr(r[3][1]), r[4]])
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as f:   # byte-identical on every run
        f.write(buf.getvalue().encode('utf-8'))


def load_trips(city):
    """The weekday trips of one city, as used in all experiments.  Returns (trips, service date as YYYYMMDD)."""
    with open(os.path.join(DATA, 'manifest.json')) as f: meta = json.load(f)[city]
    rows = []
    with gzip.open(os.path.join(DATA, city + '.csv.gz'), 'rt', newline='', encoding='utf-8') as f:
        r = csv.reader(f); assert tuple(next(r)) == COLUMNS
        for s, e, a, b, c, d, route in r:
            s, e = int(s), int(e)
            rows.append((s // 60 + (s % 60) / 60.0, e // 60 + (e % 60) / 60.0, (float(a), float(b)), (float(c), float(d)), route))
    return rows, meta['service_date']


def route_subset(rows, max_trips, seed=20261210):
    """Whole routes in a fixed random order until at least max_trips trips are kept (0 = all trips)."""
    if not max_trips or max_trips >= len(rows): return rows
    byr = {}
    for r in rows: byr.setdefault(r[4], []).append(r)
    order = sorted(byr); random.Random(seed).shuffle(order); pick = []; cnt = 0
    for rt in order:
        if cnt >= max_trips: break
        pick.append(rt); cnt += len(byr[rt])
    pick = set(pick); return [r for r in rows if r[4] in pick]
