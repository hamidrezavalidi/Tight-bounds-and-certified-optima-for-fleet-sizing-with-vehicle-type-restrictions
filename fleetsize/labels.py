"""Type restrictions.  A label is a bitmask of the vehicle types a trip may use: 1 = type A, 2 = type B, 4 = type C.

standard    seeded random restrictions, drawn for every route ('line' mode) or every trip ('trip' mode).  Two types:
            restricted to A with probability pA, to B with probability pB, flexible otherwise.  Three types:
            restricted to one type with probability p1, to two types with probability p2, all types otherwise.
structured  two-type restrictions tied to the share of restricted trips, time of day, geography, trip length and
            route.
realistic   three-type restrictions meant to look like real ones: an operator's profile of one, two and three
            allowed types (72%, 25%, 3%) drawn by route or by trip, vehicle-size windows by route volume, and depots
            placed by k-means.
"""
import random
import numpy as np

CASES = [('line', .25, .25, 1), ('line', .25, .25, 2), ('line', .4, .4, 1), ('trip', .25, .25, 1), ('trip', .1, .1, 1)]   # the five standard cases


def standard(rows, types, mode, p, q, seed):
    """Seeded standard restrictions (see the module description); q is pB (two types) or p2 (three types)."""
    rnd = random.Random(seed); routes = [r[4] for r in rows]
    if types == 2:
        rtype = {}
        for _ in range(200):                                # route draws, repeated until both types occur
            for r in sorted(set(routes)):
                u = rnd.random(); rtype[r] = 1 if u < p else (-1 if u < p + q else 0)
            if len(set(routes)) < 2 or (1 in rtype.values() and -1 in rtype.values()): break
        if mode == 'line': sign = np.array([rtype[r] for r in routes])
        else: sign = np.array([(1 if u < p else (-1 if u < p + q else 0)) for u in (rnd.random() for _ in routes)])
        return np.where(sign > 0, 1, np.where(sign < 0, 2, 3)).astype(np.int64)
    if types != 3: raise ValueError('two or three types')
    singles, pairs, full = (1, 2, 4), (3, 5, 6), 7
    def draw():
        u = rnd.random()
        if u < p: return singles[int(u / p * 3) % 3]
        if u < p + q: return pairs[int((u - p) / q * 3) % 3]
        return full
    if mode == 'line':
        lab = {r: draw() for r in sorted(set(routes))}; return np.array([lab[r] for r in routes], dtype=np.int64)
    return np.array([draw() for _ in routes], dtype=np.int64)


def structured(rows, seed=2026):
    """The twelve structured two-type labelings, as a list of (name, labels)."""
    n = len(rows); S = np.array([r[0] for r in rows]); E = np.array([r[1] for r in rows]); lon = np.array([r[2][1] for r in rows]); lat = np.array([r[2][0] for r in rows]); routes = [r[4] for r in rows]
    rnd = np.random.default_rng(seed); U = rnd.random(n); V = rnd.random(n); mk = lambda a, b: np.where(a, 1, np.where(b, 2, 3)).astype(np.int64)
    hour = (S // 60).astype(int); west = lon < np.median(lon); north = lat > np.median(lat); longtrip = (E - S) > np.median(E - S); pk = np.isin(hour, (7, 8, 16, 17))
    ru = {r: rnd.random() for r in sorted(set(routes))}; RU = np.array([ru[r] for r in routes])
    return [('trip 45/45', mk(U < .45, (U >= .45) & (U < .9))), ('trip 5/5', mk(U < .05, (U >= .05) & (U < .1))), ('trip 60/5', mk(U < .6, (U >= .6) & (U < .65))), ('trip 33/33', mk(U < .33, (U >= .33) & (U < .66))),
            ('alternating hours', mk((hour % 2 == 1) & (U < .5), (hour % 2 == 0) & (U < .5))), ('peak hours', mk(pk & (U < .7), ~pk & (U < .3))), ('west/east', mk(west & (U < .5), ~west & (U < .5))),
            ('quadrants', mk((west == north) & (U < .6), (west != north) & (U < .6))), ('long/short trips', mk(longtrip & (U < .6), ~longtrip & (U < .6))), ('route 45/45', mk(RU < .45, (RU >= .45) & (RU < .9))),
            ('route 30/30 + trip 15/15', mk((RU < .3) | ((RU >= .6) & (V < .15)), ((RU >= .3) & (RU < .6)) | ((RU >= .6) & (V >= .15) & (V < .3)))), ('no flexible trips', mk(U < .5, U >= .5))]


SINGLE = (1, 2, 4); PAIR = (3, 5, 6)

def _draw(rnd):
    u = rnd.random()
    if u < .72: return SINGLE[rnd.integers(3)]
    if u < .97: return PAIR[rnd.integers(3)]
    return 7


def _km(lat, lon):
    """Local flat coordinates in km."""
    la0 = np.radians(lat.mean()); return np.stack([(lon - lon.mean()) * 111.32 * np.cos(la0), (lat - lat.mean()) * 110.57], axis=1)


def realistic(rows, seed=2026):
    """The four realistic three-type labelings, as a list of (name, labels).

    profile route   every route draws its list: one type with probability 0.72, two types 0.25, all three 0.03.
    profile trip    the same draw for every trip separately.
    size windows    types are vehicle sizes, small < standard < large.  Routes are ranked by number of trips that day.
                    The busiest routes (first 10% of trips) need the large vehicle, the next 25% standard or large, the
                    next 30% any size, the next 25% small or standard, the quietest 10% the small vehicle only.
    geographic      types stand for three depots placed by k-means on the trip origins.  A route may use every depot
                    whose distance to the route's center is at most rho times the distance of the nearest depot; rho is
                    chosen so that about 72% of the trips have a single option.
    """
    n = len(rows); routes = [r[4] for r in rows]; names = sorted(set(routes)); rid = {r: i for i, r in enumerate(names)}; R = np.array([rid[r] for r in routes]); nr = len(names)
    out = []
    rnd = np.random.default_rng(seed); lab = np.array([_draw(rnd) for _ in range(nr)]); out.append(('profile route', lab[R]))
    rnd = np.random.default_rng(seed + 1); out.append(('profile trip', np.array([_draw(rnd) for _ in range(n)])))
    cnt = np.bincount(R, minlength=nr); order = np.argsort(-cnt, kind='stable'); share = np.cumsum(cnt[order]) / n; lab = np.zeros(nr, dtype=np.int64)
    prev = 0.0
    for j, r in enumerate(order):                                   # the route's window is decided by where it starts in the ranking
        lab[r] = 4 if prev < .10 else 6 if prev < .35 else 7 if prev < .65 else 3 if prev < .90 else 1; prev = share[j]
    out.append(('size windows', lab[R]))
    xy = _km(np.array([r[2][0] for r in rows], float), np.array([r[2][1] for r in rows], float))
    ctr = xy[np.argsort(xy[:, 0], kind='stable')[[n // 6, n // 2, 5 * n // 6]]].copy()     # deterministic start: west, middle, east
    for _ in range(50):
        d = ((xy[:, None, :] - ctr[None, :, :]) ** 2).sum(axis=2); a = d.argmin(axis=1); new = np.array([xy[a == c].mean(axis=0) if (a == c).any() else ctr[c] for c in range(3)])
        if np.allclose(new, ctr): break
        ctr = new
    rc = np.array([xy[R == r].mean(axis=0) for r in range(nr)]); dist = np.sqrt(((rc[:, None, :] - ctr[None, :, :]) ** 2).sum(axis=2)) + 1e-9
    def by_rho(rho):
        ok = dist <= rho * dist.min(axis=1, keepdims=True); return (ok * np.array([1, 2, 4])[None, :]).sum(axis=1)
    lo, hi = 1.0, 20.0
    for _ in range(40):                                             # largest rho that keeps at least 72% of the trips with one option
        mid = (lo + hi) / 2; lab = by_rho(mid); single = np.isin(lab[R], SINGLE).mean()
        if single >= .72: lo = mid
        else: hi = mid
    out.append(('geographic', by_rho(lo)[R]))
    return [(name, np.asarray(L, dtype=np.int64)) for name, L in out]


def profile(L):
    """Shares of trips with one, two, three allowed types, and the number of single-type trips per type."""
    k = np.array([bin(int(v)).count('1') for v in L])
    return dict(one=round(float((k == 1).mean()), 4), two=round(float((k == 2).mean()), 4), three=round(float((k == 3).mean()), 4), forced=[int((L == s).sum()) for s in SINGLE])


def labeling(rows, types, source='standard', mode='trip', p=.25, q=None, seed=1, name=None):
    """Labels of one instance and a short description."""
    if source == 'standard':
        q = p if q is None else q; return standard(rows, types, mode, p, q, seed), '%s %g/%g seed %d' % (mode, p, q, seed)
    if source == 'structured':
        if types != 2: raise ValueError('the structured labelings have two types')
        labs = dict(structured(rows))
    elif source == 'realistic':
        if types != 3: raise ValueError('the realistic labelings have three types')
        labs = dict(realistic(rows))
    else: raise ValueError('unknown source ' + source)
    if name not in labs: raise ValueError('unknown labeling %r; choose one of: %s' % (name, ', '.join(labs)))
    return labs[name], name
