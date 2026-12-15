"""Integer price certificates: checks that no single-type vehicle path collects more than the scale.

Rows P[i] are bitmasks of the strict successors of trip i, Pt is the transpose, and L[i] is the list of allowed
types as a bitmask.  The graph need not be transitively closed.
"""
from operator import index


def _int(x, name):
    if isinstance(x, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(x)
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None


def _list(xs, name, length=None):
    if not isinstance(xs, (list, tuple)) or (length is not None and len(xs) != length):
        raise ValueError(f"Invalid {name} list or length")
    return xs


def _bits(mask):
    while mask:
        x = mask & -mask
        yield x.bit_length() - 1
        mask ^= x


def transpose(P):
    """Transpose a packed square binary matrix, including non-byte-aligned n."""
    n = len(P)
    m = (n+7)//8
    if any(type(row) is not int or row < 0 or row >> n for row in P):
        raise ValueError("Invalid graph mask")
    data = b"".join(row.to_bytes(m, "little") for row in P)
    lo = int.from_bytes(b"\x01"*n, "little")
    result = []
    for j in range(m):
        col = int.from_bytes(data[j::m], "little")
        for k in range(min(8, n-8*j)):
            # One bit per byte. The product puts eight consecutive bits
            # into each eighth byte without overlaps or carries.
            spread = (col >> k) & lo
            packed = (spread * 0x0102040810204080).to_bytes(8*m+8, "little")
            result.append(int.from_bytes(packed[7:8*m:8], "little"))
    return result


def _graph(P, Pt):
    """Check the transpose and find a topological order."""
    n = len(P)
    if Pt is not None and (len(Pt) != n or any(type(r) is not int for r in Pt)):
        raise ValueError("Invalid reverse graph")
    reverse = transpose(P)
    if Pt is None:
        Pt = reverse
    elif any(r != s for r, s in zip(Pt, reverse)):
        raise ValueError("Incorrect transpose")
    if all((r >> i) == 0 for i, r in enumerate(Pt)):
        return Pt, list(range(n))
    if all((r >> i) == 0 for i, r in enumerate(P)):
        return Pt, list(reversed(range(n)))
    incoming = [r.bit_count() for r in Pt]
    order = [i for i, d in enumerate(incoming) if d == 0]
    for i in order:
        for j in _bits(P[i]):
            incoming[j] -= 1
            if incoming[j] == 0:
                order.append(j)
    if len(order) != n:
        raise ValueError("Expected an acyclic graph")
    return Pt, order


def _labels(L, n):
    masks = [_int(x, "list mask") for x in L]
    if len(masks) != n or any(x not in (1, 2, 3) for x in masks):
        raise ValueError("Invalid allowed-type masks")
    return masks


class _Max:
    """Online maximum of positive integers over a bitmask of prior indices."""

    def __init__(self):
        self.on = 0
        self.planes = []
        self.best = 0
        self.ties = 0

    def add(self, i, value):
        if value <= 0:
            return
        bit = 1 << i
        self.on |= bit
        if value > self.best:
            self.best, self.ties = value, bit
        elif value == self.best:
            self.ties |= bit
        while len(self.planes) < value.bit_length():
            self.planes.append(0)
        for k in _bits(value):
            self.planes[k] |= bit

    def get(self, mask):
        if self.ties & mask:
            return self.best
        active = self.on & mask
        if not active:
            return 0
        value = 0
        for plane in reversed(self.planes):
            value <<= 1
            one = active & plane
            if one:
                value |= 1
                active = one
        return value


def _path_max(Pt, L, weights, order):
    """Maximum weight of an allowed monochromatic path or the empty path."""
    maxima = [_Max(), _Max()]
    for i in order:
        for c in (0, 1):
            if L[i] & (1 << c):
                h = maxima[c]
                h.add(i, weights[i] + h.get(Pt[i]))
    return max(h.best for h in maxima)


def _mask(xs, name, n):
    result = 0
    for i in _list(xs, name):
        i = _int(i, name)
        if not 0 <= i < n or result >> i & 1:
            raise ValueError(f"Invalid or duplicate {name} vertex")
        result |= 1 << i
    return result


def _hall(P, pos, neg):
    """Reject if some positive can reach a positive through zeros."""
    if pos & neg:
        raise ValueError("Overlapping price supports")
    # The least possible Hall set S starts at positives. Every zero
    # neighbor is forced into S to preserve its coefficient of zero.
    unseen = ((1 << len(P)) - 1) ^ (pos | neg)
    frontier = pos
    while frontier:
        neighbors = 0
        for i in _bits(frontier):
            neighbors |= P[i]
        if neighbors & pos:
            raise ValueError("Hall term has no valid extension")
        frontier = neighbors & unseen
        unseen ^= frontier


def _prices(P, Pt, L, terms, scale):
    n = len(L)
    used = [0, 0]
    fees = [[0]*n for _ in range(2)]
    for term in _list(terms, "terms"):
        c, rev, factor, plus, minus = _list(term, "term", 5)
        c = _int(c, "type")
        rev = _int(rev, "orientation")
        factor = _int(factor, "multiplier")
        if c not in (0, 1) or rev not in (0, 1) or factor < 0:
            raise ValueError("Bad term parameters")
        used[c] += factor
        if used[c] > scale:
            raise ValueError("Total multiplier exceeds scale")
        pos = _mask(plus, "positive", n)
        neg = _mask(minus, "negative", n)
        _hall(Pt if rev else P, pos, neg)
        for i in _bits(pos):
            fees[c][i] += factor
        for i in _bits(neg):
            fees[c][i] -= factor
    return [min(fees[0][i], fees[1][i]) if m == 3 else fees[m-1][i]
            for i, m in enumerate(L)]


def _check(P, Pt, L, dual, order):
    if not isinstance(dual, dict) or not {"scale", "num"} <= dual.keys():
        raise ValueError("Missing scale or numerator")
    scale = _int(dual["scale"], "scale")
    num = _int(dual["num"], "num")
    if scale <= 0 or not ({"terms", "weights"} & dual.keys()):
        raise ValueError("Need a positive scale and terms or weights")
    if "terms" in dual:
        w = _prices(P, Pt, L, dual["terms"], scale)
    if "weights" in dual:
        weights = [_int(x, "weight") for x in _list(dual["weights"], "weights", len(P))]
        if "terms" in dual and weights != w:
            raise ValueError("Hall terms and weights disagree")
        w = weights
    if sum(w) != num:
        raise ValueError("Incorrect dual numerator")
    if _path_max(Pt, L, w, order) > scale:
        raise ValueError("Overweight permitted path")
    return -((-num) // scale)


def check_dual(P, Pt, L, dual):
    """Return ceil(num/scale) for a valid certificate, else raise ValueError.

    A certificate supplies either a list of signed integer trip weights or
    Hall terms [type, orientation, multiplier, plus_indices, minus_indices].
    Either way the weights must sum to num and every allowed monochrome
    path must have weight at most scale.
    """
    Pt, order = _graph(P, Pt)
    return _check(P, Pt, _labels(L, len(P)), dual, order)


def neighborhood(P, Pt, L, w, threshold):
    # Price-changing trips are restricted to those close to a Hall boundary.
    anchor = sum(1 << i for i, a in enumerate(w) if a != 0)
    compatible = [sum(1 << i for i, x in enumerate(L) if x & y) for y in range(4)]
    return sum(1 << i for i, l in enumerate(L)
               if w[i] or ((P[i] | Pt[i]) & anchor & compatible[l]).bit_count() <= threshold)
