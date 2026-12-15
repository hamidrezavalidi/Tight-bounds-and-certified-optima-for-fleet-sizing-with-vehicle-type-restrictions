"""Exact verification of a two-type path cover and its Hall witnesses, in pure Python."""


def verify(P, L, data):
    """Validate a binary path-cover certificate on exactly the supplied arcs.

    P[v] is the mask of allowed next trips, with arbitrary vertex numbering.
    L is the independently loaded list of allowed-type masks. This verifier
    does not use transitive completion.
    Returns the certified integer cost, raising ValueError on failure.
    """
    from operator import index

    def integer(x, name):
        try:
            if isinstance(x, bool):
                raise TypeError
            return index(x)
        except TypeError:
            raise ValueError(f"{name} must contain integers") from None

    def ints(xs, name, size=None):
        if not isinstance(xs, (list, tuple)) or (size is not None and len(xs) != size):
            raise ValueError(f"Invalid {name} list or length")
        return [integer(x, name) for x in xs]

    n = len(P)
    if not isinstance(data, dict) or any(k not in data for k in ("labels", "assignment", "next", "left", "cost")):
        raise ValueError("Missing fields in path-cover certificate")
    labels = ints(data["labels"], "labels", n)
    if len(L) != n or any(integer(x, "L") != y or y not in (1, 2, 3) for x, y in zip(L, labels)):
        raise ValueError("List masks disagree with the instance")
    A = ints(data["assignment"], "assignment", n)
    nxt = ints(data["next"], "next", n)
    claimed = integer(data["cost"], "cost")
    left = data["left"]
    if not isinstance(left, (list, tuple)) or len(left) != 2:
        raise ValueError("Need two Hall witnesses")
    classes = [0, 0]
    has_pred = bytearray(n)
    for u, c in enumerate(A):
        if c not in (0, 1) or not (labels[u] & (1 << c)):
            raise ValueError(f"Disallowed assignment at trip {u}")
        classes[c] |= 1 << u
        row = integer(P[u], "P")
        if row < 0 or row >> n or row >> u & 1:
            raise ValueError(f"Invalid supplied arc mask at trip {u}")
        v = nxt[u]
        if v == -1:
            continue
        if not 0 <= v < n or not (row >> v & 1):
            raise ValueError(f"Invalid arc {u} to {v}")
        if A[v] != c:
            raise ValueError(f"Type changes at {u} to {v}")
        if has_pred[v]:
            raise ValueError(f"Multiple predecessors of {v}")
        has_pred[v] = 1
    counts = [0, 0]
    visited = bytearray(n)
    for start in range(n):
        if has_pred[start]:
            continue
        counts[A[start]] += 1
        u = start
        while u != -1:
            if visited[u]:
                raise ValueError("Repeated trip on a path")
            visited[u] = 1
            u = nxt[u]
    if not all(visited):
        raise ValueError("A cycle is not a path")
    if sum(counts) != claimed:
        raise ValueError(f"Reported cost {claimed} differs from path counts {counts}")
    if "costs" in data and ints(data["costs"], "costs", 2) != counts:
        raise ValueError("Reported per-type costs disagree with the path counts")
    for c in (0, 1):
        S = ints(left[c], f"left[{c}]")
        if len(set(S)) != len(S):
            raise ValueError("Duplicate left witness vertex")
        neighbors = 0
        for u in S:
            if not 0 <= u < n or A[u] != c:
                raise ValueError(f"Wrong witness vertex {u} for class {c}")
            neighbors |= integer(P[u], "P")
        deficit = len(S) - (neighbors & classes[c]).bit_count()
        if deficit != counts[c]:
            raise ValueError(f"Hall bound {deficit} differs from path count {counts[c]} in class {c}")
    return claimed
