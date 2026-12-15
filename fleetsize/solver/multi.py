"""Progressive fixing for up to three vehicle types."""
import ctypes as ct
import numpy as np
from .graph import addr, ptr, load


dll = load('multi')
dll.multi.argtypes = [ct.c_int, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, ct.c_int]
dll.multi.restype = ct.c_int


def _details(g, L, seed=1, mode=0):
    n = g.n
    masks = np.asarray(L)
    if not n or masks.shape != (n,) or masks.dtype.kind not in "iu" or not np.all((masks >= 1) & (masks <= 7)):
        raise ValueError("Expected nonempty lists represented by integer masks 1 through 7")
    if mode not in range(5):
        raise ValueError("Expected a mode from 0 through 4")
    labels = np.ascontiguousarray(masks, dtype=np.int32)
    x = np.empty(n, np.int32)
    w = np.empty_like(x)
    order = np.empty_like(x)
    loss = dll.multi(n, *addr(g.forward, g.backward, labels), int(seed),
                     *addr(x, w, order), int(mode))
    if loss < 0 or not np.all((labels >> x) & 1):
        raise RuntimeError(f"Invalid progressive matching, code {loss}")
    return x.tolist(), w.tolist(), order.tolist(), loss


def progress(g, L, seed=1, mode=0):
    """Return a feasible assignment x and original pair-price vector w, both lists.

    Colors are 0, 1, 2. The lower bound is sum(w). Process shorter lists
    first. Within list lengths use chronological (0), reverse (1), shuffled
    (2), or either pivot-centered order (3, 4).
    """
    x, w, _, _ = _details(g, L, seed, mode)
    return x, w
