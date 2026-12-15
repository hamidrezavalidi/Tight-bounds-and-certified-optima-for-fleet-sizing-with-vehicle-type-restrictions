"""Bindings of the native baselines after Wright (1989), see fleetsize/native/wright.cpp."""
import ctypes as ct
from .solver.graph import load

P = ct.c_void_p


def library():
    lib = load('wright')
    lib.wright_cost.argtypes = [ct.c_int, P, P, P, ct.c_int, P]; lib.wright_cost.restype = ct.c_int
    lib.wright_d.argtypes = [ct.c_int, P, P, P, ct.c_int, P, P]; lib.wright_d.restype = ct.c_int
    lib.wright_l.argtypes = [ct.c_int, P, P, P, ct.c_int, ct.c_int, ct.c_double, ct.c_int, P, P]; lib.wright_l.restype = ct.c_int
    lib.wright_a.argtypes = [ct.c_int, P, P, P, ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_longlong, P, P]; lib.wright_a.restype = ct.c_int
    return lib
