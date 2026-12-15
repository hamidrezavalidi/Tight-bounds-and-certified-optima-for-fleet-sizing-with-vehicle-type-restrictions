"""Fixing and repair: a matching-based solver with price certificates for two and three vehicle types.

    from fleetsize.solver import Graph, solve_two, solve_three
    g = Graph(trips)                     # trips sorted by start time, see fleetsize.timetable
    result = solve_two(g, labels)        # labels: 1 = A only, 2 = B only, 3 = either
    result = solve_three(g, labels)      # labels: bitmasks 1..7 over types A, B, C

Both return a dictionary with the assignment (0, 1, 2 for types A, B, C), the fleet 'cost', the fleet per type
'costs', the certified lower bound 'lower' and its price certificate 'dual' (integer 'weights' and 'scale').
"""
from .graph import Graph
from .two_types import solve as solve_two
from .three_types import quality as solve_three
