"""Time-space network of a timetable, the fleet of one vehicle type as a maximum flow, and the multi-type model.

Network   one node per terminal and event time (a trip start, or a trip end plus layover); trip arcs, waiting arcs
          along each terminal's time line, and deadhead arcs from an arrival to the first departure it can reach at
          every other terminal, keeping for each such departure only the latest arrival that reaches it.  Trip j can
          follow trip i if end_i + layover + deadhead time <= start_j; deadhead times are great-circle distances
          driven at a fixed speed.
Model     one flow per vehicle type; trip arcs only for the types a trip allows; every trip covered exactly once;
          the objective counts the vehicles entering the network (the aggregated formulation of the bus-scheduling
          literature).
"""
import itertools, time
import numpy as np
from scipy.sparse import coo_matrix

SPEED = 25.0      # km/h for deadheading
LAYOVER = 3.0     # minutes after every trip


def build(rows, speed=SPEED, layover=LAYOVER):
    """The time-space network of the trips (see the module description)."""
    n = len(rows); S = np.array([r[0] for r in rows]); R = np.array([r[1] for r in rows]) + layover      # start, ready time
    coords = sorted({r[2] for r in rows} | {r[3] for r in rows}); tid = {c: i for i, c in enumerate(coords)}; T = len(coords)
    O = np.array([tid[r[2]] for r in rows]); D = np.array([tid[r[3]] for r in rows])
    la = np.radians([c[0] for c in coords]); lo = np.radians([c[1] for c in coords])
    h = np.sin((la[None, :] - la[:, None]) / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin((lo[None, :] - lo[:, None]) / 2) ** 2
    dh = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1))) / speed * 60.0
    times = []; offset = np.zeros(T + 1, dtype=np.int64); dep_t = []; arr_t = []
    for s in range(T):
        d = np.unique(S[O == s]); r_ = np.unique(R[D == s]); dep_t.append(d); arr_t.append(r_)
        t = np.unique(np.concatenate([d, r_])); times.append(t); offset[s + 1] = offset[s] + len(t)
    N = int(offset[T])
    node = lambda s, t: offset[s] + np.searchsorted(times[s], t)
    trip_tail = np.array([node(O[i], S[i]) for i in range(n)]); trip_head = np.array([node(D[i], R[i]) for i in range(n)])
    w_tail = np.concatenate([offset[s] + np.arange(len(times[s]) - 1) for s in range(T)]) if N > T else np.zeros(0, dtype=np.int64); w_head = w_tail + 1
    dt = []; dhd = []
    has_dep = [s for s in range(T) if len(dep_t[s])]; has_arr = [s for s in range(T) if len(arr_t[s])]
    for s in has_arr:
        ta = arr_t[s]; ns_ = offset[s] + np.searchsorted(times[s], ta)
        for r in has_dep:
            if r == s: continue
            j = np.searchsorted(dep_t[r], ta + dh[s, r] - 1e-9); ok = j < len(dep_t[r])
            if not ok.any(): continue
            jj = j[ok]; nn = ns_[ok]; last = np.r_[jj[1:] != jj[:-1], True]            # latest arrival for each first match
            dt.append(nn[last]); dhd.append(offset[r] + np.searchsorted(times[r], dep_t[r][jj[last]]))
    d_tail = np.concatenate(dt) if dt else np.zeros(0, dtype=np.int64); d_head = np.concatenate(dhd) if dhd else np.zeros(0, dtype=np.int64)
    first = offset[:-1][np.diff(offset) > 0]; last_ = offset[1:][np.diff(offset) > 0] - 1
    return dict(n=n, T=T, N=N, trip=(trip_tail, trip_head), wait=(w_tail, w_head), dead=(d_tail, d_head), first=first, last=last_)


def node_times(g, rows, layover=LAYOVER):
    """Time of every network node."""
    t = np.full(g['N'], np.nan); t[g['trip'][0]] = np.array([r[0] for r in rows]); t[g['trip'][1]] = np.array([r[1] for r in rows]) + layover
    assert not np.isnan(t).any(); return t


def _flow_graph(g, members):
    from scipy.sparse import csr_matrix
    N = g['N']; src, snk = N, N + 1; big = len(members)
    sup = np.bincount(g['trip'][1][members], minlength=N); dem = np.bincount(g['trip'][0][members], minlength=N)
    sn = np.nonzero(sup)[0]; dn = np.nonzero(dem)[0]
    r = np.concatenate([np.full(len(sn), src), g['wait'][0], g['dead'][0], dn]); c = np.concatenate([sn, g['wait'][1], g['dead'][1], np.full(len(dn), snk)])
    cap = np.concatenate([sup[sn], np.full(len(g['wait'][0]), big), np.full(len(g['dead'][0]), big), dem[dn]]).astype(np.int32)
    return csr_matrix((cap, (r, c)), shape=(N + 2, N + 2)), src, snk


def fleet_of(g, members):
    """Minimum fleet of one vehicle type serving the trips in members: number of trips minus the largest number of
    link-ups, a maximum flow from trip ends to trip starts."""
    from scipy.sparse.csgraph import maximum_flow
    members = np.asarray(members); k = len(members)
    if k == 0: return 0
    G, src, snk = _flow_graph(g, members)
    return k - int(maximum_flow(G, src, snk, method='dinic').flow_value)


def fleet_and_peak(g, members):
    """Fleet of one type and a peak set: trips of that type no two of which can share a vehicle, as many as the
    fleet (read off the minimum cut of the link-up flow).  Returns (fleet, peak trips)."""
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order
    members = np.asarray(members); k = len(members)
    if k == 0: return 0, members
    G, src, snk = _flow_graph(g, members); res = maximum_flow(G, src, snk, method='dinic'); N = g['N']
    R = (G - res.flow).tocsr(); R.data = (R.data > 0).astype(np.int8); R.eliminate_zeros()
    reach = np.zeros(N + 2, dtype=bool); reach[breadth_first_order(R, src, directed=True, return_predecessors=False)] = True
    peak = members[reach[g['trip'][1][members]] & ~reach[g['trip'][0][members]]]
    return k - int(res.flow_value), peak


def model(g, L, types):
    """The multi-type model  min cost.x, A x = b, x >= 0.  Returns (A, b, cost, cover, pull) where cover[i, c] is the
    column of trip i's arc for type c (-1 if not allowed) and pull[c] are the pull-out columns of type c."""
    n, N = g['n'], g['N']; rows = []; cols = []; vals = []; cost = []; nv = 0; cover = np.full((n, types), -1, dtype=np.int64); pull = []
    for c in range(types):
        ok = np.where((L >> c) & 1)[0]
        for kind, (tl, hd) in (('trip', (g['trip'][0][ok], g['trip'][1][ok])), ('wait', g['wait']), ('dead', g['dead'])):
            k = len(tl); idx = nv + np.arange(k)
            rows += [c * N + tl, c * N + hd]; cols += [idx, idx]; vals += [-np.ones(k), np.ones(k)]; cost.append(np.zeros(k))
            if kind == 'trip': cover[ok, c] = idx
            nv += k
        k = len(g['first']); idx = nv + np.arange(k); rows.append(c * N + g['first']); cols.append(idx); vals.append(np.ones(k)); cost.append(np.ones(k)); pull.append(idx); nv += k
        k = len(g['last']); idx = nv + np.arange(k); rows.append(c * N + g['last']); cols.append(idx); vals.append(-np.ones(k)); cost.append(np.zeros(k)); nv += k
    r0 = types * N
    for c in range(types):
        ok = np.where(cover[:, c] >= 0)[0]; rows.append(r0 + ok); cols.append(cover[ok, c]); vals.append(np.ones(len(ok)))
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(types * N + n, nv)).tocsr()
    return A, np.concatenate([np.zeros(types * N), np.ones(n)]), np.concatenate(cost), cover, pull


def shares(cover, x):
    """z[i, c] = flow of type c through trip i's arc (0 where c is not allowed)."""
    return np.clip(np.where(cover >= 0, x[np.maximum(cover, 0)], 0.0), 0.0, 1.0)


def parse_params(text):
    """'Name=value,Name=value' as a dictionary of solver parameters."""
    out = {}
    for item in [t for t in text.split(',') if t]:
        k_, v_ = item.split('='); out[k_] = float(v_) if '.' in v_ else int(v_)
    return out


def solve(A, b, cost, integer, solver, tl, logfile=None, params=None, trace=None, ub=None, duals=None, cutoff=None):
    """One LP or integer program  min cost.x, A x = b, 0 <= x <= ub.  Returns (status, objective, bound, x).
    solver: 'gurobi' or 'highs' (SciPy).  trace collects (seconds, value) for every new incumbent (Gurobi);
    duals, if given, receives the row duals 'y' of an LP and the raw solver status."""
    if solver == 'gurobi':
        import gurobipy as gp
        m = gp.Model(); m.Params.OutputFlag = 0
        if logfile: m.Params.LogFile = logfile; m.Params.OutputFlag = 1; m.Params.LogToConsole = 0
        if tl: m.Params.TimeLimit = tl
        for k_, v_ in (params or {}).items(): m.setParam(k_, v_)
        x = m.addMVar(len(cost), lb=0.0, ub=(ub if ub is not None else gp.GRB.INFINITY), vtype=gp.GRB.INTEGER if integer else gp.GRB.CONTINUOUS, obj=cost); con = m.addMConstr(A, x, '=', b)
        if cutoff is not None: m.Params.Cutoff = cutoff
        if trace is not None:
            def cb(model_, where):
                if where == gp.GRB.Callback.MIPSOL: trace.append((round(model_.cbGet(gp.GRB.Callback.RUNTIME), 2), round(model_.cbGet(gp.GRB.Callback.MIPSOL_OBJ))))
            m.optimize(cb)
        else: m.optimize()
        ok = m.SolCount > 0
        if duals is not None and not integer and ok: duals['y'] = np.array(con.Pi)
        if duals is not None: duals['status'] = int(m.Status)
        return (0 if m.Status == gp.GRB.OPTIMAL else 1), (m.ObjVal if ok else None), (m.ObjBound if integer else None), (x.X if ok else None)
    if not integer and duals is not None:
        from scipy.optimize import linprog
        bnd = [(0, None if ub is None else (ub if np.isscalar(ub) else ub[j])) for j in range(len(cost))] if ub is not None and not np.isscalar(ub) else (0, ub)
        res = linprog(cost, A_eq=A, b_eq=b, bounds=bnd, method='highs')
        duals['y'] = np.array(res.eqlin.marginals) if res.status == 0 else None; duals['status'] = int(res.status)
        return int(res.status), (res.fun if res.status == 0 else None), None, (res.x if res.status == 0 else None)
    from scipy.optimize import milp, LinearConstraint, Bounds
    res = milp(c=cost, constraints=LinearConstraint(A, b, b), bounds=Bounds(0, ub if ub is not None else np.inf), integrality=np.ones(len(cost)) if integer else None, options=dict(time_limit=tl) if tl else None)
    if duals is not None: duals['status'] = int(res.status)
    return int(res.status), (res.fun if res.x is not None else None), getattr(res, 'mip_dual_bound', None), res.x


class LP:
    """Persistent LP  min cost.x, A x = b, 0 <= x <= hi, re-solved after the costs or bounds of single columns change."""
    def __init__(self, A, b, cost, solver, params=None, hi=None):
        self.solver = solver; self.nv = len(cost); self.nsolves = 0; hi = np.full(self.nv, np.inf) if hi is None else np.asarray(hi, float)
        if solver == 'gurobi':
            import gurobipy as gp
            self.gp = gp; self.m = gp.Model(); self.m.Params.OutputFlag = 0
            for k_, v_ in (params or {}).items(): self.m.setParam(k_, v_)
            self.x = self.m.addMVar(self.nv, lb=0.0, ub=np.where(np.isfinite(hi), hi, gp.GRB.INFINITY), obj=np.asarray(cost, float)); self.con = self.m.addMConstr(A, self.x, '=', b)
        else:
            import highspy
            Ac = A.tocsc(); lp = highspy.HighsLp(); lp.num_col_ = Ac.shape[1]; lp.num_row_ = Ac.shape[0]; lp.col_cost_ = np.asarray(cost, float)
            lp.col_lower_ = np.zeros(self.nv); lp.col_upper_ = np.where(np.isfinite(hi), hi, highspy.kHighsInf); lp.row_lower_ = np.asarray(b, float); lp.row_upper_ = np.asarray(b, float)
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = Ac.indptr; lp.a_matrix_.index_ = Ac.indices; lp.a_matrix_.value_ = Ac.data
            self.h = highspy.Highs(); self.h.setOptionValue('output_flag', False); self.h.passModel(lp)
    def set_cost(self, j, v):
        if self.solver == 'gurobi': self.x[[int(j)]].setAttr('Obj', float(v))
        else: self.h.changeColCost(int(j), float(v))
    def set_bounds(self, j, lo, hi):
        if self.solver == 'gurobi': self.x[[int(j)]].setAttr('LB', float(lo)); self.x[[int(j)]].setAttr('UB', float(hi))
        else: self.h.changeColBounds(int(j), float(lo), float(hi))
    def time_limit(self, seconds):
        if self.solver == 'gurobi': self.m.Params.TimeLimit = float(seconds)
        else: self.h.setOptionValue('time_limit', float(seconds))
    def solve(self, method=None):
        """Returns (status, objective, x, duals); status is 'optimal', 'infeasible' or 'other'.
        method (Gurobi): None for the first solve, 0 (primal simplex) after cost changes, 1 (dual simplex) after bound changes."""
        self.nsolves += 1
        if self.solver == 'gurobi':
            if method is not None: self.m.Params.Method = method
            self.m.optimize(); st = self.m.Status; G = self.gp.GRB
            if st == G.OPTIMAL: return 'optimal', float(self.m.ObjVal), np.array(self.x.X), np.array(self.con.Pi)
            return ('infeasible' if st in (G.INFEASIBLE, G.INF_OR_UNBD) else 'other'), None, None, None
        self.h.run(); st = self.h.modelStatusToString(self.h.getModelStatus())
        if 'Optimal' in st: sol = self.h.getSolution(); return 'optimal', float(self.h.getInfo().objective_function_value), np.array(sol.col_value), np.array(sol.row_dual)
        return ('infeasible' if 'Infeasible' in st else 'other'), None, None, None
    def close(self):
        if self.solver == 'gurobi': self.m.dispose()


class Evaluator:
    """Exact fleet of an assignment (array of types per trip), with a cache per (type, member set)."""
    def __init__(self, g, types): self.g = g; self.types = types; self.cache = {}; self.calls = 0
    def fleet(self, c, members):
        key = (c, hash(members.tobytes()))
        if key not in self.cache: self.cache[key] = fleet_of(self.g, members); self.calls += 1
        return self.cache[key]
    def vec(self, assign): return [self.fleet(c, np.where(assign == c)[0]) for c in range(self.types)]
    def total(self, assign): return int(sum(self.vec(assign)))


def candidates(L, z, k, types):
    """Named assignments rounded from LP shares z (0 where not allowed): largest share; for every order of the types the
    first allowed type (the priority rule), the first type with a positive share, and the first type whose share
    reaches 0.5, 0.4, 1/3 or 0.25.  k (the LP budgets) is not used by these rules."""
    allowed = ((L[:, None] >> np.arange(types)) & 1).astype(bool); out = []
    zz = np.where(allowed, z, -1.0); amax = zz.argmax(axis=1); out.append(('share', amax))
    for order in itertools.permutations(range(types)):
        o = np.array(order); tag = ''.join(map(str, order))
        out.append(('prio' + tag, o[allowed[:, o].argmax(axis=1)]))
        pos = (zz[:, o] > 1e-6); out.append(('supp' + tag, np.where(pos.any(axis=1), o[pos.argmax(axis=1)], amax)))
        for th in (0.5, 0.4, 1 / 3 - 1e-9, 0.25):
            hit = (zz[:, o] >= th - 1e-9); out.append(('th%.2f_%s' % (th, tag), np.where(hit.any(axis=1), o[hit.argmax(axis=1)], amax)))
    seen = set(); uniq = []
    for name, asg in out:
        h = hash(asg.astype(np.int8).tobytes())
        if h not in seen: seen.add(h); uniq.append((name, asg.astype(np.int64)))
    return uniq


def improve(ev, g, L, z, assign, value, budget_s, max_evals=600):
    """Local search: move one trip out of a type's peak set to another allowed type; keep the move if the total fleet
    drops.  Returns (value, assignment, statistics)."""
    types = ev.types; assign = assign.copy(); t0 = time.time(); evals = moves = 0; improved = True
    while improved and time.time() - t0 < budget_s and evals < max_evals:
        improved = False; cur = ev.vec(assign); cand = []
        for c in range(types):
            mem = np.where(assign == c)[0]
            if len(mem) == 0: continue
            _, peak = fleet_and_peak(g, mem)
            for i in peak:
                for c2 in range(types):
                    if c2 != c and (L[i] >> c2) & 1: cand.append((-(z[i, c2] - z[i, c]), int(i), c, c2))
        for _, i, c, c2 in sorted(cand):
            if time.time() - t0 >= budget_s or evals >= max_evals: break
            assign[i] = c2; v = sum(cur[c3] for c3 in range(types) if c3 not in (c, c2)) + ev.fleet(c, np.where(assign == c)[0]) + ev.fleet(c2, np.where(assign == c2)[0]); evals += 1
            if v < value: value = int(v); moves += 1; improved = True; break
            assign[i] = c
    return int(value), assign, dict(ls_evals=evals, ls_moves=moves)
