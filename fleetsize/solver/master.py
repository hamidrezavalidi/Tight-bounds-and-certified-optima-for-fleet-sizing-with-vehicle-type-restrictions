"""Small linear programs in the space of type assignments: the master problem of the repair phase, and a price
refinement on a small induced network."""
from contextlib import ExitStack
import numpy as np


class Master:
    def __init__(self, L, goal, backend):
        self.flex = np.flatnonzero(L == 3)
        self.fixed = [np.flatnonzero(L == c) for c in (1, 2)]
        self.m = len(self.flex)
        self.goal = goal
        self.backend = backend
        self.rows = []
        self.known = set()
        self.context = ExitStack()

    def __enter__(self):
        if self.backend == 'gurobi':
            import gurobipy as gp
            self.gp = gp
            env = self.context.enter_context(gp.Env(empty=True))
            env.setParam("OutputFlag", 0)
            env.start()
            self.env = env
            M = self.context.enter_context(gp.Model(env=env))
            self.M = M
            M.Params.Threads = 1
            M.Params.Method = 1
            self.x = list(M.addVars(self.m, ub=1).values())
            self.k = list(M.addVars(2, obj=1).values())
            self.floor = M.addLConstr(self.k[0] + self.k[1] >= self.goal)
        return self

    def __exit__(self, *args):
        self.context.close()

    def add(self, p, c):
        # z_B = x, z_A = 1 - x on flexible trips.
        b = p[self.flex] * (1 if c else -1)
        d = int(p[self.fixed[c]].sum()) + (0 if c else int(p[self.flex].sum()))
        key = c, b.tobytes(), d
        if key in self.known:
            return False
        self.known.add(key)
        J = np.flatnonzero(b)
        if self.backend == 'gurobi':
            expr = self.gp.LinExpr(b[J].tolist(), [self.x[j] for j in J])
            self.M.addLConstr(expr+d <= self.k[c])
        else:
            self.rows.append((np.append(J,self.m+c), np.append(b[J],-1), -d))
        return True

    def optimize(self, penalty, seconds):
        if self.backend == 'gurobi':
            M = self.M
            M.Params.TimeLimit = max(.001, seconds)
            if penalty is not None:
                M.setAttr('Obj', self.x, penalty.tolist())
            M.optimize()
            return np.array(M.getAttr('X', self.x)) if M.SolCount else None
        from scipy.sparse import csr_matrix
        from scipy.optimize import linprog
        if penalty is not None:
            self.cost = np.r_[penalty,1.,1.]
        m = self.m
        rows = self.rows + [([m,m+1], [-1,-1], -self.goal)]
        idx, vals, rhs = zip(*rows)
        offsets = np.cumsum([0] + [len(I) for I in idx])
        A = csr_matrix((np.concatenate(vals), np.concatenate(idx), offsets),
                       shape=(len(rows),m+2))
        used = np.unique(A.indices)
        bounds = np.zeros((len(used),2))
        bounds[:,1] = np.where(used<m,1.,np.inf)
        result = linprog(self.cost[used], A_ub=A[:,used], b_ub=rhs,
                         bounds=bounds, method='highs-ds',
                         options={'time_limit':max(.001,seconds)})
        if not result.success:
            return None
        y = (self.cost < 0).astype(float)
        y[used] = result.x
        return y[:m]


def refine_price(g,L,w,threshold=40,seconds=5.0,types=2):
    """Search for an improving dual on a small induced network using HiGHS.

    Price variables are shared by allowed types. Each has a bounded incoming
    and outgoing potential per type. All proposals undergo a full DAG check.
    """
    from scipy.sparse import coo_matrix
    from scipy.optimize import linprog
    from .prices import neighborhood
    from .prices import _bits, _path_max
    P = g.masks()
    Pt = [int.from_bytes(r.tobytes(),'little') for r in g.backward]
    if types==2:
        U = neighborhood(P, Pt, L, w, threshold)
    elif types==3:
        anchor=sum(1<<i for i,p in enumerate(w) if p)
        compatible=[sum(1<<i for i,m in enumerate(L) if m&c) for c in range(8)]
        U=sum(1<<i for i,m in enumerate(L)
              if w[i] or ((P[i]|Pt[i]) & anchor & compatible[m]).bit_count()<=threshold)
    else:
        raise ValueError('Unsupported number of types')
    active = list(_bits(U))
    if len(active) > 6000:
        return None
    h = len(active)
    # Limit memory before materializing arcs. Both signs of node prices allowed.
    if sum((P[i]&U).bit_count() for i in active) > 600000:
        return None
    ii, jj, vals, rhs = [], [], [], []
    def row(a,b):
        ii.extend([len(rhs)]*len(a))
        jj.extend(a)
        vals.extend(b)
        rhs.append(0.)
    index = {v:i for i,v in enumerate(active)}
    count = h
    for c in (1<<k for k in range(types)):
        V = sum(1<<i for i in active if L[i]&c)
        ind = {v:count+2*i for i,v in enumerate(_bits(V))}
        count += 2*len(ind)
        for i,u in ind.items():
            # price + in <= out, out <= in at every successor
            row([index[i],u,u+1],[1.,1.,-1.])
            for j in _bits(P[i]&V):
                row([u+1,ind[j]],[1.,-1.])
    mat = coo_matrix((vals,(ii,jj)),shape=(len(rhs),count)).tocsr()
    bnd = np.zeros((count,2))
    bnd[:h,0] = -1
    bnd[:,1] = 1
    result = linprog(np.r_[-np.ones(h),np.zeros(count-h)], A_ub=mat, b_ub=rhs,
                     bounds=bnd, method='highs-ds', options={'time_limit':seconds})
    if not result.success:
        return None
    D = 60
    weights = [0]*g.n
    for v,z in zip(active,result.x):
        weights[v] = round(float(z)*D)
    if sum(weights)<=sum(w)*D:
        return None
    if types==2:
        if _path_max(Pt,L,weights,range(g.n))>D:return None
    else:
        from .check3 import price_ok
        if not price_ok(Pt,L,weights,D):return None
    return dict(scale=D,num=sum(weights),weights=weights)
