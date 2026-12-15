"""A last repair stage for three types that also seeks a price certificate matching the schedule."""
from time import perf_counter
from .three import np, Oracle, certificate, check
from .check3 import price_ok


def prove(multipliers,ws,rows,L,Pt):
    # Extract a price using nonnegative multipliers of divided Hall inequalities.
    D=10**8
    u=np.zeros((3,len(L)),np.int64)
    tot=[0,0,0]
    peak=max(abs(v) for v in multipliers)
    if not peak:return None
    for val,(c,p) in zip(multipliers,rows):
        t=int(round(max(val,0)/peak*D))
        tot[c]+=t
        u[c]+=t*p.astype(np.int64)
    D=max(tot)
    if not D:return None
    for c in range(3):u[c,(np.array(L)&(1<<c))==0]=2*D+1
    w=(D*ws.astype(np.int64)+u.min(axis=0)).tolist()
    if sum(w)<=D*sum(ws.tolist()) or not price_ok(Pt,L,w,D):
        return None
    return dict(weights=w,scale=D,num=sum(w))


def run(seconds,seed,*,instance):
    """instance = (graph, labels, solution with a unit-scale price certificate).  Returns an improved solution."""
    import gurobipy as gp
    g,L,original=instance
    Pt=[int.from_bytes(row.tobytes(),'little') for row in g.backward]
    check(g.masks(),Pt,L,original)
    dual=original['dual']
    if dual['scale']!=1:raise ValueError('Expected unit scale')
    w=np.array(dual['weights'],np.int8)
    goal=dual['num']
    t=perf_counter()
    rng=np.random.default_rng(seed)
    E=Oracle(g)
    n=g.n
    x=np.array(original['assignment'],np.int32)
    best=x.copy()
    opt=original['cost']
    hist=[[opt,0.,'input',0]]
    ind=np.arange(n)
    C,V=np.where(((np.array(L)[None,:]>>np.arange(3)[:,None])&1)&(np.arange(3)[:,None]!=x))
    base=x[V]
    z=np.eye(3)[x].T
    seen=set()
    rows=[]
    stale=0
    with gp.Env(empty=True) as e:
        e.setParam('OutputFlag',0);e.start()
        with gp.Model(env=e) as M:
            M.Params.Threads=1
            M.Params.Method=1
            M.Params.InfUnbdInfo=1
            M.Params.DualReductions=0
            X=list(M.addVars(len(V),ub=1).values())
            nxt=np.full(n,-1,int)
            for h,i in enumerate(V):
                if nxt[i]>=0:M.addLConstr(X[h]+X[nxt[i]]<=1)
                nxt[i]=h
            cons=[]
            def add(c,p):
                a=p-w
                b=a[V]*((C==c).astype(np.int8)-(base==c))
                rhs=-int(a[x==c].sum())
                key=(c,b.tobytes(),rhs)
                if key in seen:return 0
                seen.add(key)
                J=np.flatnonzero(b)
                Mexp=gp.LinExpr(b[J].tolist(),[X[h] for h in J])
                con=M.addLConstr(Mexp<=rhs)
                cons.append(con)
                rows.append((c,a))
                return 1
            for it in range(600):
                if opt<=goal or perf_counter()-t>=seconds:break
                cand=z.argmax(axis=0).astype(np.int32)
                value,p=E.integer(cand)
                stale+=1
                if value<opt:
                    opt,best,stale=value,cand.copy(),0
                    hist.append([value,perf_counter()-t,'repair',it])
                    if opt<=goal:break
                added=sum(add(h//2,row) for h,row in enumerate(p))
                frac=np.count_nonzero((z>1e-7)&(z<1-1e-7))
                if frac:
                    _,planes=E.fractional(z)
                    added+=sum(add(h//2,row) for h,row in enumerate(planes))
                if it%12==0 or not stale or not added:
                    # A selected switch to a third color also costs a change.
                    penalty=rng.uniform(.35,1.65,len(V))*((best[V]==base).astype(float)-(best[V]==C))
                    M.setAttr('Obj',X,penalty.tolist())
                M.Params.TimeLimit=max(.01,seconds-(perf_counter()-t))
                M.optimize()
                if M.Status==gp.GRB.INFEASIBLE:
                    price=prove(M.getAttr('FarkasDual',cons),w,rows,L,Pt)
                    if price:
                        dual=price;goal=-((-price['num'])//price['scale'])
                    break
                if not M.SolCount:break
                y=np.array(M.getAttr('X',X))
                z.fill(0);z[C,V]=y;z[x,ind]=1-np.bincount(V,weights=y,minlength=n)
    d=certificate(g,L,best)
    d.update(dual=dual,lower=goal,history=hist,steps=it+1,cuts=len(rows),n=g.n)
    check(g.masks(),Pt,L,d)
    d.update(seconds=perf_counter()-t)
    return d
