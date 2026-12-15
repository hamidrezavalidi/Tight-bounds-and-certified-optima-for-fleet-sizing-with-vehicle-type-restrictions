"""Fixing and repair for three vehicle types: progressive fixing, price refinement and cut-guided repair."""
from time import perf_counter
from .graph import np, ct, addr, ptr, load
from .multi import progress
from .master import refine_price
from .check3 import check


dll=load('color')
dll.colorsnew.argtypes=[ct.c_int,ptr,ptr]
dll.colorsnew.restype=ptr
dll.colorsdelete.argtypes=[ptr]
dll.colorsdelete.restype=None
dll.colorsint.argtypes=[ptr]*4
dll.colorsint.restype=None
dll.colorsfrac.argtypes=[ptr,ptr,ct.c_int,ptr,ptr]
dll.colorsfrac.restype=None


class Oracle:
    def __init__(self,g):
        self.g=g
        self.ptr=dll.colorsnew(g.n,*addr(g.forward,g.backward))
    def __del__(self):
        if getattr(self,'ptr',None):dll.colorsdelete(self.ptr)
    def integer(self,x):
        x=np.ascontiguousarray(x,np.int32)
        if x.shape!=(self.g.n,) or not np.isin(x,[0,1,2]).all():raise ValueError('Invalid choices')
        k=np.empty(3,np.int32)
        p=np.empty((6,self.g.n),np.int32)
        dll.colorsint(self.ptr,*addr(x,k,p))
        if any(not np.all(p[2*c:2*c+2,x==c].sum(axis=1)==k[c]) for c in range(3)):
            raise ArithmeticError('Integer min cut mismatch')
        return int(k.sum()),p.astype(np.int8)
    def fractional(self,y):
        D=1000000
        if y.shape!=(3,self.g.n) or not np.isfinite(y).all():raise ValueError('Invalid shares')
        z=np.ascontiguousarray(np.rint(y.clip(0,1)*D),np.int32)
        k=np.empty(3,np.int64)
        p=np.empty((6,self.g.n),np.int8)
        dll.colorsfrac(self.ptr,*addr(z),D,*addr(k,p))
        if any(not np.all(p[2*c:2*c+2]@cap.astype(np.int64)==k[c]) for c,cap in enumerate(z)):
            raise ArithmeticError('Weighted min cut mismatch')
        return k/D,p


def certificate(g,L,x):
    nxt=np.full(g.n,-1,np.int32)
    costs=[]
    left=[]
    for c in range(3):
        d=g.certificate(x!=c)
        costs.append(d['costs'][0])
        left.append(d['left'][0])
        nxt[x==c]=np.array(d['next'])[x==c]
    return dict(assignment=x.tolist(),labels=list(map(int,L)),next=nxt.tolist(),costs=costs,
                left=left,cost=sum(costs))


def repair(g,L,x,opt,dual,goal,oracle,history,start,until,rounds):
    import gurobipy as gp
    rng=np.random.default_rng(0)
    n=g.n
    col=np.arange(n)
    # Use the incumbent as the default color at each trip. Each variable
    # is a switch to one permitted nondefault color.
    cidx,v=np.where(((np.array(L)[None,:]>>np.arange(3)[:,None])&1) &
                    (np.arange(3)[:,None]!=x))
    base=x[v]
    z=np.eye(3)[x].T
    w=np.array(dual['pair'],np.int8)
    known=set()
    with gp.Env(empty=True) as e:
        e.setParam('OutputFlag',0);e.start()
        with gp.Model(env=e) as M:
            M.Params.Threads=1;M.Params.Method=1
            V=list(M.addVars(len(v),ub=1).values())
            k=list(M.addVars(3,obj=1).values())
            M.addLConstr(gp.quicksum(k)>=goal)
            lookup=np.full(n,-1,int)
            for j,i in enumerate(v):
                if lookup[i]>=0:M.addLConstr(V[lookup[i]]+V[j]<=1)
                lookup[i]=j
            def add(p,c):
                b=p[v]*((cidx==c).astype(np.int8)-(base==c))
                d=int(p[x==c].sum())
                key=(c,b.tobytes(),d)
                if key in known:return 0
                known.add(key)
                I=np.flatnonzero(b)
                expr=gp.LinExpr(b[I].tolist(),[V[j] for j in I])
                M.addLConstr(expr+d<=k[c])
                return 1
            for c in range(3):add(w,c)
            best=x.copy()
            stale=steps=0
            for it in range(rounds):
                if perf_counter()>=until or opt<=goal:break
                steps+=1
                cand=z.argmax(axis=0).astype(np.int32)
                val,p=oracle.integer(cand)
                if val<opt:
                    opt,best,stale=val,cand,0
                    history.append([val,perf_counter()-start,'repair',it])
                    if opt<=goal:break
                else:stale+=1
                if np.any((z>1e-7)&(z<1-1e-7)):
                    _,planes=oracle.fractional(z)
                else:planes=p
                added=sum(add(row,h//2) for h,row in enumerate(planes))
                if not added:
                    for h,row in enumerate(p):add(row,h//2)
                if not it or not stale or stale%20==0 or not added:
                    pot=.001*rng.uniform(.6,1.4,len(v))
                    penalty=pot*((best[v]==base).astype(float)-(best[v]==cidx))
                    M.setAttr('Obj',V,penalty.tolist())
                M.Params.TimeLimit=max(.001,until-perf_counter())
                M.optimize()
                if not M.SolCount:break
                y=np.array(M.getAttr('X',V))
                z.fill(0)
                z[cidx,v]=y
                z[x,col]=1-np.bincount(v,weights=y,minlength=n)
    return best,opt,steps,len(known)


def solve(g,L,seconds=60.,rounds=180,seed=1,warm=None):
    start=perf_counter()
    x,w=progress(g,L,seed)
    x=np.array(x,np.int32)
    oracle=Oracle(g)
    opt,_=oracle.integer(x)
    history=[[opt,perf_counter()-start,'progressive',0]]
    if warm is not None:
        y=np.asarray(warm)
        if (y.shape!=x.shape or y.dtype.kind not in 'iu' or not np.isin(y,[0,1,2]).all()
                or not np.all((np.array(L)>>y.astype(int))&1)):
            raise ValueError('Infeasible input')
        val,_=oracle.integer(y)
        if val<opt:
            opt,x=val,y.astype(np.int32)
            history.append([opt,perf_counter()-start,'input',0])
    goal=sum(w)
    dual=dict(scale=1,weights=w,num=goal)
    until=start+seconds
    if opt>goal and perf_counter()<until:
        d=refine_price(g,L,w,threshold=40,types=3)
        if d:
            dual=d
            goal=(dual['num']+dual['scale']-1)//dual['scale']
    steps=cuts=0
    if opt>goal and perf_counter()<until and rounds:
        x,opt,steps,cuts=repair(g,L,x,opt,dict(pair=w),goal,oracle,history,start,until,rounds)
    d=certificate(g,L,x)
    if d['cost']!=opt:raise ArithmeticError('Reconstruction disagrees')
    d.update(dual=dual,lower=goal,pair=sum(w),steps=steps,cuts=cuts,history=history)
    Pt=[int.from_bytes(r.tobytes(),'little') for r in g.backward]
    check(g.masks(),Pt,L,d)
    d.update(seconds=perf_counter()-start)
    return d
