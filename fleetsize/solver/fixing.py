"""Progressive fixing: trips take a type one at a time, in departure order, and the matching is repaired by
augmenting paths after every choice."""
from .graph import ct, np, addr, ptr, load


dll=load('fixing')
dll.fix.argtypes=[ct.c_int]+[ptr]*4+[ct.c_int,ptr,ptr,ct.c_int,ptr]


def fix(g,L,match,mode=0,seed=1,bias=0):
    n=g.n
    ll=np.ascontiguousarray(L,np.int32)
    links=np.ascontiguousarray(match['next'],np.int32)
    x=np.zeros(n,np.int32)
    stats=np.zeros(2,np.int32)
    order=np.arange(n,dtype=np.int32)
    if mode==1:order=order[::-1].copy()
    elif mode==2:np.random.default_rng(seed).shuffle(order)
    elif mode>=3:
        on=np.array(match['left'][0])
        pivot=int(min(on))
        if mode==4:pivot+=match['cost']//2
        order=order[np.argsort(abs(order-pivot))]
    assert ll.shape==links.shape==(n,) and (ll>=1).all() and (ll<=3).all()
    assert 0<=bias<=2 and np.all((links>=-1)&(links<n))
    loss=dll.fix(n,*addr(g.forward,g.backward,ll,links),seed,*addr(x,order),bias,*addr(stats))
    if loss<0:raise RuntimeError(loss)
    d=g.certificate(x)
    assert d['cost']<=match['cost']+loss
    assert np.all((ll>>x)&1)
    d['labels']=list(L)
    return d,stats.tolist(),loss
