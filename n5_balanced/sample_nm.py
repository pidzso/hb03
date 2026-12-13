import itertools, random, numpy as np, time, sys
from scipy.optimize import linprog
random.seed(11); n=m=int(sys.argv[3])
R=list(itertools.permutations(range(m))); orders=list(itertools.permutations(range(n)))
def E_of(prof):
    out=set()
    for o in orders:
        av=set(range(m)); a=[0]*n
        for ag in o:
            h=next(x for x in prof[ag] if x in av); a[ag]=h; av.remove(h)
        out.add(tuple(a))
    return sorted(out)
def cert(prof,E,i,l):
    cols=[(k,ll) for k in range(n) for ll in range(1,m)]
    V=np.array([[1.0 if a[k] in prof[k][:ll] else 0.0 for (k,ll) in cols] for a in E])
    D=V[1:]-V[0]
    if D.shape[0]==0: return True
    t=cols.index((i,l)); nc=len(cols)
    # max w_t s.t. D w = 0, 0<=w<=1
    res=linprog(-np.eye(nc)[t],A_eq=D,b_eq=np.zeros(D.shape[0]),bounds=(0,1),method='highs')
    return res.status==0 and -res.fun>1e-7
T=int(sys.argv[1]); tries=int(sys.argv[2]); ok=0; t0=time.time()
for s in range(T):
    others=[random.choice(R) for _ in range(n-1)]
    l=random.randint(1,m-1); B=random.sample(range(m),l)
    good=False
    for _ in range(tries):
        top=B[:]; random.shuffle(top); rest=[h for h in range(m) if h not in B]; random.shuffle(rest)
        prof=[tuple(top+rest)]+others
        if cert(prof,E_of(prof),0,l): good=True; break
    ok+=good
print('n=m=%d: %d/%d random (P_-i,B) settled by a single-profile certificate (<=%d rankings tried), %.0fs'%(n,ok,T,tries,time.time()-t0))
