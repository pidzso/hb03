"""Deterministic replay of the propagation at n=m=5 with EXACT rational verification of every
LP certificate (unit certificates were already exact integer checks in cert55.c).
Records, for every newly certified key, the profile index, the exact weight vector and the
keys used with free sign (which must have been known before)."""
import numpy as np, sys, time, pickle
from fractions import Fraction
from scipy.optimize import linprog
from prop55 import load
def nullspace(A,ncol):
    A=[row[:] for row in A]; piv=[]; r=0
    for c in range(ncol):
        p=next((i for i in range(r,len(A)) if A[i][c]!=0),None)
        if p is None: continue
        A[r],A[p]=A[p],A[r]; pv=A[r][c]; A[r]=[v/pv for v in A[r]]
        for i in range(len(A)):
            if i!=r and A[i][c]!=0:
                f=A[i][c]; A[i]=[a-f*b for a,b in zip(A[i],A[r])]
        piv.append(c); r+=1
        if r==len(A): break
    free=[c for c in range(ncol) if c not in piv]; out=[]
    for fc in free:
        v=[Fraction(0)]*ncol; v[fc]=Fraction(1)
        for i,pc in enumerate(piv): v[pc]=-A[i][fc]
        out.append(v)
    return out
prof=load()
U=set(np.fromfile('uncert_keys55.bin',dtype=np.uint64).tolist())
known=set(); order=[]; nfail=0
def exact_cert(D, cols, unk_idx, x):
    # try rationalising the LP solution
    w=[Fraction(float(v)).limit_denominator(10**6) for v in x[:len(cols)]]
    Dw=[sum(int(D[r,cols[c]])*w[c] for c in range(len(cols)) if w[c]!=0) for r in range(D.shape[0])]
    ok=all(v==0 for v in Dw) and all(w[u]>=0 for u in unk_idx)
    if ok: return w
    # fallback: exact rational nullspace of D restricted to the support of the LP vector
    supp=[c for c in range(len(cols)) if abs(x[c])>1e-9]
    A=[[Fraction(int(D[r,cols[c]])) for c in supp] for r in range(D.shape[0])]
    ns=nullspace(A,len(supp))
    if len(ns)==1:
        v=ns[0]; sign=1 if sum(float(v[t])*x[supp[t]] for t in range(len(supp)))>0 else -1
        w=[Fraction(0)]*len(cols)
        for t,c in enumerate(supp): w[c]=v[t]*sign
        if all(w[u]>=0 for u in unk_idx): return w
    return None
t=time.time()
for it in range(5):
    new=0
    for pi,(p,keys,Ea) in enumerate(prof):
        keys=[int(k) for k in keys]
        unk=[c for c in range(20) if keys[c] in U and keys[c] not in known]
        if not unk: continue
        kn=[c for c in range(20) if c not in unk]
        V=np.zeros((len(Ea),20),dtype=int)
        for c in range(20):
            k,l=divmod(c,4); V[:,c]=(Ea[:,k]<l+1)
        D=V[1:]-V[0]
        if D.shape[0]==0:
            for c in unk: known.add(keys[c]); order.append((pi,keys[c],'trivial')); new+=1
            continue
        r=np.linalg.matrix_rank(D)
        if not any(np.linalg.matrix_rank(np.delete(D,c,axis=1))==r for c in unk): continue
        cols=unk+kn; nu=len(unk); nc=len(cols)
        Aeq=np.hstack([D[:,cols],np.zeros((D.shape[0],nu))]); Aub=np.zeros((nu,nc+nu))
        for u in range(nu): Aub[u,u]=-1; Aub[u,nc+u]=1
        res=linprog(np.r_[np.zeros(nc),-np.ones(nu)],A_ub=Aub,b_ub=np.zeros(nu),A_eq=Aeq,b_eq=np.zeros(D.shape[0]),
                    bounds=[(0,100)]*nu+[(-100,100)]*len(kn)+[(0,1)]*nu,method='highs')
        if res.status: continue
        targets=[u for u in range(nu) if res.x[nc+u]>1e-6]
        if not targets: continue
        w=exact_cert(D,cols,list(range(nu)),res.x)
        if w is None: nfail+=1; continue
        for u in range(nu):
            if w[u]>0 and keys[unk[u]] not in known:
                known.add(keys[unk[u]]); new+=1
                order.append((pi,keys[unk[u]],[(cols[c],w[c]) for c in range(nc) if w[c]!=0]))
    print('pass',it,'new',new,'known',len(known),'/',len(U),'exact-rationalisation failures',nfail,round(time.time()-t,1)); sys.stdout.flush()
    if new==0: break
pickle.dump(order,open('exact_certs55.pkl','wb'))
print('DONE: all certified exactly' if known==U else 'NOT all certified: %d missing'%len(U-known))
