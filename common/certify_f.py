"""
Propagation of local certificates that a mechanism f (anonymous, neutral, ExPE, SP) is undominated
by any ExPE+SP mechanism.  Triple (k,P_-k,B) KNOWN := every ExPE+SP g weakly dominating f has
G^g_k(P_-k,B) = G^f_k(P_-k,B).  Certificate at profile P: weights w (>=0 on unknown (k,l), free on known)
with  max_{a in E(P)} sum w_{kl} 1[a_k in top_l(R_k)]  <=  sum w_{kl} cum^f_{kl}(P).
"""
import itertools, numpy as np, sys, time, pickle
from scipy.optimize import linprog
from fulllp import Market

def run(M, reps, F, maxit=30, verbose=True, tol=1e-9):
    n,m=M.n,M.m
    E={r:sorted(set(M.sd(o,r) for o in M.orders)) for r in reps}
    def tkey(Pmi,B):
        best=None
        for ti,tr in enumerate(M.tauR):
            k=(tuple(sorted(tr[p] for p in Pmi)), tuple(sorted(M.taus[ti][h] for h in B)))
            if best is None or k<best: best=k
        return best
    levels=list(range(1,m+1)) if n>m else list(range(1,m))
    keys={(ri,k,l):tkey(r[:k]+r[k+1:],M.R[r[k]][:l]) for ri,r in enumerate(reps) for k in range(n) for l in levels}
    allt=set(keys.values()); known=set()
    for it in range(maxit):
        new=0
        for ri,r in enumerate(reps):
            pairs=[(k,l) for k in range(n) for l in levels]
            unk=[p for p in pairs if keys[(ri,)+p] not in known]
            if not unk: continue
            kn=[p for p in pairs if keys[(ri,)+p] in known]
            cols=unk+kn; nc=len(cols); nu=len(unk)
            cum=np.array([sum(F[ri][k,h] for h in M.R[r[k]][:l]) for (k,l) in cols])
            Aub=[]
            for a in E[r]:
                ind=np.array([1.0 if a[k] in M.R[r[k]][:l] else 0.0 for (k,l) in cols])
                Aub.append(list(ind-cum)+[0.0]*nu)
            for u in range(nu):
                row=[0.0]*(nc+nu); row[u]=-1; row[nc+u]=1; Aub.append(row)
            bounds=[(0,1e3)]*nu+[(-1e3,1e3)]*len(kn)+[(0,1)]*nu
            res=linprog([0.0]*nc+[-1.0]*nu,A_ub=np.array(Aub),b_ub=[tol]*len(E[r])+[0]*nu,bounds=bounds,method='highs')
            if res.status: continue
            for u,(k,l) in enumerate(unk):
                if res.x[nc+u]>1e-6 and keys[(ri,k,l)] not in known: known.add(keys[(ri,k,l)]); new+=1
        if verbose: print('  it',it,'new',new,'known',len(known),'/',len(allt)); sys.stdout.flush()
        if not new: break
    return known,allt

if __name__=='__main__':
    from mechs import f_star, f_sharp
    from fulllp import rsd_base
    n,m=int(sys.argv[1]),int(sys.argv[2]); which=sys.argv[3]
    M=Market(n,m); reps=M.reps()
    fun={'rsd':rsd_base,'fstar':f_star,'fsharp':f_sharp}[which]
    F=[fun(M,r) for r in reps]
    k,a=run(M,reps,F)
    print('(%d,%d) %s: certified %d/%d'%(n,m,which,len(k),len(a)))
