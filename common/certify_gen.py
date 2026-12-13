"""Certificate propagation for general (n,m), n>=m (null object = index m, ranked last by all)."""
import itertools, numpy as np, sys, time
from scipy.optimize import linprog
from fulllp import Market
def run(n,m,maxit=20):
    M=Market(n,m); reps=M.reps()
    E={r:sorted(set(M.sd(o,r) for o in M.orders)) for r in reps}
    def tkey(Pmi,B):
        best=None
        for ti,tr in enumerate(M.tauR):
            k=(tuple(sorted(tr[p] for p in Pmi)), tuple(sorted(M.taus[ti][h] for h in B)))
            if best is None or k<best: best=k
        return best
    levels=range(1,m+1) if n>m else range(1,m)
    keys={(r,k,l):tkey(r[:k]+r[k+1:],M.R[r[k]][:l]) for r in reps for k in range(n) for l in levels}
    allt=set(keys.values()); known=set()
    for it in range(maxit):
        new=0
        for r in reps:
            pairs=[(k,l) for k in range(n) for l in levels]
            unk=[p for p in pairs if keys[(r,)+p] not in known]
            if not unk: continue
            kn=[p for p in pairs if keys[(r,)+p] in known]
            cols=unk+kn; nc=len(cols); Es=E[r]
            ind=lambda a,k,l: 1.0 if a[k] in M.R[r[k]][:l] else 0.0
            Aeq=[[ind(a,k,l)-ind(Es[0],k,l) for (k,l) in cols]+[0.0]*len(unk) for a in Es[1:]]
            Aub=[]
            for u in range(len(unk)):
                row=[0.0]*(nc+len(unk)); row[u]=-1; row[nc+u]=1; Aub.append(row)
            bounds=[(0,1e3)]*len(unk)+[(-1e3,1e3)]*len(kn)+[(0,1)]*len(unk)
            res=linprog([0.0]*nc+[-1.0]*len(unk),A_ub=np.array(Aub),b_ub=[0]*len(Aub),
                        A_eq=np.array(Aeq) if Aeq else None,b_eq=[0]*len(Aeq) if Aeq else None,bounds=bounds,method='highs')
            if res.status: continue
            for u,(k,l) in enumerate(unk):
                if res.x[nc+u]>1e-7 and keys[(r,k,l)] not in known: known.add(keys[(r,k,l)]); new+=1
        print(' it',it,'new',new,'known',len(known),'/',len(allt)); sys.stdout.flush()
        if not new: break
    return known,allt
if __name__=='__main__':
    n,m=int(sys.argv[1]),int(sys.argv[2])
    k,a=run(n,m); print('(%d,%d): certified %d/%d'%(n,m,len(k),len(a)))
