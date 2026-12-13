"""
Certificate propagation for 'RSD is undominated' when n=m.
A triple (i, P_{-i}, B) is KNOWN if every ExPE+SP mechanism weakly dominating RSD has
G_i(P_{-i},B) = G_i^RSD(P_{-i},B).  At a profile P, any combination
  c(a) = sum_{k,l} w_{k,l} 1[a_k in top_l(R_k)]
that is constant over efficient assignments a, with w_{k,l} >= 0 for unknown (k,l) and free sign
for known (k,l), certifies every (k,l) with w_{k,l} > 0 (unknown ones).
"""
import itertools, numpy as np, sys, time
from scipy.optimize import linprog
from fulllp import Market

def run(n, maxit=20, verbose=True):
    M=Market(n,n); m=n
    reps=M.reps(); print('profile orbits',len(reps)); sys.stdout.flush()
    E={}
    for r in reps:
        E[r]=sorted(set(M.sd(o,r) for o in M.orders))
    # triple canonical key: (sorted tau(P_-i), sorted tau(B)) minimised over tau
    def tkey(Pmi, B):
        best=None
        for ti,tr in enumerate(M.tauR):
            k=(tuple(sorted(tr[p] for p in Pmi)), tuple(sorted(M.taus[ti][h] for h in B)))
            if best is None or k<best: best=k
        return best
    # precompute keys for each (rep,k,l)
    keys={}
    for r in reps:
        for k in range(n):
            Pmi=r[:k]+r[k+1:]
            for l in range(1,n):
                keys[(r,k,l)]=tkey(Pmi, M.R[r[k]][:l])
    alltriples=set(keys.values())
    print('triple orbits (reachable)',len(alltriples)); sys.stdout.flush()
    known=set()
    for it in range(maxit):
        newk=0
        for r in reps:
            pairs=[(k,l) for k in range(n) for l in range(1,n)]
            unk=[p for p in pairs if keys[(r,)+p] not in known]
            if not unk: continue
            kn=[p for p in pairs if keys[(r,)+p] in known]
            Es=E[r]
            # indicator matrix rows: assignments; cols: pairs
            def ind(a,k,l): return 1.0 if a[k] in M.R[r[k]][:l] else 0.0
            cols=unk+kn; nc=len(cols)
            # variables: w (nc), t (len(unk)); constraints c(a)-c(a0)=0
            A_eq=[]; b_eq=[]
            a0=Es[0]
            for a in Es[1:]:
                row=[ind(a,k,l)-ind(a0,k,l) for (k,l) in cols]+[0.0]*len(unk)
                A_eq.append(row); b_eq.append(0.0)
            A_ub=[]; b_ub=[]
            for u in range(len(unk)):
                row=[0.0]*(nc+len(unk)); row[u]=-1.0; row[nc+u]=1.0   # t_u <= w_u
                A_ub.append(row); b_ub.append(0.0)
            bounds=[(0,None)]*len(unk)+[(-1e3,1e3)]*len(kn)+[(0,1)]*len(unk)
            # scale: allow w up to large
            bounds=[(0,1e3)]*len(unk)+[(-1e3,1e3)]*len(kn)+[(0,1)]*len(unk)
            obj=[0.0]*nc+[-1.0]*len(unk)
            res=linprog(obj,A_ub=np.array(A_ub) if A_ub else None,b_ub=b_ub if A_ub else None,
                        A_eq=np.array(A_eq) if A_eq else None,b_eq=b_eq if A_eq else None,bounds=bounds,method='highs')
            if res.status!=0: continue
            for u,(k,l) in enumerate(unk):
                if res.x[nc+u]>1e-7:
                    key=keys[(r,k,l)]
                    if key not in known: known.add(key); newk+=1
        if verbose: print('iteration',it,'new known',newk,'total known',len(known),'/',len(alltriples)); sys.stdout.flush()
        if newk==0: break
    return known, alltriples

if __name__=='__main__':
    n=int(sys.argv[1]); t=time.time()
    known,allt=run(n)
    print('n=m=%d: certified %d of %d triple orbits; %.1fs'%(n,len(known),len(allt),time.time()-t))
