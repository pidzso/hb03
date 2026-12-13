"""Exact re-verification that f_opt is undominated at (5,4): exact rational f_opt values and exact
rational checking of every certificate used in the propagation (replayed deterministically)."""
import itertools, numpy as np, pickle, sys, time
from fractions import Fraction as Fr
from scipy.optimize import linprog
from fulllp import Market
from mechs import leftover, front_sd, prefers, maxcross
M=Market(5,4); n,m,R=5,4,M.R
reps=pickle.load(open('reps54.pkl','rb'))
def f_opt_exact(prof):
    F=[[Fr(0)]*(m+1) for _ in range(n)]
    for d in M.orders:
        fo=front_sd(d[:n-2],prof,m,R)
        for a,h in fo.items(): F[a][h]+=Fr(1,120)
    for i,j in itertools.combinations(range(n),2):
        Fr_=[a for a in range(n) if a not in (i,j)]
        orders=list(itertools.permutations(Fr_)); N=len(orders)
        pairs={}; selfm={}
        for o in orders:
            o2=o[:-2]+(o[-1],o[-2])
            if o>o2: continue
            L=leftover(o,prof,m,R); L2=leftover(o2,prof,m,R)
            if L==L2: selfm[L]=selfm.get(L,Fr(0))+Fr(2,N)
            else: key=(min(L,L2),max(L,L2)); pairs[key]=pairs.get(key,Fr(0))+Fr(2,N)
        for key,w in maxcross(selfm).items(): pairs[key]=pairs.get(key,Fr(0))+w
        yi=[Fr(0)]*(m+1); yj=[Fr(0)]*(m+1)
        for (h,h2),w in pairs.items():
            if h==h2: yi[h]+=w/2; yj[h]+=w/2; continue
            pi=prefers(R,prof[i],h,h2); pj=prefers(R,prof[j],h,h2)
            if pi!=pj:
                if pi: yi[h]+=w/2; yj[h2]+=w/2
                else: yi[h2]+=w/2; yj[h]+=w/2
            else: yi[h]+=w/4; yi[h2]+=w/4; yj[h]+=w/4; yj[h2]+=w/4
        yi[m]=Fr(1,2); yj[m]=Fr(1,2)
        cls=Fr(2,20)   # class probability 2*(n-2)!/n! = 12/120
        for h in range(m+1): F[i][h]+=cls*yi[h]; F[j][h]+=cls*yj[h]
    return F
t=time.time()
FX=[f_opt_exact(r) for r in reps]
FO=pickle.load(open('fopt54.pkl','rb'))
print('exact f_opt computed',round(time.time()-t,1),'max |float-exact|',max(abs(float(FX[i][k][h])-FO[i][k,h]) for i in range(len(reps)) for k in range(n) for h in range(m+1)))
for F in FX:
    assert all(sum(F[k])==1 for k in range(n)) and all(sum(F[k][h] for k in range(n))==1 for h in range(m))
pickle.dump(FX,open('fopt54_exact.pkl','wb'))
# replay propagation
E={r:sorted(set(M.sd(o,r) for o in M.orders)) for r in reps}
def tkey(Pmi,B):
    best=None
    for ti,tr in enumerate(M.tauR):
        k=(tuple(sorted(tr[p] for p in Pmi)), tuple(sorted(M.taus[ti][h] for h in B)))
        if best is None or k<best: best=k
    return best
levels=range(1,m+1)
keys={(ri,k,l):tkey(r[:k]+r[k+1:],R[r[k]][:l]) for ri,r in enumerate(reps) for k in range(n) for l in levels}
allt=set(keys.values()); known=set(); fails=0; log=[]
for it in range(10):
    new=0
    for ri,r in enumerate(reps):
        pairs_=[(k,l) for k in range(n) for l in levels]
        unk=[p for p in pairs_ if keys[(ri,)+p] not in known]
        if not unk: continue
        kn=[p for p in pairs_ if keys[(ri,)+p] in known]
        cols=unk+kn; nc=len(cols); nu=len(unk)
        cumF=[sum(FX[ri][k][h] for h in R[r[k]][:l]) for (k,l) in cols]
        IND=[[1 if a[k] in R[r[k]][:l] else 0 for (k,l) in cols] for a in E[r]]
        Aub=[[IND[e][c]-float(cumF[c]) for c in range(nc)]+[0.0]*nu for e in range(len(E[r]))]
        for u in range(nu):
            row=[0.0]*(nc+nu); row[u]=-1; row[nc+u]=1; Aub.append(row)
        res=linprog([0.0]*nc+[-1.0]*nu,A_ub=np.array(Aub),b_ub=[1e-9]*len(E[r])+[0]*nu,
                    bounds=[(0,100)]*nu+[(-100,100)]*len(kn)+[(0,1)]*nu,method='highs')
        if res.status: continue
        tg=[u for u in range(nu) if res.x[nc+u]>1e-6]
        if not tg: continue
        w=[Fr(float(v)).limit_denominator(10**5) for v in res.x[:nc]]
        ok=all(w[u]>=0 for u in range(nu)) and all(sum(w[c]*(IND[e][c]-cumF[c]) for c in range(nc))<=0 for e in range(len(E[r])))
        if not ok: fails+=1; continue
        for u in range(nu):
            if w[u]>0 and keys[(ri,)+unk[u]] not in known:
                known.add(keys[(ri,)+unk[u]]); new+=1; log.append((ri,unk[u],[(cols[c],w[c]) for c in range(nc) if w[c]!=0]))
    print('pass',it,'new',new,'known',len(known),'/',len(allt),'rationalisation failures',fails); sys.stdout.flush()
    if not new: break
print('EXACT: f_opt certified undominated at (5,4)' if known==allt else 'incomplete')
pickle.dump(log,open('exact_certs54.pkl','wb'))
