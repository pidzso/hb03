"""
Full-domain LP for (n,m), n>=m, restricted (w.l.o.g.) to anonymous+neutral mechanisms.
Profiles are represented by orbit representatives under S_n (agents) x S_m (houses).
Variables: lambda_P(a) >= 0 over efficient assignments a at each representative P.
Constraints: sum lambda = 1; stabiliser invariance of the agent-level matrix (incl. ETE);
SP for every agent and misreport; weak dominance of a baseline; objective = total gain
(sum over all profiles (orbit-weighted), agents, houses h of the cumulative prob of C(h)).
Justification of the symmetry reduction: if some mechanism satisfying ExPE, ETE, SP
dominates an anonymous+neutral baseline, so does its average over all relabelings.
"""
import itertools, numpy as np, math, time, sys, pickle
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

class Market:
    def __init__(self,n,m):
        self.n=n; self.m=m
        self.R=list(itertools.permutations(range(m)))
        self.Ridx={r:i for i,r in enumerate(self.R)}
        self.taus=list(itertools.permutations(range(m)))
        # action of tau on rankings: tau maps house h -> tau[h]
        self.tauR=[[self.Ridx[tuple(t[h] for h in r)] for r in self.R] for t in self.taus]
        self.orders=list(itertools.permutations(range(n)))
    def canon(self, prof):
        # prof: tuple of ranking indices (length n). returns (rep, tau_index, perm) with
        # rep[k'] = tauR[prof[perm^{-1}...]] ; we return mapping agent k -> slot in rep
        best=None
        for ti,tr in enumerate(self.tauR):
            img=[tr[p] for p in prof]
            srt=tuple(sorted(img))
            if best is None or srt<best[0]:
                best=(srt,ti,img)
        rep,ti,img=best
        # agent mapping: agent k (type img[k]) -> a slot in rep with that type (stable)
        used=set(); amap=[None]*len(prof)
        for k in range(len(prof)):
            for s in range(len(rep)):
                if s not in used and rep[s]==img[k]:
                    amap[k]=s; used.add(s); break
        return rep,ti,amap
    def sd(self, order, prof):
        m=self.m; avail=[True]*m; out=[m]*self.n
        cnt=0
        for a in order:
            if cnt==m: break
            for h in self.R[prof[a]]:
                if avail[h]: avail[h]=False; out[a]=h; cnt+=1; break
        return tuple(out)
    def reps(self):
        seen=set(); out=[]
        for ms in itertools.combinations_with_replacement(range(len(self.R)), self.n):
            rep,_,_=self.canon(ms)
            if rep not in seen: seen.add(rep); out.append(rep)
        return out
    def orbit_size(self, rep):
        # |orbit| = |S_n x S_m| / |stab| ; count profiles (ordered) in orbit
        imgs=set()
        for tr in self.tauR:
            imgs.add(tuple(sorted(tr[p] for p in rep)))
        # number of distinct multisets in orbit = len(imgs); ordered profiles per multiset:
        cnt=math.factorial(self.n)
        for t in set(rep): cnt//=math.factorial(rep.count(t))
        return len(imgs)*cnt

def rsd_base(M, prof):
    n,m=M.n,M.m; F=np.zeros((n,m+1))
    for o in M.orders:
        a=M.sd(o,prof)
        for k in range(n): F[k,a[k]]+=1
    return F/len(M.orders)

def build_lp(M, reps, base_fun, objective='gain', verbose=True):
    n,m=M.n,M.m
    t0=time.time()
    rid={r:i for i,r in enumerate(reps)}
    # variables
    lam=[]; nv=0
    for r in reps:
        outs=sorted(set(M.sd(o,r) for o in M.orders))
        lam.append([(a,nv+j) for j,a in enumerate(outs)]); nv+=len(outs)
    if verbose: print('reps',len(reps),'lambda vars',nv, 'time',round(time.time()-t0,1)); sys.stdout.flush()
    # f(r,k,h) expressions: dict var->1
    def fexpr(ri,k,hs):
        return [v for a,v in lam[ri] if a[k] in hs]
    ER=[];EC=[];EV=[];be=[];ne=0
    R_=[];C_=[];V_=[];b=[];nr=0
    for ri,r in enumerate(reps):
        for a,v in lam[ri]: ER.append(ne);EC.append(v);EV.append(1.)
        be.append(1.); ne+=1
    # stabiliser invariance (includes ETE): for each tau fixing multiset, and induced agent map
    for ri,r in enumerate(reps):
        constraints=set()
        for ti,tr in enumerate(M.tauR):
            img=[tr[p] for p in r]
            if tuple(sorted(img))!=r: continue
            # induced map: agent k (type r[k]) goes to type img[k]; pick slot of rep with type img[k]
            # include all slot choices among equal types => covers ETE as well
            for k in range(n):
                for s in range(n):
                    if r[s]==img[k]:
                        for h in range(m+1):
                            th = M.taus[ti][h] if h<m else m
                            key=(k,h,s,th)
                            if (k,h)==(s,th) or key in constraints or (s,th,k,h) in constraints: continue
                            constraints.add(key)
        for (k,h,s,th) in constraints:
            if h==m: continue  # null column determined by others
            for v in fexpr(ri,k,{h}): ER.append(ne);EC.append(v);EV.append(1.)
            for v in fexpr(ri,s,{th}): ER.append(ne);EC.append(v);EV.append(-1.)
            be.append(0.); ne+=1
    if verbose: print('eq rows',ne,'time',round(time.time()-t0,1)); sys.stdout.flush()
    obj=np.zeros(nv); basev=0.
    levels = m if n>m else m-1
    bases=[]
    for ri,r in enumerate(reps):
        B=base_fun(M,r); bases.append(B)
        w=M.orbit_size(r)
        doneT=set()
        for k in range(n):
            Rk=M.R[r[k]]
            for lev in range(1,levels+1):
                top=set(Rk[:lev])
                vs=fexpr(ri,k,top)
                for v in vs: obj[v]-=w
                bval=sum(B[k,h] for h in top); basev+=w*bval
                for v in vs: R_.append(nr);C_.append(v);V_.append(-1.)
                b.append(-bval+1e-10); nr+=1
            if r[k] in doneT: continue
            doneT.add(r[k])
            for t2 in range(len(M.R)):
                if t2==r[k]: continue
                prof=list(r); prof[k]=t2
                q,ti,amap=M.canon(tuple(prof)); qi=rid[q]; tau=M.taus[ti]; kk=amap[k]
                for lev in range(1,levels+1):
                    top=Rk[:lev]
                    timg={tau[h] for h in top}
                    for v in fexpr(qi,kk,timg): R_.append(nr);C_.append(v);V_.append(1.)
                    for v in fexpr(ri,k,set(top)): R_.append(nr);C_.append(v);V_.append(-1.)
                    b.append(0.); nr+=1
    if verbose: print('ub rows',nr,'nnz',len(V_),'time',round(time.time()-t0,1)); sys.stdout.flush()
    A=coo_matrix((V_,(R_,C_)),shape=(nr,nv)).tocsr()
    Ae=coo_matrix((EV,(ER,EC)),shape=(ne,nv)).tocsr()
    return obj,A,np.array(b),Ae,np.array(be),basev,lam,bases

def solve(M,reps,base_fun,verbose=True):
    obj,A,b,Ae,be,basev,lam,bases=build_lp(M,reps,base_fun,verbose=verbose)
    t0=time.time()
    res=linprog(obj,A_ub=A,b_ub=b,A_eq=Ae,b_eq=be,bounds=(0,None),method='highs',options={'disp':False})
    if verbose: print('LP status',res.status,res.message[:60],'solve time',round(time.time()-t0,1))
    return res, (-res.fun-basev if res.status==0 else None), lam, bases

if __name__=='__main__':
    n,m=int(sys.argv[1]),int(sys.argv[2])
    M=Market(n,m)
    t=time.time(); reps=M.reps(); print('orbits',len(reps),round(time.time()-t,1),'s')
    tot=sum(M.orbit_size(r) for r in reps); print('check total profiles',tot, len(M.R)**n)
    res,gain,lam,bases=solve(M,reps,rsd_base)
    print('max total gain over RSD:',gain)
