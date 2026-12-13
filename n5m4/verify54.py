import pickle, numpy as np, itertools, sys
from fulllp import Market
M=Market(5,4); n,m=5,4
reps=pickle.load(open('reps54.pkl','rb')); FS,FH,RS=pickle.load(open('base54.pkl','rb'))
rid={r:i for i,r in enumerate(reps)}
def at(F, prof):
    q,ti,amap=M.canon(tuple(prof)); X=F[rid[q]]; tau=M.taus[ti]
    out=np.zeros((n,m+1))
    for k in range(n):
        for h in range(m): out[k,h]=X[amap[k],tau[h]]
        out[k,m]=X[amap[k],m]
    return out
def cum(F,k,Rk,lev): return sum(F[k,h] for h in Rk[:lev])
def check(name,F,tol=1e-12):
    sp=0; ete=0; G=0
    for ri,r in enumerate(reps):
        X=F[ri]; w=M.orbit_size(r)
        for k in range(n):
            Rk=M.R[r[k]]
            for k2 in range(n):
                if r[k2]==r[k] and np.abs(X[k]-X[k2]).max()>tol: ete+=1
            for t2 in range(len(M.R)):
                if t2==r[k]: continue
                p=list(r); p[k]=t2; Y=at(F,p)
                for lev in range(1,m+1):
                    if cum(Y,k,Rk,lev)>cum(X,k,Rk,lev)+tol: sp+=1
            G+=w*sum(cum(X,k,Rk,lev) for lev in range(1,m+1))
    print(name,'SP violations',sp,'ETE violations',ete,'total cum',round(G,6))
    return G
def dom(name,F,B,tol=1e-12):
    weak=0; strict=0; sprof=0
    for ri,r in enumerate(reps):
        st=False
        for k in range(n):
            Rk=M.R[r[k]]
            for lev in range(1,m+1):
                d=cum(F[ri],k,Rk,lev)-cum(B[ri],k,Rk,lev)
                if d<-tol: weak+=1
                if d>tol: strict+=1; st=True
        if st: sprof+=1
    print(name,': violations of weak dominance',weak,'; strict (agent,level) gains',strict,'in',sprof,'orbits')
# ExPE is by construction (outcomes are SD outcomes); check null probs equal
GR=check('RSD',RS); GS=check('f*',FS); GH=check('f#',FH)
print('gain f* over RSD',GS-GR,' gain f# over RSD',GH-GR)
dom('f* vs RSD',FS,RS); dom('f# vs RSD',FH,RS); dom('f# vs f*',FH,FS)
print('null prob identical to RSD:',max(np.abs(FH[i][:,m]-RS[i][:,m]).max() for i in range(len(reps))))
