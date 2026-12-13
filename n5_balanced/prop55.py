import numpy as np, sys, time, pickle, os
from scipy.optimize import linprog
N=5
def load():
    data=open('lp55.bin','rb').read(); off=0; out=[]
    while off<len(data):
        p=np.frombuffer(data,dtype=np.int32,count=5,offset=off); off+=20
        keys=np.frombuffer(data,dtype=np.uint64,count=20,offset=off); off+=160
        ne=int(np.frombuffer(data,dtype=np.int32,count=1,offset=off)[0]); off+=4
        Ea=np.frombuffer(data,dtype=np.uint8,count=ne*5,offset=off).reshape(ne,5); off+=ne*5
        out.append((p.copy(),keys.copy(),Ea.copy()))
    return out
def certify_profile(keys, Ea, known, unknownset):
    # columns: (k,l) for k in 0..4, l in 1..4 ; indicator rank_k(a_k) < l
    unk=[c for c in range(20) if keys[c] in unknownset and keys[c] not in known]
    if not unk: return []
    kn=[c for c in range(20) if c not in unk]
    V=np.zeros((len(Ea),20))
    for c in range(20):
        k,l=divmod(c,4); V[:,c]=(Ea[:,k]<l+1)
    D=V[1:]-V[0]
    if D.shape[0]==0:
        return [keys[c] for c in unk]
    # prefilter: target c can be positive only if column c is in span of others
    r=np.linalg.matrix_rank(D)
    cand=[]
    for c in unk:
        Dm=np.delete(D,c,axis=1)
        if np.linalg.matrix_rank(Dm)==r: cand.append(c)
    if not cand: return []
    # remove unknown columns that are not candidates? they may still help (w>=0 on them); keep all
    cols=unk+kn; nu=len(unk); nc=len(cols)
    Aeq=np.hstack([D[:,cols],np.zeros((D.shape[0],nu))])
    Aub=np.zeros((nu,nc+nu))
    for u in range(nu): Aub[u,u]=-1; Aub[u,nc+u]=1
    bounds=[(0,100)]*nu+[(-100,100)]*len(kn)+[(0,1)]*nu
    obj=np.zeros(nc+nu); obj[nc:]=-1
    res=linprog(obj,A_ub=Aub,b_ub=np.zeros(nu),A_eq=Aeq,b_eq=np.zeros(D.shape[0]),bounds=bounds,method='highs')
    if res.status: return []
    return [keys[unk[u]] for u in range(nu) if res.x[nc+u]>1e-6]
def worker(args):
    chunk, known, unknownset = args
    newk=set(); kn=set(known)
    for keys,Ea in chunk:
        got=certify_profile(keys,Ea,kn,unknownset)
        for g in got: kn.add(g); newk.add(g)
    return newk
if __name__=='__main__':
    t=time.time(); prof=load(); print('loaded',len(prof),round(time.time()-t,1)); sys.stdout.flush()
    unknownset=set(np.fromfile('uncert_keys55.bin',dtype=np.uint64).tolist())
    keysl=[(set(int(x) for x in keys)) for p,keys,Ea in prof]
    items=[([int(x) for x in keys],Ea) for p,keys,Ea in prof]
    if os.path.exists('known55.pkl'): known=pickle.load(open('known55.pkl','rb'))
    else: known=set()
    # restrict to profiles that still contain unknown keys
    live=[it for it in items if any(k in unknownset and k not in known for k in it[0])]
    print('live profiles',len(live),'known so far',len(known),'of',len(unknownset)); sys.stdout.flush()
    start=int(sys.argv[1]) if len(sys.argv)>1 else 0; stop=int(sys.argv[2]) if len(sys.argv)>2 else len(live)
    t=time.time(); newk=set(); kn=set(known)
    for idx in range(start,min(stop,len(live))):
        keys,Ea=live[idx]
        for g in certify_profile(keys,Ea,kn,unknownset): kn.add(g); newk.add(g)
        if (idx-start)%20000==0: print(' ',idx,len(newk),round(time.time()-t,1)); sys.stdout.flush()
    print('new known',len(newk),'time',round(time.time()-t,1))
    pickle.dump(newk,open('new55_%d_%d.pkl'%(start,stop),'wb'))
