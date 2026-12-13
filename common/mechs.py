import itertools, numpy as np
from functools import lru_cache

def leftover(front, prof, m, R):
    avail=[True]*m
    for a in front:
        for h in R[prof[a]]:
            if avail[h]: avail[h]=False; break
    return avail.index(True)

def front_sd(front, prof, m, R):
    avail=[True]*m; out={}
    for a in front:
        for h in R[prof[a]]:
            if avail[h]: avail[h]=False; out[a]=h; break
    return out

def prefers(R, rank_idx, x, y):
    r=R[rank_idx]; return r.index(x)<r.index(y)

def f_star(M, prof):
    """Pejo's mechanism, n=m+1."""
    n,m,R=M.n,M.m,M.R
    F=np.zeros((n,m+1))
    for d in M.orders:
        front=d[:n-2]; i,j=d[n-2],d[n-1]
        fo=front_sd(front,prof,m,R)
        for a,h in fo.items(): F[a,h]+=1
        L=leftover(front,prof,m,R)
        sw=front[:-2]+(front[-1],front[-2])
        L2=leftover(sw,prof,m,R)
        w,l=i,j
        if L!=L2:
            pi=prefers(R,prof[i],L,L2); pj=prefers(R,prof[j],L,L2)
            if pi!=pj: w,l=(i,j) if pi else (j,i)
        F[w,L]+=1; F[l,m]+=1
    return F/len(M.orders)

def f_sharp(M, prof):
    """Pejo pairs first; a self-paired front order sigma (L(sigma)=L(sigma^swap)) is compared with an
    independent uniformly random front order tau of the same front set; if tau is also self-paired with
    a different leftover M, and the last two disagree on L vs M, L goes to the one preferring L."""
    n,m,R=M.n,M.m,M.R
    F=np.zeros((n,m+1))
    cache={}
    for d in M.orders:
        front=d[:n-2]; i,j=d[n-2],d[n-1]
        fo=front_sd(front,prof,m,R)
        for a,h in fo.items(): F[a,h]+=1
        L=leftover(front,prof,m,R)
        sw=front[:-2]+(front[-1],front[-2])
        L2=leftover(sw,prof,m,R)
        if L!=L2:
            pi=prefers(R,prof[i],L,L2); pj=prefers(R,prof[j],L,L2)
            w,l=(i,j)
            if pi!=pj: w,l=(i,j) if pi else (j,i)
            F[w,L]+=1; F[l,m]+=1
        else:
            key=frozenset(front)
            if key not in cache:
                lst=[]
                for t in itertools.permutations(sorted(front)):
                    a=leftover(t,prof,m,R); b=leftover(t[:-2]+(t[-1],t[-2]),prof,m,R)
                    lst.append(a if a==b else None)
                cache[key]=lst
            lst=cache[key]
            pi_=0.0
            for Mh in lst:
                if Mh is not None and Mh!=L:
                    pi=prefers(R,prof[i],L,Mh); pj=prefers(R,prof[j],L,Mh)
                    if pi!=pj: pi_ += 1.0 if pi else 0.0
                    else: pi_+=1.0
                else: pi_+=1.0
            pi_/=len(lst)
            F[i,L]+=pi_; F[j,L]+=1-pi_; F[i,m]+=1-pi_; F[j,m]+=pi_
    return F/len(M.orders)

def maxcross(s):
    """Maximal re-pairing of self-pair masses s (dict house->mass).  Returns dict of unordered pairs
    {(h,h2): weight} (h<h2 cross pairs, (h,h) residual self pairs), where a cross pair of weight w
    uses w/2 of the mass of each of its houses.  Canonical (label-free) for supports of size<=3;
    for larger supports uses the 'largest-first greedy' which is also label-free up to ties."""
    hs=[h for h in s if s[h]>1e-15]
    out={}
    if len(hs)<=1:
        for h in hs: out[(h,h)]=s[h]
        return out
    if len(hs)==2:
        a,b=hs; c=min(s[a],s[b]); out[(min(a,b),max(a,b))]=2*c
        big=a if s[a]>s[b] else b
        if abs(s[a]-s[b])>1e-15: out[(big,big)]=abs(s[a]-s[b])
        return out
    if len(hs)==3:
        a,b,c=sorted(hs,key=lambda h:-s[h])   # s[a]>=s[b]>=s[c]
        if s[a]<=s[b]+s[c]+1e-15:
            # unique zero-diagonal solution: w_ab/2+w_ac/2=s_a etc.
            wab=s[a]+s[b]-s[c]; wac=s[a]+s[c]-s[b]; wbc=s[b]+s[c]-s[a]
            for (x,y),w in (((a,b),wab),((a,c),wac),((b,c),wbc)):
                if w>1e-15: out[(min(x,y),max(x,y))]=w
        else:
            out[(min(a,b),max(a,b))]=2*s[b]; out[(min(a,c),max(a,c))]=2*s[c]; out[(a,a)]=s[a]-s[b]-s[c]
        return out
    raise NotImplementedError('support > 3')

def f_opt(M, prof):
    """Front agents as in SD.  For the last pair {i,j} with front set F, take Pejo's pairs of front
    orders (sigma, sigma with its last two front agents swapped).  Pairs with different leftovers
    {L,L'} are kept; pairs with equal leftover h contribute 'self mass' to h, and self masses are
    re-paired maximally (maxcross).  Each resulting pair {h,h'} of weight w is split by the
    pair rule: if i and j disagree on h vs h', each receives his preferred one (mass w/2 each);
    otherwise each receives each house with mass w/4."""
    n,m,R=M.n,M.m,M.R
    F=np.zeros((n,m+1)); cnt=0
    done=set()
    for d in M.orders:
        front=d[:n-2]; fo=front_sd(front,prof,m,R)
        for a,h in fo.items(): F[a,h]+=1
    # last pairs: each unordered pair {i,j} appears as last pair in 2*(n-2)! orders
    for i,j in itertools.combinations(range(n),2):
        Fr=[a for a in range(n) if a not in (i,j)]
        orders=list(itertools.permutations(Fr)); N=len(orders)
        pairs={}; selfm={}
        for o in orders:
            o2=o[:-2]+(o[-1],o[-2])
            if o>o2: continue
            L=leftover(o,prof,m,R); L2=leftover(o2,prof,m,R)
            if L==L2: selfm[L]=selfm.get(L,0)+2.0/N
            else:
                key=(min(L,L2),max(L,L2)); pairs[key]=pairs.get(key,0)+2.0/N
        for key,w in maxcross(selfm).items(): pairs[key]=pairs.get(key,0)+w
        yi=np.zeros(m+1); yj=np.zeros(m+1)
        for (h,h2),w in pairs.items():
            if h==h2: yi[h]+=w/2; yj[h]+=w/2; continue
            pi=prefers(R,prof[i],h,h2); pj=prefers(R,prof[j],h,h2)
            if pi!=pj:
                if pi: yi[h]+=w/2; yj[h2]+=w/2
                else: yi[h2]+=w/2; yj[h]+=w/2
            else:
                yi[h]+=w/4; yi[h2]+=w/4; yj[h]+=w/4; yj[h2]+=w/4
        yi[m]=0.5; yj[m]=0.5
        # class probability = 2*(n-2)!/n!  ; F currently counts orders, so add N*2*y
        F[i]+=2*N*yi; F[j]+=2*N*yj
    return F/len(M.orders)

def maxcross_general(s):
    """Some maximum-cross re-pairing of self masses (LP-based; used only for testing)."""
    from scipy.optimize import linprog
    hs=[h for h in s if s[h]>1e-15]
    if len(hs)<=3: return maxcross(s)
    pr=list(itertools.combinations(hs,2)); nv=len(pr)+len(hs)
    A=np.zeros((len(hs),nv)); b=np.array([s[h] for h in hs])
    for c,(x,y) in enumerate(pr): A[hs.index(x),c]=0.5; A[hs.index(y),c]=0.5
    for t,h in enumerate(hs): A[t,len(pr)+t]=1
    res=linprog(np.r_[-np.ones(len(pr)),np.zeros(len(hs))],A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    out={}
    for c,(x,y) in enumerate(pr):
        if res.x[c]>1e-12: out[(min(x,y),max(x,y))]=res.x[c]
    for t,h in enumerate(hs):
        if res.x[len(pr)+t]>1e-12: out[(h,h)]=res.x[len(pr)+t]
    return out
